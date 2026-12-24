<p align="center"><img src="assets/banner.jpg" alt="A precise graphite grid of bits crossed by a single signal-red line" width="100%">
  <br><img src="assets/banner.svg" alt="Exacto: inferencia de transformers solo con enteros. Los mismos bits en cualquier máquina." width="100%"></p>

<p align="center">
  <a href="LICENSE"><img alt="Licencia: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1E2124?style=flat-square"></a>
  <img alt="no_std" src="https://img.shields.io/badge/no__std-yes-1E2124?style=flat-square">
  <img alt="wasm32-unknown-unknown" src="https://img.shields.io/badge/wasm32-unknown--unknown-E63B2E?style=flat-square">
  <img alt="Rust 1.92" src="https://img.shields.io/badge/rust-1.92-1E2124?style=flat-square">
</p>

<p align="center"><b>10,4 M de parámetros · 12 capas · 0 operaciones en coma flotante · 3.424 pasos de referencia, bit a bit · 104.400 casos de fuzzing por plataforma, 0 diferencias</b></p>

<p align="center"><a href="README.md">Read in English</a></p>


> **En mainnet de Radix.** Un clasificador de sentimiento se ejecuta *dentro* de un contrato inteligente en mainnet de
> Radix, en una transacción (~0,35 XRD), con el mismo enfoque entero que este motor. Pruébalo con tu Radix Wallet:
> **[ia.aprendescrypto.com](https://ia.aprendescrypto.com)** · el artículo (ES/EN) está enlazado allí.

---

## Qué es

Exacto ejecuta un transformer con enteros y nada más. Es un crate de Rust `no_std`, sin dependencias, que evalúa
[TinyDecide](https://huggingface.co/TheREZOR/TinyDecide), un modelo de decisión de 10,4 M de parámetros construido
sobre ELECTRA-small, desde los IDs de token hasta la respuesta: una probabilidad de sí o no, una elección entre hasta
32 opciones, una puntuación o el fragmento del mensaje que responde a una pregunta.

Cada operación es una suma, un producto, un desplazamiento, una comparación o una consulta a una tabla de enteros,
con todos los anchos y todos los redondeos escritos. El resultado depende solo de la entrada y de los pesos: no de la
CPU, el compilador, el sistema operativo ni el juego de instrucciones. El mismo código, compilado en nativo o a
WebAssembly, da los mismos bytes, y cada estado intermedio tiene un hash que cualquiera puede comparar con el suyo.

## Por qué

La coma flotante es determinista en una máquina y negociable entre varias. Usar o no la multiplicación-suma fusionada,
el ancho de SIMD, el orden de una reducción, `-ffast-math`, la implementación de `exp`: cualquiera de ellos puede
mover el último bit, y un transformer arrastra ese bit por doce capas. A un usuario solo no le importa. A un grupo de
máquinas que tienen que *ponerse de acuerdo* en un resultado, ese es todo el problema: un consenso compara hashes, no
tolerancias.

Exacto va por el otro camino. Los pesos conservan sus valores originales de 4 bits; las activaciones son enteros de
12 bits con escalas fijas; los acumuladores son `i32` e `i64`; las funciones no lineales (GELU, `exp`) son tablas de
enteros; la LayerNorm usa una raíz cuadrada entera. No queda nada que negociar.

TinyDecide ya tiene un motor oficial casi entero, para el ESP32-S3. Redondea las activaciones a 8 bits pero sigue
mezclando floats, y se separa de la referencia en unos ±0,02. Exacto es un diseño nuevo, no una adaptación de ese
motor: ningún float en ninguna parte, y un formato pensado para comprobarse y partirse en pasos.

## Para qué

- **Inferencia verificable en cadenas de bloques.** Un contrato inteligente puede ejecutar el propio modelo en
  WebAssembly, y cada validador lo vuelve a ejecutar y llega al mismo hash de estado. Exacto ya se ha ejecutado dentro
  de un contrato de Radix (Scrypto) en una red pública de pruebas, con todos los hashes de estado iguales al nativo.
- **Nodos que tienen que coincidir.** Un nodo fuera de la cadena puede responder al instante dejando una fianza, y
  quien dude puede comprobar un solo paso en la cadena. Solo funciona si el nodo y el contrato calculan los mismos
  bits, con el mismo crate.
- **Resultados reproducibles**, allí donde la salida de un modelo se convierte en prueba: una auditoría, un vector de
  prueba, una disputa.

## Cómo funciona

| Magnitud | Formato |
|---|---|
| Matrices de pesos | los valores originales de 4 bits, sin tocar; una escala `i16` por bloque de 32 pesos |
| Entradas de los productos | 12 bits sin signo, afines, con escala y cero fijos por tensor (tres tokens por `u64`) |
| q, k / v | 12 bits / 8 bits, una unidad por cabeza de atención |
| Estado entre pasos | `i16` por valor, en una unidad fija por paso |
| Acumuladores | `i32` / `i64`; cada reescalado es `(acc · mult + sesgo) >> desplazamiento`, hacia abajo, con el redondeo dentro del sesgo |
| GELU, `exp` | tablas de enteros de 4.096 entradas (`tables/`, con hash) |
| LayerNorm | media y varianza enteras, `isqrt`, sin épsilon |
| Probabilidades | Q16 (65.536 = 1) |

Las escalas salen de ejecutar una vez el motor oficial en coma flotante sobre 300 textos reales; están congeladas
(`tools/calibration.json`), así que la conversión desde el `model.bin` oficial es una función pura. El núcleo de los
productos usa tablas de consulta sobre pares de pesos de 4 bits, que ahorran una multiplicación por peso y admiten
escalas negativas. Los detalles, hasta el byte, están en [`docs/format.md`](docs/format.md) (en inglés).

La API va por pasos, porque una transacción tiene un límite de cómputo y una inferencia no cabe en una:

```rust
use exacto::{embed, head, step, Q12};

let mut st = embed::embed::<Q12>(&emb, &embed::WordBlob(&word), &ids, &pos, s)?;   // paso 0
while st.step < step::STEPS {                    // 24 medias capas, quizá en trozos
    step::piece_step::<Q12>(&halves[st.step as usize], &mut st)?;
    let h = blake2b_256(&st.encode());           // lo que publica un contrato tras cada paso
}
let a = head::answer(&head_blob, &st, head::Kind::Noul, ans, &[])?;
// a.probs = [P(no), P(sí)] en Q16; a.pick = 1 si P(sí) >= 1/2
```

Cada paso es una función pura de (pesos, estado). El estado tiene una codificación canónica en bytes (`TDS1`) y su
Blake2b-256 es su nombre. Una petición larga parte una media capa en trozos por rangos de tokens, según un plan que
solo depende de la longitud de la petición; partir cambia la sucesión de estados, nunca la aritmética (probado: el
estado tras cada media capa es el mismo con tres planes distintos).

El modelo se llama por su `model_id` = Blake2b-256 de una cadena de versión (formatos y plan) seguida de los hashes de
los 42 blobs de pesos en orden canónico. Basta cambiar un bit de un peso, o el plan, para que cambie el nombre.

## Resultados

**Identidad.** Desde el commit fijado de Hugging Face, `tools/fetch_model.sh` y `tools/export_int.py` producen los 27
ficheros de pesos byte a byte, y

```
model_id a16fd5abfd8dde7364680584b2ee28faa8996785e9a741424b60381d8745de6c
```

que es el `model_id` que calculó en la cadena el contrato desplegado. La traza de referencia (`golden/trace.json`: 56
peticiones, T de 2 a 320, los cuatro tipos de pregunta, de 2 a 32 opciones, IDs de token y posiciones extremos) se
reproduce entera: 3.424 pasos, todos los hashes de estado y todas las respuestas iguales.

**Los mismos bits en todas partes.** Los mismos hashes de estado en nativo y en WebAssembly, en Intel y AMD x86-64 y
en arm64. El fuzzing diferencial comparó el código nativo con la compilación a WebAssembly ejecutada en wasmi (el
intérprete del Radix Engine): **104.400 casos por plataforma, 0 diferencias, en x86-64 con Linux y en arm64 con
macOS**, y los resúmenes de todas las salidas nativas fueron idénticos entre las dos plataformas. 12.400 de esos casos
ejercitan este motor (inferencias completas hasta T = 320, peticiones inválidas, estados y cabezas adversarios, los
núcleos escalares); el resto, modelos enteros más pequeños del mismo proyecto de investigación. El banco para este
motor está en [`tools/fuzz-diff`](tools/fuzz-diff), con los resúmenes de referencia; ejecutado desde este repositorio,
reprodujo los de las tres categorías comprobadas (12.000 casos).

**Dentro de un contrato.** En la red pública de pruebas de Radix (Stokenet), una campaña ejecutó 26 peticiones de
hasta T = 318: 1.114 pasos, **todos los hashes de estado idénticos al motor nativo**. Una petición corta son 26
transacciones (embedding, 24 medias capas y respuesta); la más larga, 134. La aritmética cuesta de 1,2 a 1,7 unidades
de ejecución por multiplicación-suma.

**Fidelidad al modelo en coma flotante.** El modelo entero completo frente al motor oficial, cada pregunta por separado:

| Conjunto | Respuestas | Misma decisión | \|Δp\| ≤ 0,02 | \|Δp\| medio | p95 | Máximo |
|---|---:|---:|---:|---:|---:|---:|
| Peticiones de conformidad oficiales (sí/no, elección, puntuación) | 63 | 100 % | 100 % | 0,0025 | 0,0080 | 0,0134 |
| 120 textos reales × 4 preguntas | 480 | 100 % | 100 % | 0,0017 | 0,0042 | 0,0110 |

| `span` | Respuestas | P(presente) a ±0,02 | Máximo | Mismos tokens | Mismos tokens si hay fragmento |
|---|---:|---:|---:|---:|---:|
| Peticiones de conformidad oficiales | 43 | 100 % | 0,0073 | 41 (95 %) | 15 de 16 |
| 120 textos reales, «Extract the time or date.» | 120 | 99,2 % | 0,0267 | 118 (98 %) | 31 de 31 |

El error relativo del estado es del 0,1 % tras el embedding y del 1 al 1,6 % tras las últimas capas. Cuatro de las
cinco diferencias de tokens en `span` son preguntas sin fragmento (P(presente) ≤ 0,012), donde el par no significa
nada. Las filas de conformidad se reproducen con `tools/fidelity.py` desde este repositorio; los 120 textos (SMS y
propuestas de DAO) no se redistribuyen aquí.

## Arranque rápido

```sh
cargo test --release                       # todas las pruebas; las que necesitan pesos se saltan con un aviso
cargo build --release --target wasm32-unknown-unknown

tools/fetch_model.sh                       # TinyDecide @ aa745b73, con SHA-256 comprobado, en weights/ (ignorado por git)
python3 -m pip install -r tools/requirements.txt
python3 tools/export_int.py                # -> weights/int12
cargo test --release --test golden -- --nocapture    # model_id, traza de referencia, trozos == entero

cargo build --release --example infer
python3 tools/fidelity.py                  # frente al motor oficial en coma flotante
```

`EXACTO_WEIGHTS` indica a las pruebas otra carpeta de pesos enteros. La versión de Rust está fijada en
`rust-toolchain.toml`. Exacto recibe IDs de token: tokeniza con el motor oficial (`encode_request` en su paquete de
Python, que usa `tools/fidelity.py`). En un contrato, el cliente envía los IDs, y el texto solo como evento, para que
se pueda leer.

## Límites

- **Un modelo.** Los núcleos son generales (matrices de 4 bits por bloques, entradas de 12 bits), pero los formatos
  de los blobs y la exportación siguen la forma de TinyDecide: ancho 256, 4 cabezas, feed-forward de 768, 16.000
  tokens. Otro transformer necesita otra exportación.
- **Cerca del modelo en coma flotante, no igual.** La garantía es la igualdad bit a bit entre máquinas, no con la
  referencia en coma flotante. Un casi empate puede caer del otro lado; en `span`, un caso real se desvió 0,027.
- **Calibración fija.** Las activaciones fuera del rango calibrado se saturan. Se calibró con SMS y propuestas de
  DAO; otros dominios no se han medido.
- **Lo que no fija `model_id`.** Cubre los pesos, los formatos y el plan, no el código que los ejecuta ni las tablas.
  Quien verifica fija también el código (el hash del WebAssembly) y lo contrasta con la traza de referencia.
- **Heredado de TinyDecide.** Solo inglés; como máximo 127 tokens de mensaje y 192 de pregunta (T ≤ 320).
- **Verificable no es robusto.** Los pesos son públicos, así que una entrada puede ajustarse en local hasta que la
  respuesta cambie; en las pruebas bastaron unas decenas de consultas. Y que un modelo pequeño gane a una regla de
  palabras clave depende de la tarea.
- **En la cadena es lento y caro**: decenas de transacciones por inferencia. En nativo es un programa corriente.
- Solo arquitecturas little-endian (en otras no compila). Sin auditar.

## El nombre

*Exacto*, en español, porque eso es lo que promete. Y porque nombra lo que el motor se niega a ser: aproximadamente
reproducible.

## Origen, créditos y licencia

Exacto nació en un proyecto de investigación sobre inferencia de IA verificable en Radix, donde fue el motor de un
contrato que ejecuta un modelo dentro del libro mayor. Su cadena de versión sigue diciendo `tinydecide-int`, el nombre
de trabajo que tenía allí: cambiarlo cambiaría el `model_id` de lo que ya está desplegado.

- **TinyDecide**, de TheREZOR, Apache-2.0: [huggingface.co/TheREZOR/TinyDecide](https://huggingface.co/TheREZOR/TinyDecide).
  Los pesos no están en este repositorio; los pesos enteros convertidos a partir de ellos siguen siendo una obra
  derivada de TinyDecide.
- **ELECTRA-small** (Clark, Luong, Le y Manning, ICLR 2020; `google/electra-small-discriminator`, Apache-2.0), la
  base de TinyDecide.

Exacto se distribuye con la [licencia Apache 2.0](LICENSE); ver [NOTICE](NOTICE). Es una implementación
independiente, sin relación con los autores de TinyDecide ni de ELECTRA.
