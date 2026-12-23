//! The golden trace (`golden/trace.json`): 56 requests with T from 2 to 320, the four question types, 2 to 32
//! options and edge inputs (the first and last token id, the highest positions), each with the Blake2b-256 hash
//! of every intermediate state and the answer. It was produced by this engine and matched, hash for hash, the
//! states a smart contract computed on a public test network.
//!
//! `golden_file_matches_this_build` needs nothing. The other tests need the integer weights
//! (`tools/fetch_model.sh`, then `tools/export_int.py`) in `weights/int12`, or wherever `EXACTO_WEIGHTS` points;
//! without them they print a warning and pass.
//! Run with: cargo test --release --test golden -- --nocapture
use blake2::{digest::consts::U32, Blake2b, Digest};
use exacto::head::{self, Answer, Kind};
use exacto::identity::{self, model_id_preimage, WORD_CHUNK, WORD_CHUNKS};
use exacto::state::{self, State};
use exacto::step::{self, Plan, PLAN};
use exacto::{embed, Q12};
use serde_json::Value;
use std::io::Write;
use std::path::PathBuf;

fn hash(b: &[u8]) -> [u8; 32] {
    Blake2b::<U32>::digest(b).into()
}

fn hex(h: &[u8]) -> String {
    h.iter().map(|x| format!("{x:02x}")).collect()
}

fn golden() -> Value {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/golden/trace.json");
    serde_json::from_str(&std::fs::read_to_string(p).expect("golden/trace.json")).expect("golden trace json")
}

struct Model {
    halves: Vec<Vec<u8>>,
    emb: Vec<u8>,
    word: Vec<u8>,
    head: Vec<u8>,
}

fn weights_dir() -> PathBuf {
    std::env::var_os("EXACTO_WEIGHTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/weights/int12")))
}

/// The weights, validated as a contract validates them when it accepts them; None (with a warning) if absent.
fn load() -> Option<Model> {
    let dir = weights_dir();
    if !dir.join("attn0.bin").exists() {
        // straight to stderr: the test harness captures print!/eprint!, and a silent skip would read as a pass
        let _ = writeln!(std::io::stderr(),
            "warning: no integer weights in {} (run tools/fetch_model.sh and tools/export_int.py, or set EXACTO_WEIGHTS): skipped",
            dir.display());
        return None;
    }
    let rd = |n: &str| std::fs::read(dir.join(n)).unwrap_or_else(|e| panic!("{n}: {e}"));
    let halves: Vec<Vec<u8>> = (0..12).flat_map(|l| [rd(&format!("attn{l}.bin")), rd(&format!("ffn{l}.bin"))]).collect();
    let m = Model { halves, emb: rd("embed.bin"), word: rd("word.bin"), head: rd("head.bin") };
    embed::validate_embed::<Q12>(&m.emb, &m.word).expect("embed.bin / word.bin out of bounds");
    head::validate_head(&m.head).expect("head.bin out of bounds");
    for (k, h) in m.halves.iter().enumerate() {
        if k % 2 == 0 { step::validate_attn::<Q12>(h) } else { step::validate_ffn::<Q12>(h) }
            .unwrap_or_else(|e| panic!("half layer {k}: {e:?}"));
    }
    Some(m)
}

struct Req {
    name: String,
    s: usize,
    kind: Kind,
    ans: usize,
    opts: Vec<usize>,
    ids: Vec<u16>,
    pos: Vec<u16>,
}

fn reqs(g: &Value) -> Vec<(Req, &Value)> {
    let u16s = |v: &Value| -> Vec<u16> { v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u16).collect() };
    g["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let i = &r["input"];
            let req = Req {
                name: r["name"].as_str().unwrap().to_string(),
                s: i["s"].as_u64().unwrap() as usize,
                kind: [Kind::Noul, Kind::Choice, Kind::Score, Kind::Span][i["kind"].as_u64().unwrap() as usize],
                ans: i["ans"].as_u64().unwrap() as usize,
                opts: u16s(&i["opts"]).into_iter().map(|j| j as usize).collect(),
                ids: u16s(&i["ids"]),
                pos: u16s(&i["pos"]),
            };
            (req, r)
        })
        .collect()
}

impl Model {
    /// Blake2b-256(ENGINE || hashes of the 24 half layers, the embedding, the head and the 16 word chunks).
    fn model_id(&self) -> [u8; 32] {
        let mut hs: Vec<[u8; 32]> = self.halves.iter().map(|h| hash(h)).collect();
        hs.push(hash(&self.emb));
        hs.push(hash(&self.head));
        let rows = &self.word[step::HEADER..];
        for c in 0..WORD_CHUNKS {
            hs.push(hash(&rows[c * WORD_CHUNK * embed::ROW..(c + 1) * WORD_CHUNK * embed::ROW]));
        }
        hash(&model_id_preimage(&hs))
    }

    fn start(&self, q: &Req) -> State {
        embed::embed::<Q12>(&self.emb, &embed::WordBlob(&self.word), &q.ids, &q.pos, q.s).unwrap()
    }

    fn answer(&self, q: &Req, st: &State) -> Answer {
        head::answer(&self.head, st, q.kind, q.ans, &q.opts).unwrap()
    }

    /// Whole half layers: hashes after the embedding and after each of the 24 halves.
    fn whole(&self, q: &Req) -> (Vec<[u8; 32]>, Answer) {
        let mut st = self.start(q);
        let mut hs = vec![hash(&st.encode())];
        for (k, w) in self.halves.iter().enumerate() {
            if k % 2 == 0 { step::attn_step::<Q12>(w, &mut st) } else { step::ffn_step::<Q12>(w, &mut st) }.unwrap();
            hs.push(hash(&st.encode()));
        }
        let a = self.answer(q, &st);
        (hs, a)
    }

    /// In pieces under `plan`, every state passed through its canonical bytes (as a contract stores it):
    /// the hash after every piece, whether it ends a half layer, and the answer.
    fn pieces(&self, q: &Req, plan: &Plan) -> (Vec<[u8; 32]>, Vec<bool>, Answer) {
        let mut st = self.start(q);
        let mut hs = vec![hash(&st.encode())];
        let mut ends = vec![true];
        while st.step < step::STEPS {
            let half = st.step;
            step::piece_step_with::<Q12>(plan, &self.halves[half as usize], &mut st).unwrap();
            let b = st.encode();
            let m = state::main_len(st.t);
            let back = State::decode_parts_with(&b[..m], &b[m..], plan).expect("canonical state refused");
            assert!(back.encode() == b, "decode(encode) differs");
            st = back;
            hs.push(hash(&b));
            ends.push(st.step != half);
        }
        assert_eq!(hs.len(), plan.steps(q.ids.len()) as usize - 1, "pieces != plan");
        let a = self.answer(q, &st);
        (hs, ends, a)
    }
}

fn answer_json(kind: u64, a: &Answer) -> Value {
    serde_json::json!({"kind": kind, "probs": a.probs, "pick": a.pick, "span": a.span.map(|[b, e]| vec![b, e])})
}

/// Runs `f` over the requests on a few threads.
fn par<F: Fn(&Req, &Value) + Sync>(rs: &[(Req, &Value)], f: F) {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 4);
    std::thread::scope(|sc| {
        for w in 0..threads {
            let f = &f;
            sc.spawn(move || rs.iter().skip(w).step_by(threads).for_each(|(q, r)| f(q, r)));
        }
    });
}

/// No weights needed: the engine string and the lookup tables of this build are the ones the trace was made with.
#[test]
fn golden_file_matches_this_build() {
    let g = golden();
    assert_eq!(g["format"], "tinydecide-golden-1");
    assert_eq!(g["engine"].as_str().unwrap().as_bytes(), identity::ENGINE, "ENGINE differs from the golden trace");
    for (name, bytes) in identity::tables() {
        assert_eq!(g["tables"][name].as_str().unwrap(), hex(&hash(bytes)), "lookup table {name} differs");
    }
    assert_eq!(g["plan_steps_t320"].as_u64().unwrap(), PLAN.steps(320) as u64);
    assert_eq!(g["requests"].as_array().unwrap().len(), 56);
}

#[test]
fn model_id_matches_golden() {
    let Some(m) = load() else { return };
    let g = golden();
    let id = hex(&m.model_id());
    println!("model_id {id}");
    assert_eq!(g["model_id"].as_str().unwrap(), id, "these weights are not the ones of the golden trace");
}

/// Every state hash and every answer of the 56 golden requests, bit for bit.
#[test]
fn golden_trace() {
    let Some(m) = load() else { return };
    let g = golden();
    let rs = reqs(&g);
    let steps = std::sync::atomic::AtomicUsize::new(0);
    par(&rs, |q, r| {
        let (hs, _, a) = m.pieces(q, &PLAN);
        let want: Vec<&str> = r["hashes"].as_array().unwrap().iter().map(|h| h.as_str().unwrap()).collect();
        assert_eq!(hs.len() + 1, r["steps"].as_u64().unwrap() as usize, "{}: number of steps", q.name);
        assert_eq!(hs.len(), want.len(), "{}: number of states", q.name);
        for (k, (h, w)) in hs.iter().zip(&want).enumerate() {
            assert_eq!(hex(h), *w, "{}: state hash differs at step {k}", q.name);
        }
        assert_eq!(answer_json(r["input"]["kind"].as_u64().unwrap(), &a), r["answer"], "{}: answer differs", q.name);
        steps.fetch_add(hs.len() + 1, std::sync::atomic::Ordering::Relaxed);
    });
    println!("{} requests, {} steps: every state hash and answer equal to the golden trace", rs.len(), steps.into_inner());
}

/// Splitting a half layer into pieces changes the trace of states, never the arithmetic: under the reference plan
/// and two others, the state after every half layer and the answer equal those of whole half layers.
#[test]
fn split_equals_whole() {
    let Some(m) = load() else { return };
    // as fine as possible: every half layer in runs of 12 tokens
    const FINE: Plan = Plan { attn_whole: 0, kv_chunk: 12, q_budget: 1, q_base: 1, ffn_chunk: 12 };
    // uneven runs
    const ODD: Plan = Plan { attn_whole: 30, kv_chunk: 24, q_budget: 20_000, q_base: 100, ffn_chunk: 36 };
    let g = golden();
    let rs = reqs(&g);
    par(&rs, |q, _| {
        let t = q.ids.len();
        let (want, ans) = m.whole(q);
        let plans: &[&Plan] = if t % 3 == 0 { &[&PLAN, &FINE, &ODD] } else { &[&PLAN, &ODD] };
        for plan in plans {
            let (hs, ends, a) = m.pieces(q, plan);
            let at_ends: Vec<[u8; 32]> = hs.iter().zip(&ends).filter(|e| *e.1).map(|e| *e.0).collect();
            assert!(at_ends == want, "{} (T = {t}), {plan:?}: state after a half layer differs", q.name);
            assert_eq!(a, ans, "{} (T = {t}), {plan:?}: answer differs", q.name);
        }
    });
    println!("{} requests: split == whole under 2-3 plans", rs.len());
}
