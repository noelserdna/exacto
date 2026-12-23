//! Differential fuzzing, native against WASM, and between platforms.
//!
//!   fuzz-host <weights dir> <guest.wasm> <out.json> [seed] [counts]
//!
//! weights dir: the integer blobs (weights/int12, from tools/export_int.py).
//!
//! counts: comma-separated `name=n` overriding the defaults (see `DEFAULTS`); `name=0` skips a category.
//! Each case is generated from a SplitMix64 seeded with (seed, category, index), serialised, and run twice through
//! `fuzz_core::run`: natively (panics caught) and in the guest WASM in wasmi 0.39.1 (the Radix Engine 1.4.0
//! interpreter, same lazy-translation config). The outputs must be equal byte for byte; a native panic must be a
//! WASM trap and vice versa. A digest of every native output per category lets two platforms (x86-64, arm64) be
//! compared with the same seed.
use fuzz_core::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

use exacto::{embed, Q12};

/// SplitMix64.
struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

const DEFAULTS: &[(&str, usize)] = &[
    ("td_full", 300),
    ("td_embed_head", 3000),
    ("td_step_adv", 3000),
    ("td_head_adv", 6000),
    ("kernels", 100),
];

// ------------------------------------------------------------------------------------------------ WASM side

struct Guest {
    store: wasmi::Store<()>,
    mem: wasmi::Memory,
    alloc: wasmi::TypedFunc<u32, u32>,
    free: wasmi::TypedFunc<(u32, u32), ()>,
    run: wasmi::TypedFunc<(u32, u32, u32), u64>,
}

impl Guest {
    fn new(engine: &wasmi::Engine, module: &wasmi::Module) -> Guest {
        let mut store = wasmi::Store::new(engine, ());
        let linker = wasmi::Linker::<()>::new(engine);
        let inst = linker.instantiate(&mut store, module).unwrap().start(&mut store).unwrap();
        let mem = inst.get_memory(&store, "memory").unwrap();
        let alloc = inst.get_typed_func(&store, "fz_alloc").unwrap();
        let free = inst.get_typed_func(&store, "fz_free").unwrap();
        let run = inst.get_typed_func(&store, "fz_run").unwrap();
        Guest { store, mem, alloc, free, run }
    }

    fn call(&mut self, cmd: u8, input: &[u8]) -> Result<Vec<u8>, String> {
        let p = self.alloc.call(&mut self.store, input.len() as u32).map_err(|e| format!("alloc trap: {e}"))?;
        self.mem.write(&mut self.store, p as usize, input).unwrap();
        let r = self.run.call(&mut self.store, (cmd as u32, p, input.len() as u32)).map_err(|e| format!("{e}"))?;
        let (op, n) = ((r >> 32) as u32, r as u32);
        let mut out = vec![0u8; n as usize];
        self.mem.read(&self.store, op as usize, &mut out).unwrap();
        self.free.call(&mut self.store, (op, n)).map_err(|e| format!("free trap: {e}"))?;
        Ok(out)
    }
}

struct Pair {
    engine: wasmi::Engine,
    module: wasmi::Module,
    guest: Guest,
    native: Store,
    loads: Vec<(u8, Vec<u8>)>,
    reinstances: usize,
}

#[derive(Default)]
struct Stats {
    cases: usize,
    ok: usize,
    err_results: usize,
    panics_both: usize,
    mismatches: Vec<Value>,
    native: Duration,
    wasm: Duration,
    digest: Vec<u8>,
    notes: BTreeMap<String, usize>,
}

impl Pair {
    fn load(&mut self, slot: usize, b: &[u8]) {
        let mut inp = (slot as u32).to_le_bytes().to_vec();
        inp.extend_from_slice(b);
        let a = run(&mut self.native, CMD_LOAD, inp.clone());
        let w = self.guest.call(CMD_LOAD, &inp).unwrap();
        assert_eq!(a, w);
        self.loads.push((slot as u8, inp));
    }

    /// After a trap the guest's allocator may be in any state: start a fresh instance with the same blobs.
    fn reinstance(&mut self) {
        self.guest = Guest::new(&self.engine, &self.module);
        for (_, inp) in &self.loads {
            self.guest.call(CMD_LOAD, inp).unwrap();
        }
        self.reinstances += 1;
    }

    fn check(&mut self, st: &mut Stats, cat: &str, cmd: u8, input: Vec<u8>) {
        st.cases += 1;
        let t0 = Instant::now();
        let n = catch_unwind(AssertUnwindSafe(|| run(&mut self.native, cmd, input.clone())));
        st.native += t0.elapsed();
        let t1 = Instant::now();
        let w = self.guest.call(cmd, &input);
        st.wasm += t1.elapsed();
        let mut h = st.digest.clone();
        match (&n, &w) {
            (Ok(a), Ok(b)) if a == b => {
                // outputs that start with an error tag (the first thing the command did was refused)
                if matches!(a.first(), Some(0xEE | 0xDD | 0xD0)) {
                    st.err_results += 1;
                    let txt: String = a[1..].iter().take_while(|c| c.is_ascii_alphanumeric() || **c == b'(' || **c == b')').map(|&c| c as char).collect();
                    *st.notes.entry(format!("error {:02x} {txt}", a[0])).or_default() += 1;
                } else {
                    st.ok += 1;
                }
                h.extend_from_slice(a);
            }
            (Err(_), Err(_)) => {
                st.panics_both += 1;
                h.extend_from_slice(b"PANIC");
                self.reinstance();
            }
            _ => {
                let show = |r: &Result<Vec<u8>, String>| match r {
                    Ok(v) => json!({"ok": hex::encode(&v[..v.len().min(512)]), "len": v.len()}),
                    Err(e) => json!({"trap": e}),
                };
                let nn: Result<Vec<u8>, String> = n.as_ref().map(|v| v.clone()).map_err(|_| "native panic".to_string());
                let file = format!("mismatch-{cat}-{}.bin", st.cases);
                std::fs::write(&file, &input).ok(); // in the working directory
                if st.mismatches.len() < 20 {
                    st.mismatches.push(json!({"case": st.cases, "cmd": cmd, "input_file": file, "input_len": input.len(),
                        "input_head": hex::encode(&input[..input.len().min(256)]), "native": show(&nn), "wasm": show(&w)}));
                } else {
                    st.mismatches.push(json!({"case": st.cases}));
                }
                eprintln!("MISMATCH {cat} case {} cmd {cmd}: native {:?} wasm {:?}", st.cases, nn.as_ref().map(|v| v.len()), w.as_ref().map(|v| v.len()));
                if w.is_err() {
                    self.reinstance();
                }
            }
        }
        st.digest = fuzz_core::blake(&h).to_vec();
    }
}

// ------------------------------------------------------------------------------------------------ generators

struct R(SplitMix);
impl R {
    fn u(&mut self) -> u64 {
        self.0.next()
    }
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.u() % n
        }
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }
    fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len() as u64) as usize]
    }
}

fn rng(seed: u64, cat: usize, i: usize) -> R {
    let mut s = SplitMix(seed ^ (cat as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
    s.next();
    R(s)
}

struct Req {
    t: usize,
    s: usize,
    kind: u8,
    ans: u16,
    opts: Vec<u16>,
    ids: Vec<u16>,
    pos: Vec<u16>,
}

const T_EDGES: &[usize] = &[2, 3, 4, 12, 13, 24, 25, 40, 62, 63, 96, 97, 107, 108, 109, 127, 128, 129, 191, 192, 193, 200, 287, 288, 289, 300, 318, 319, 320];

/// A request a contract would accept (layout as in the golden trace), with edge cases; `bad` adds requests outside it.
fn gen_req(r: &mut R, t_max: usize, bad: bool) -> Req {
    let t = if r.chance(35) { r.pick(T_EDGES).min(t_max) } else { r.range(2, t_max as u64) as usize };
    let lo = t.saturating_sub(192).max(1);
    let hi = 128.min(t - 1).max(lo);
    let s = match r.below(4) {
        0 => lo,
        1 => hi,
        _ => r.range(lo as u64, hi as u64) as usize,
    };
    let tok = |r: &mut R| -> u16 {
        match r.below(10) {
            0 => 0,
            1 => 15999,
            2 => r.range(0, 5) as u16,
            _ => r.below(16000) as u16,
        }
    };
    let ids: Vec<u16> = (0..t).map(|_| tok(r)).collect();
    let pos: Vec<u16> = match r.below(4) {
        0 => (0..t).map(|_| { let z = r.below(512) as u16; r.pick(&[0u16, 511, z]) }).collect(),
        1 => (0..t).map(|_| r.below(512) as u16).collect(),
        _ => {
            // as the official encoder lays them out: message 0..s, question from p_q on
            let pq = r.range(s as u64, (512 - (t - s)) as u64) as usize;
            (0..t).map(|j| if j < s { j as u16 } else { (pq + j - s) as u16 }).collect()
        }
    };
    let kind = r.below(4) as u8;
    let q = |r: &mut R| r.range(s as u64, t as u64 - 1) as u16;
    let ans = q(r);
    let opts: Vec<u16> = if kind == 1 || kind == 2 {
        let n = match r.below(4) {
            0 => 2,
            1 => 32,
            _ => r.range(2, 32) as usize,
        };
        (0..n).map(|_| q(r)).collect()
    } else {
        vec![]
    };
    let mut q = Req { t, s, kind, ans, opts, ids, pos };
    if bad {
        match r.below(9) {
            0 => q.ids[r.below(t as u64) as usize] = r.range(16000, 65535) as u16,
            1 => q.pos[r.below(t as u64) as usize] = r.range(512, 65535) as u16,
            2 => q.s = t,
            3 => q.ans = r.pick(&[0, (t as u16).saturating_sub(1).min(q.s as u16 - 1), t as u16, 65535]),
            4 => q.opts = (0..r.pick(&[0usize, 1, 33, 40])).map(|_| r.range(q.s as u64, t as u64 - 1) as u16).collect(),
            5 => {
                q.t = 1;
                q.s = 1;
                q.ids.truncate(1);
                q.pos.truncate(1);
                q.ans = 0;
            }
            6 => q.s = 0,
            7 => q.kind = r.range(4, 255) as u8,
            _ => q.opts.push(t as u16 + r.below(10) as u16),
        }
    }
    q
}

fn put_question(b: &mut Vec<u8>, q: &Req) {
    b.push(q.kind);
    b.extend_from_slice(&q.ans.to_le_bytes());
    b.push(q.opts.len() as u8);
    for o in &q.opts {
        b.extend_from_slice(&o.to_le_bytes());
    }
}

fn trace_input(q: &Req, mode: u8) -> Vec<u8> {
    let mut b = vec![];
    b.extend_from_slice(&(q.t as u16).to_le_bytes());
    b.extend_from_slice(&(q.s as u16).to_le_bytes());
    put_question(&mut b, q);
    for v in q.ids.iter().chain(q.pos.iter()) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.push(mode);
    b
}

/// An embedded state with step/piece and activations chosen by the fuzzer (honest layout, adversarial values).
fn adv_state(r: &mut R, m: &Model, q: &Req, step: u16) -> Option<Vec<u8>> {
    let mut x = embed::embed::<Q12>(&m.emb, &embed::WordBlob(&m.word), &q.ids, &q.pos, q.s).ok()?;
    x.step = step;
    x.piece = 0;
    x.kv = None;
    let mode = r.below(5);
    let n = q.t * exacto::state::D;
    for v in x.x[..n].iter_mut() {
        *v = match mode {
            0 => *v,                                         // honest embedding values
            1 => r.pick(&[2047, -2048, 0, 1, -1]),            // 12-bit saturation
            2 => r.pick(&[i16::MAX, i16::MIN, 2048, -2049]), // outside Q12 (not canonical)
            3 => (r.u() as i16) >> 4,                        // random in range
            _ => if r.chance(10) { r.u() as i16 } else { *v },
        };
    }
    let mut e = catch_unwind(AssertUnwindSafe(|| x.encode())).ok()?;
    if r.chance(15) {
        // flip bytes anywhere (header included)
        for _ in 0..r.range(1, 4) {
            let i = r.below(e.len() as u64) as usize;
            e[i] ^= 1 << r.below(8);
        }
    }
    if r.chance(3) {
        let l = r.below(e.len() as u64) as usize;
        e.truncate(l);
    }
    Some(e)
}

struct Model {
    halves: Vec<Vec<u8>>,
    emb: Vec<u8>,
    word: Vec<u8>,
    head: Vec<u8>,
}

// ------------------------------------------------------------------------------------------------ main

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (root, wasm_path, out_path) = (&a[0], &a[1], &a[2]);
    let seed: u64 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(20261222);
    let mut counts: BTreeMap<String, usize> = DEFAULTS.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    if let Some(c) = a.get(4) {
        for kv in c.split(',').filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').unwrap();
            assert!(counts.contains_key(k), "unknown category {k}");
            counts.insert(k.into(), v.parse().unwrap());
        }
    }
    let rd = |n: &str| std::fs::read(format!("{root}/{n}")).unwrap_or_else(|_| panic!("missing {root}/{n}"));
    let wasm = std::fs::read(wasm_path).unwrap();
    let mut cfg = wasmi::Config::default();
    cfg.compilation_mode(wasmi::CompilationMode::LazyTranslation); // as radix-engine 1.4.0 vm/wasm/wasmi.rs
    let engine = wasmi::Engine::new(&cfg);
    let module = wasmi::Module::new(&engine, &wasm[..]).unwrap();
    let guest = Guest::new(&engine, &module);
    let mut p = Pair { engine, module, guest, native: Store::default(), loads: vec![], reinstances: 0 };
    let t_start = Instant::now();

    let need_td = ["td_full", "td_embed_head", "td_step_adv", "td_head_adv"].iter().any(|k| counts[*k] > 0);
    let model = need_td.then(|| {
        let m = Model {
            halves: (0..12).flat_map(|l| [rd(&format!("attn{l}.bin")), rd(&format!("ffn{l}.bin"))]).collect(),
            emb: rd("embed.bin"),
            word: rd("word.bin"),
            head: rd("head.bin"),
        };
        for (i, h) in m.halves.iter().enumerate() {
            p.load(i, h);
        }
        p.load(SLOT_EMBED, &m.emb);
        p.load(SLOT_WORD, &m.word);
        p.load(SLOT_HEAD, &m.head);
        m
    });
    let mut results = serde_json::Map::new();
    let mut extra: BTreeMap<&str, Value> = BTreeMap::new();
    for (ci, (cat, _)) in DEFAULTS.iter().enumerate() {
        let n = counts[*cat];
        if n == 0 {
            continue;
        }
        let mut st = Stats::default();
        let t_cat = Instant::now();
        let mut t_hist: BTreeMap<usize, usize> = BTreeMap::new();
        let from: usize = std::env::var("FUZZ_FROM").ok().map(|s| s.parse().unwrap()).unwrap_or(0);
        for i in from..from + n {
            let mut r = rng(seed, ci, i);
            match *cat {
                "td_full" => {
                    // a third of the cases at the long end (T 289..320), where the split plan is busiest
                    let q = if i % 3 == 0 {
                        let mut q = gen_req(&mut r, 320, false);
                        while q.t < 289 {
                            q = gen_req(&mut r, 320, false);
                        }
                        q
                    } else {
                        { let b = r.chance(4); gen_req(&mut r, 320, b) }
                    };
                    *t_hist.entry(q.t / 32 * 32).or_default() += 1;
                    p.check(&mut st, cat, CMD_TD_TRACE, trace_input(&q, 0));
                }
                "td_embed_head" => {
                    let q = { let b = r.chance(25); gen_req(&mut r, 320, b) };
                    *t_hist.entry(q.t / 32 * 32).or_default() += 1;
                    p.check(&mut st, cat, CMD_TD_TRACE, trace_input(&q, 1));
                }
                "td_step_adv" => {
                    let m = model.as_ref().unwrap();
                    let q = gen_req(&mut r, 320, false);
                    let k = r.below(24) as u16;
                    let Some(e) = adv_state(&mut r, m, &q, k) else {
                        *st.notes.entry("skipped (encode refused)".into()).or_default() += 1;
                        continue;
                    };
                    *t_hist.entry(q.t / 32 * 32).or_default() += 1;
                    p.check(&mut st, cat, CMD_TD_STEP, e);
                }
                "td_head_adv" => {
                    let m = model.as_ref().unwrap();
                    let q = { let b = r.chance(10); gen_req(&mut r, 320, b) };
                    let q2 = Req { ids: q.ids.iter().map(|&i| i.min(15999)).collect(), pos: q.pos.iter().map(|&x| x.min(511)).collect(), s: q.s.clamp(1, q.t), ..q };
                    let step = if r.chance(90) { 24 } else { r.below(24) as u16 };
                    let Some(e) = adv_state(&mut r, m, &q2, step) else {
                        *st.notes.entry("skipped (embed or encode refused)".into()).or_default() += 1;
                        continue;
                    };
                    let mut b = vec![];
                    put_question(&mut b, &q2);
                    b.extend_from_slice(&e);
                    *t_hist.entry(q2.t / 32 * 32).or_default() += 1;
                    p.check(&mut st, cat, CMD_TD_HEAD, b);
                }
                "kernels" => {
                    let mut b = vec![];
                    for _ in 0..1000 {
                        let w = match r.below(5) {
                            0 => r.pick(&[0u64, 1, u64::MAX, i64::MAX as u64, i64::MIN as u64, 2047, 2048, (-2048i64) as u64, (-2049i64) as u64, 4095, 4096]),
                            1 => r.u() >> r.below(64),
                            _ => r.u(),
                        };
                        let v = if r.chance(20) { r.pick(&[0u64, u64::MAX, 1 << 63]) } else { r.u() };
                        b.extend_from_slice(&w.to_le_bytes());
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                    p.check(&mut st, cat, CMD_KERNELS, b);
                }
                _ => unreachable!(),
            }
            if (i + 1) % 1000 == 0 || (*cat == "td_full" && (i + 1) % 20 == 0) {
                eprintln!("{cat} {}/{} mismatches {} ({:.0} s)", i + 1, from + n, st.mismatches.len(), t_start.elapsed().as_secs_f64());
            }
        }
        let mut v = json!({"cases": st.cases, "equal_ok": st.ok, "equal_err_result": st.err_results, "panic_trap_both": st.panics_both,
            "mismatches": st.mismatches.len(), "mismatch_examples": st.mismatches,
            "native_s": st.native.as_secs_f64(), "wasm_s": st.wasm.as_secs_f64(), "wall_s": t_cat.elapsed().as_secs_f64(),
            "native_digest": hex::encode(&st.digest)});
        if !t_hist.is_empty() {
            v["t_histogram_by_32"] = json!(t_hist);
        }
        if !st.notes.is_empty() {
            v["notes"] = json!(st.notes);
        }
        eprintln!("{cat}: {v}");
        results.insert(cat.to_string(), v);
        extra.insert("reinstances", json!(p.reinstances));
    }
    let total: usize = results.values().map(|v| v["cases"].as_u64().unwrap() as usize).sum();
    let mism: usize = results.values().map(|v| v["mismatches"].as_u64().unwrap() as usize).sum();
    let out = json!({
        "seed": seed, "counts": counts, "arch": std::env::consts::ARCH, "os": std::env::consts::OS,
        "wasm": wasm_path, "wasm_blake2b": hex::encode(fuzz_core::blake(&wasm)), "interpreter": "wasmi 0.39.1 (LazyTranslation)",
        "case_index_from": std::env::var("FUZZ_FROM").unwrap_or("0".into()), "total_cases": total, "total_mismatches": mism, "wall_s": t_start.elapsed().as_secs_f64(),
        "guest_reinstances": p.reinstances, "categories": results,
    });
    std::fs::write(out_path, serde_json::to_string_pretty(&out).unwrap()).unwrap();
    println!("{} cases, {} mismatches, {:.0} s -> {out_path}", total, mism, t_start.elapsed().as_secs_f64());
}
