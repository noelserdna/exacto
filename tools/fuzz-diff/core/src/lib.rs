//! Differential fuzzing core: one dispatcher, `run(store, cmd, input) -> output`, compiled twice from the same source,
//! natively (host) and to wasm32-unknown-unknown with a smart-contract profile and flags (guest, run in wasmi 0.39.1,
//! the interpreter of the Radix Engine 1.4.0). The host compares the two outputs byte for byte; a panic natively must
//! be a trap in WASM and vice versa.
//!
//! Every command reads a little-endian input and writes a little-endian output. Results that are `Err` are written as a
//! tag and their Debug text, so error paths are compared too.
#![no_std]
extern crate alloc;

use alloc::format;
use alloc::vec::Vec;
use blake2::digest::consts::U32;
use blake2::{Blake2b, Digest};
use exacto::state::State;
use exacto::{embed, head, step, Q12};

pub const CMD_LOAD: u8 = 0;
pub const CMD_TD_TRACE: u8 = 1;
pub const CMD_TD_STEP: u8 = 2;
pub const CMD_TD_HEAD: u8 = 3;
pub const CMD_KERNELS: u8 = 4;

/// Slots: 0..24 the halves (attn0, ffn0, attn1, ...), 24 embedding, 25 word table, 26 head.
pub const SLOT_EMBED: usize = 24;
pub const SLOT_WORD: usize = 25;
pub const SLOT_HEAD: usize = 26;
pub const SLOTS: usize = 40;

pub struct Store {
    pub blobs: Vec<Vec<u8>>,
}

impl Default for Store {
    fn default() -> Self {
        Store { blobs: (0..SLOTS).map(|_| Vec::new()).collect() }
    }
}

pub fn blake(b: &[u8]) -> [u8; 32] {
    let mut h = Blake2b::<U32>::new();
    h.update(b);
    h.finalize().into()
}

/// Little-endian reader; reading past the end panics (the same way on both sides).
pub struct Rd<'a>(pub &'a [u8]);
impl<'a> Rd<'a> {
    pub fn take(&mut self, n: usize) -> &'a [u8] {
        let (h, t) = self.0.split_at(n);
        self.0 = t;
        h
    }
    pub fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    pub fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().unwrap())
    }
    pub fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    pub fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    pub fn i64(&mut self) -> i64 {
        self.u64() as i64
    }
    pub fn u128(&mut self) -> u128 {
        u128::from_le_bytes(self.take(16).try_into().unwrap())
    }
    pub fn u16s(&mut self, n: usize) -> Vec<u16> {
        (0..n).map(|_| self.u16()).collect()
    }
    pub fn i64s(&mut self, n: usize) -> Vec<i64> {
        (0..n).map(|_| self.i64()).collect()
    }
    pub fn rest(&mut self) -> &'a [u8] {
        let r = self.0;
        self.0 = &[];
        r
    }
}

pub struct Out(pub Vec<u8>);
impl Out {
    fn u8(&mut self, v: u8) {
        self.0.push(v)
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    fn bytes(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b)
    }
    fn err<E: core::fmt::Debug>(&mut self, e: E) {
        self.u8(0xEE);
        self.bytes(format!("{e:?}").as_bytes());
    }
}

fn kind_of(k: u8) -> head::Kind {
    [head::Kind::Noul, head::Kind::Choice, head::Kind::Score, head::Kind::Span][(k & 3) as usize]
}

fn answer(o: &mut Out, a: &head::Answer) {
    o.u8(0xAA);
    o.u32(a.probs.len() as u32);
    for &p in &a.probs {
        o.u32(p);
    }
    o.u32(a.pick as u32);
    match a.span {
        Some([b, e]) => {
            o.u8(1);
            o.u16(b);
            o.u16(e);
        }
        None => o.u8(0),
    }
}

/// Question part of a request: kind u8 | ans u16 | n u8 | opts u16[n]
fn question(r: &mut Rd) -> (head::Kind, usize, Vec<usize>) {
    let kind = kind_of(r.u8());
    let ans = r.u16() as usize;
    let n = r.u8() as usize;
    let opts = r.u16s(n).into_iter().map(|j| j as usize).collect();
    (kind, ans, opts)
}

/// t u16 | s u16 | question | ids u16[t] | pos u16[t] | mode u8 (0: full trace, 1: embedding only)
/// -> hash of every state (embedding, then each piece) | answer (or the first error)
fn td_trace(st: &Store, inp: &[u8], o: &mut Out) {
    let mut r = Rd(inp);
    let t = r.u16() as usize;
    let s = r.u16() as usize;
    let (kind, ans, opts) = question(&mut r);
    let ids = r.u16s(t);
    let pos = r.u16s(t);
    let mode = r.u8();
    let mut x = match embed::embed::<Q12>(&st.blobs[SLOT_EMBED], &embed::WordBlob(&st.blobs[SLOT_WORD]), &ids, &pos, s) {
        Ok(x) => x,
        Err(e) => return o.err(e),
    };
    o.u8(0);
    o.bytes(&blake(&x.encode()));
    if mode == 0 {
        while x.step < step::STEPS {
            if let Err(e) = step::piece_step::<Q12>(&st.blobs[x.step as usize], &mut x) {
                return o.err(e);
            }
            o.bytes(&blake(&x.encode()));
        }
    }
    match head::answer(&st.blobs[SLOT_HEAD], &x, kind, ans, &opts) {
        Ok(a) => answer(o, &a),
        Err(e) => o.err(e),
    }
}

/// An arbitrary encoded state -> one piece step with the blob of its step -> hash and length of the new state.
fn td_step(st: &Store, inp: &[u8], o: &mut Out) {
    let Some(mut x) = State::decode(inp) else { return o.u8(0xDD) };
    o.u8(0);
    o.bytes(&blake(&x.encode())); // re-encoding is canonical
    if x.step >= step::STEPS {
        return o.u8(0xD0);
    }
    match step::piece_step::<Q12>(&st.blobs[x.step as usize], &mut x) {
        Ok(()) => {
            let e = x.encode();
            o.u32(e.len() as u32);
            o.bytes(&blake(&e));
            o.u16(x.step);
            o.u16(x.piece);
        }
        Err(e) => o.err(e),
    }
}

/// question | encoded state -> answer
fn td_head(st: &Store, inp: &[u8], o: &mut Out) {
    let mut r = Rd(inp);
    let (kind, ans, opts) = question(&mut r);
    let Some(x) = State::decode(r.rest()) else { return o.u8(0xDD) };
    match head::answer(&st.blobs[SLOT_HEAD], &x, kind, ans, &opts) {
        Ok(a) => answer(o, &a),
        Err(e) => o.err(e),
    }
}

/// n x u64 words -> the scalar kernels on each word
fn kernels(inp: &[u8], o: &mut Out) {
    use exacto::nonlinear::{exp_neg, gelu, isqrt};
    let mut r = Rd(inp);
    while r.0.len() >= 16 {
        let w = r.u64();
        let v = r.u64();
        o.i32(gelu(w as i16));
        o.u32(exp_neg(w as u32));
        o.u64(isqrt(w));
        o.u16(exacto::sat::<12>(w as i64) as u16);
        o.u16(exacto::sat::<8>(v as i64) as u16);
        let sh = (v >> 58) as u32 % 48;
        o.u16(exacto::requant::<12>(w as i32, (w >> 32) as i32, v as i64 >> 8, sh) as u16);
        o.u16(exacto::requant64::<12>(w as i64 >> (v & 31), v as i32, (w as i64) >> 20, sh) as u16);
    }
}

pub fn run(st: &mut Store, cmd: u8, input: Vec<u8>) -> Vec<u8> {
    let mut o = Out(Vec::new());
    match cmd {
        CMD_LOAD => {
            let slot = u32::from_le_bytes(input[..4].try_into().unwrap()) as usize;
            st.blobs[slot] = input[4..].to_vec();
            o.u32(st.blobs[slot].len() as u32);
        }
        CMD_TD_TRACE => td_trace(st, &input, &mut o),
        CMD_TD_STEP => td_step(st, &input, &mut o),
        CMD_TD_HEAD => td_head(st, &input, &mut o),
        CMD_KERNELS => {
            o.u8(0);
            kernels(&input, &mut o)
        }
        _ => o.u8(0xFF),
    }
    o.0
}
