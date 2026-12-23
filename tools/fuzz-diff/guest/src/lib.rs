//! WASM side of tools/fuzz-diff: exports the same `fuzz_core::run` the host calls natively.
use fuzz_core::Store;

static mut STORE: Option<Store> = None;

#[no_mangle]
pub extern "C" fn fz_alloc(n: u32) -> u32 {
    Box::into_raw(vec![0u8; n as usize].into_boxed_slice()) as *mut u8 as u32
}

#[no_mangle]
pub unsafe extern "C" fn fz_free(p: u32, n: u32) {
    drop(Box::from_raw(core::ptr::slice_from_raw_parts_mut(p as *mut u8, n as usize)));
}

/// Takes ownership of the input (from fz_alloc); returns ptr << 32 | len of the output (free it with fz_free).
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn fz_run(cmd: u32, p: u32, n: u32) -> u64 {
    let input = Box::from_raw(core::ptr::slice_from_raw_parts_mut(p as *mut u8, n as usize)).into_vec();
    let st = STORE.get_or_insert_with(Store::default);
    let out = fuzz_core::run(st, cmd as u8, input).into_boxed_slice();
    let len = out.len() as u64;
    ((Box::into_raw(out) as *mut u8 as u32 as u64) << 32) | len
}
