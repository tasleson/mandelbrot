pub mod bigfixed;
pub mod floatexp;
pub mod kernels;

use bigfixed::BigFixed;
use floatexp::Floatexp;
use std::cell::RefCell;

struct EngineState {
    center_re: BigFixed,
    center_im: BigFixed,
    ref_f64: Vec<f64>,
    ref_f32: Vec<f32>,
    ref_fe: Vec<Floatexp>,
    ref_len: usize,
    /// String scratch shared with JS (see the ownership note below).
    io: Vec<u8>,
    /// Output pixels of the most recent `render_tile_*` call.
    tile_out: Vec<f32>,
}

impl EngineState {
    fn new() -> Self {
        Self {
            center_re: BigFixed::from_decimal("-0.5", 4),
            center_im: BigFixed::from_decimal("0.0", 4),
            ref_f64: Vec::new(),
            ref_f32: Vec::new(),
            ref_fe: Vec::new(),
            ref_len: 0,
            io: Vec::new(),
            tile_out: Vec::new(),
        }
    }
}

thread_local! {
    static STATE: RefCell<EngineState> = RefCell::new(EngineState::new());
}

pub fn compute_reference_orbit_impl(
    cre: &BigFixed,
    cim: &BigFixed,
    max_iter: u32,
    out_f64: &mut Vec<f64>,
    out_f32: &mut Vec<f32>,
    out_fe: &mut Vec<Floatexp>,
) -> usize {
    let n = cre.limbs.len();
    out_f64.clear();
    out_f32.clear();
    out_fe.clear();

    let cap = (max_iter as usize).min(100_000);
    out_f64.reserve(cap * 2);
    out_f32.reserve(cap * 2);
    out_fe.reserve(cap * 2);

    let mut zr = BigFixed::zero(n);
    let mut zi = BigFixed::zero(n);
    let mut zr2 = BigFixed::zero(n);
    let mut zi2 = BigFixed::zero(n);
    let mut zri = BigFixed::zero(n);
    let mut tmp = BigFixed::zero(n);
    let mut scratch = Vec::with_capacity(2 * n);

    let mut count = 0usize;
    for _ in 0..max_iter {
        let zr_fe = zr.to_floatexp();
        let zi_fe = zi.to_floatexp();
        let zr_64 = zr_fe.to_f64();
        let zi_64 = zi_fe.to_f64();

        out_fe.push(zr_fe);
        out_fe.push(zi_fe);
        out_f64.push(zr_64);
        out_f64.push(zi_64);
        out_f32.push(zr_64 as f32);
        out_f32.push(zi_64 as f32);
        count += 1;

        if zr_64 * zr_64 + zi_64 * zi_64 > 256.0 {
            break;
        }

        // zr2 = zr * zr, zi2 = zi * zi, zri = zr * zi
        BigFixed::mul_into(&zr, &zr, &mut zr2, &mut scratch);
        BigFixed::mul_into(&zi, &zi, &mut zi2, &mut scratch);
        BigFixed::mul_into(&zr, &zi, &mut zri, &mut scratch);

        // next_zr = zr2 - zi2 + cre
        BigFixed::sub_into(&zr2, &zi2, &mut tmp);
        BigFixed::add_into(&tmp, cre, &mut zr);

        // next_zi = 2 * zri + cim
        zri.mul2_inplace();
        BigFixed::add_into(&zri, cim, &mut zi);
    }

    count
}

// ============================================================================
// WASM C-ABI Exports
// ============================================================================
//
// Ownership model: every buffer that crosses the JS<->WASM boundary is owned by
// Rust (inside `EngineState`). JS never allocates in WASM memory and never hands
// Rust a raw pointer. Instead JS asks Rust to size a buffer (`io_reserve`,
// `ref_reserve_*`) or to fill one (`get_center_decimal`, `render_tile_*`), gets
// back a pointer, and copies bytes in or out of linear memory itself. This keeps
// every export safe Rust: no `from_raw_parts`, no allocator exports, and no way
// for a bad pointer or length from JS to cause undefined behavior.
//
// Pointer lifetime: a returned pointer stays valid only until the next call that
// resizes the same buffer, and any call can grow linear memory, which detaches
// `memory.buffer`. JS must therefore create typed-array views from
// `wasm.memory.buffer` immediately after the call that produced the pointer,
// every time, and never cache a view across calls.

/// Build stamp: `"<crate version> <git describe> <unix seconds>"`, three
/// space-separated fields (the git field never contains whitespace). Set by
/// `build.rs`; `SOURCE_DATE_EPOCH` overrides the timestamp.
pub const BUILD_INFO: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " ",
    env!("BUILD_GIT"),
    " ",
    env!("BUILD_EPOCH")
);

/// Upper bound for tile pixel count (guards against absurd allocations).
const MAX_TILE_PIXELS: usize = 1 << 26;

#[no_mangle]
pub extern "C" fn has_simd128() -> u32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        1
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        0
    }
}

/// Resizes the string scratch buffer to exactly `bytes` (zero-filled) and returns
/// a pointer to it. JS writes input strings there before `set_center_decimal`.
/// The pointer is invalidated by the next `io_reserve` / `get_center_decimal`
/// call or by memory growth; rebuild views after every call.
#[no_mangle]
pub extern "C" fn io_reserve(bytes: usize) -> *mut u8 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.io.clear();
        st.io.resize(bytes, 0);
        st.io.as_mut_ptr()
    })
}

/// Pointer to the UTF-8 bytes of [`BUILD_INFO`]. It points at a `static`, so
/// unlike the scratch buffers it is never invalidated (create the view from
/// `memory.buffer` after the call, as always).
#[no_mangle]
pub extern "C" fn build_info_ptr() -> *const u8 {
    BUILD_INFO.as_ptr()
}

/// Length in bytes of [`BUILD_INFO`].
#[no_mangle]
pub extern "C" fn build_info_len() -> usize {
    BUILD_INFO.len()
}

/// Returns a pointer to the string scratch buffer. Read it only after the call
/// that filled it (e.g. `get_center_decimal`); see the pointer-lifetime note above.
#[no_mangle]
pub extern "C" fn io_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().io.as_ptr())
}

/// Sets the view center from two decimal strings using `limbs` limbs of precision.
/// The real part is `io[..re_len]` and the imaginary part `io[re_len..re_len + im_len]`
/// (fill via `io_reserve` first). Returns 1 on success; returns 0 and leaves the
/// center unchanged if the lengths exceed the buffer or either part is not UTF-8.
#[no_mangle]
pub extern "C" fn set_center_decimal(re_len: usize, im_len: usize, limbs: usize) -> u32 {
    let limbs = limbs.max(2);
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let Some(end) = re_len.checked_add(im_len).filter(|&e| e <= st.io.len()) else {
            return 0;
        };
        let (Ok(re_str), Ok(im_str)) = (
            core::str::from_utf8(&st.io[..re_len]),
            core::str::from_utf8(&st.io[re_len..end]),
        ) else {
            return 0;
        };
        let re = BigFixed::from_decimal(re_str, limbs);
        let im = BigFixed::from_decimal(im_str, limbs);
        st.center_re = re;
        st.center_im = im;
        1
    })
}

#[no_mangle]
pub extern "C" fn pan_center(dx_m: f64, dx_e: i32, dy_m: f64, dy_e: i32, limbs: usize) {
    let limbs = limbs.max(2);
    let dx = BigFixed::from_floatexp(Floatexp::new(dx_m, dx_e), limbs);
    let dy = BigFixed::from_floatexp(Floatexp::new(dy_m, dy_e), limbs);

    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if st.center_re.limbs.len() != limbs {
            let re_s = st.center_re.to_decimal(limbs * 19);
            let im_s = st.center_im.to_decimal(limbs * 19);
            st.center_re = BigFixed::from_decimal(&re_s, limbs);
            st.center_im = BigFixed::from_decimal(&im_s, limbs);
        }
        let mut next_re = BigFixed::zero(limbs);
        let mut next_im = BigFixed::zero(limbs);
        BigFixed::add_into(&st.center_re, &dx, &mut next_re);
        BigFixed::add_into(&st.center_im, &dy, &mut next_im);
        st.center_re = next_re;
        st.center_im = next_im;
    });
}

/// Writes the center coordinate (imaginary if `is_im != 0`, else real) as a decimal
/// string with `digits` digits into the string scratch buffer and returns its
/// length in bytes. Read the bytes via `io_ptr()` after this call returns.
#[no_mangle]
pub extern "C" fn get_center_decimal(is_im: u32, digits: usize) -> usize {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let text = if is_im != 0 {
            st.center_im.to_decimal(digits)
        } else {
            st.center_re.to_decimal(digits)
        };
        st.io.clear();
        st.io.extend_from_slice(text.as_bytes());
        st.io.len()
    })
}

#[no_mangle]
pub extern "C" fn get_center_f64(is_im: u32) -> f64 {
    STATE.with(|s| {
        let st = s.borrow();
        if is_im != 0 {
            st.center_im.to_f64()
        } else {
            st.center_re.to_f64()
        }
    })
}

#[no_mangle]
pub extern "C" fn compute_reference(max_iter: u32) -> u32 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let cre = st.center_re.clone();
        let cim = st.center_im.clone();
        let EngineState {
            ref mut ref_f64,
            ref mut ref_f32,
            ref mut ref_fe,
            ref mut ref_len,
            ..
        } = *st;
        let len = compute_reference_orbit_impl(&cre, &cim, max_iter, ref_f64, ref_f32, ref_fe);
        *ref_len = len;
        len as u32
    })
}

// Reference-orbit pointers: valid until the next call that resizes the orbit
// (`compute_reference`, `ref_reserve_*`) or grows memory.

#[no_mangle]
pub extern "C" fn get_ref_f64_ptr() -> *const f64 {
    STATE.with(|s| s.borrow().ref_f64.as_ptr())
}

#[no_mangle]
pub extern "C" fn get_ref_f32_ptr() -> *const f32 {
    STATE.with(|s| s.borrow().ref_f32.as_ptr())
}

#[no_mangle]
pub extern "C" fn get_ref_fe_ptr() -> *const Floatexp {
    STATE.with(|s| s.borrow().ref_fe.as_ptr())
}

#[no_mangle]
pub extern "C" fn get_ref_fe_stride() -> usize {
    core::mem::size_of::<Floatexp>()
}

/// Resizes the f64 reference orbit to `len_pairs` (re, im) pairs (zero-filled),
/// sets the orbit length, and returns a pointer to `len_pairs * 2` f64 values
/// for JS to overwrite. Invalidated by the next resize or memory growth.
#[no_mangle]
pub extern "C" fn ref_reserve_f64(len_pairs: usize) -> *mut f64 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.ref_f64.clear();
        st.ref_f64.resize(len_pairs.saturating_mul(2), 0.0);
        st.ref_len = len_pairs;
        st.ref_f64.as_mut_ptr()
    })
}

/// Like `ref_reserve_f64`, for the Floatexp orbit (`len_pairs * 2` values of
/// `get_ref_fe_stride()` bytes each).
#[no_mangle]
pub extern "C" fn ref_reserve_fe(len_pairs: usize) -> *mut Floatexp {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.ref_fe.clear();
        st.ref_fe
            .resize(len_pairs.saturating_mul(2), Floatexp::ZERO);
        st.ref_len = len_pairs;
        st.ref_fe.as_mut_ptr()
    })
}

/// Sizes `tile_out` for a `tile_w * tile_h` tile, runs `f` with the output slice
/// and the engine state, and returns a pointer to the pixels (null if the tile
/// exceeds `MAX_TILE_PIXELS`). The output vec is moved out of the state while `f`
/// runs so the reference orbit can be borrowed without cloning it.
fn with_tile(tile_w: u32, tile_h: u32, f: impl FnOnce(&mut [f32], &EngineState)) -> *const f32 {
    let Some(n) = (tile_w as usize)
        .checked_mul(tile_h as usize)
        .filter(|&n| n <= MAX_TILE_PIXELS)
    else {
        return core::ptr::null();
    };
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let mut out = core::mem::take(&mut st.tile_out);
        out.clear();
        out.resize(n, 0.0);
        f(&mut out, &st);
        st.tile_out = out;
        st.tile_out.as_ptr()
    })
}

/// Renders a tile with the direct f64 kernel into the Rust-owned tile buffer and
/// returns a pointer to `tile_w * tile_h` f32 values (null if the tile is too
/// large). Invalidated by the next `render_tile_*` call or memory growth.
#[no_mangle]
pub extern "C" fn render_tile_direct(
    tile_x: u32,
    tile_y: u32,
    tile_w: u32,
    tile_h: u32,
    img_w: u32,
    img_h: u32,
    center_re: f64,
    center_im: f64,
    pixel_step: f64,
    max_iter: u32,
) -> *const f32 {
    let geom = kernels::TileGeom {
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        img_w,
        img_h,
    };
    with_tile(tile_w, tile_h, |out, _| {
        kernels::render_direct_f64(out, geom, center_re, center_im, pixel_step, max_iter);
    })
}

/// Renders a tile with the f64 perturbation kernel, using the reference orbit
/// from `compute_reference` or `ref_reserve_f64`. Returns the tile buffer as
/// `render_tile_direct` does.
#[no_mangle]
pub extern "C" fn render_tile_perturb_f64(
    tile_x: u32,
    tile_y: u32,
    tile_w: u32,
    tile_h: u32,
    img_w: u32,
    img_h: u32,
    pixel_step: f64,
    max_iter: u32,
) -> *const f32 {
    let geom = kernels::TileGeom {
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        img_w,
        img_h,
    };
    with_tile(tile_w, tile_h, |out, st| {
        kernels::render_perturbation_f64(out, geom, pixel_step, max_iter, &st.ref_f64, st.ref_len);
    })
}

/// Renders a tile with the Floatexp perturbation kernel, using the reference
/// orbit from `compute_reference` or `ref_reserve_fe`. Returns the tile buffer as
/// `render_tile_direct` does.
#[no_mangle]
pub extern "C" fn render_tile_perturb_fe(
    tile_x: u32,
    tile_y: u32,
    tile_w: u32,
    tile_h: u32,
    img_w: u32,
    img_h: u32,
    step_m: f64,
    step_e: i32,
    max_iter: u32,
) -> *const f32 {
    let geom = kernels::TileGeom {
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        img_w,
        img_h,
    };
    let step = Floatexp::new(step_m, step_e);
    with_tile(tile_w, tile_h, |out, st| {
        kernels::render_perturbation_floatexp(out, geom, step, max_iter, &st.ref_fe, st.ref_len);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_info_format() {
        let f: Vec<&str> = BUILD_INFO.split(' ').collect();
        assert_eq!(f.len(), 3, "{BUILD_INFO}");
        assert_eq!(f[0], env!("CARGO_PKG_VERSION"));
        assert!(!f[1].is_empty());
        assert!(f[2].parse::<u64>().is_ok());
    }

    #[test]
    fn test_floatexp_roundtrip_and_ops() {
        let a = Floatexp::from_f64(3.5);
        let b = Floatexp::from_f64(-1.25);
        assert!(((a + b).to_f64() - 2.25).abs() < 1e-12);
        assert!(((a * b).to_f64() - (-4.375)).abs() < 1e-12);

        // Ultra-small exponent (10^-500 approx 2^-1661)
        let tiny = Floatexp::new(0.75, -1661);
        let tiny2 = tiny * tiny;
        assert_eq!(tiny2.e, -3322);
        assert!((tiny2.m - 0.5625).abs() < 1e-12);
    }

    #[test]
    fn test_bigfixed_decimal_and_mul() {
        let a = BigFixed::from_decimal("-0.75", 4);
        let b = BigFixed::from_decimal("0.5", 4);
        let mut out = BigFixed::zero(4);
        let mut scratch = Vec::new();
        BigFixed::mul_into(&a, &b, &mut out, &mut scratch);
        assert!((out.to_f64() - (-0.375)).abs() < 1e-12);

        let dec = BigFixed::from_decimal("-0.743643887037158704752191506114774", 6);
        let s = dec.to_decimal(33);
        assert!(s.starts_with("-0.7436438870371587047521915061147"));
    }

    #[test]
    fn test_perturbation_matches_direct_and_floatexp() {
        let cre = BigFixed::from_f64(-0.7436438870371587, 4);
        let cim = BigFixed::from_f64(0.13182590420531197, 4);
        let mut ref_f64 = Vec::new();
        let mut ref_f32 = Vec::new();
        let mut ref_fe = Vec::new();
        let max_iter = 500;
        let ref_len = compute_reference_orbit_impl(
            &cre,
            &cim,
            max_iter,
            &mut ref_f64,
            &mut ref_f32,
            &mut ref_fe,
        );

        let w = 32;
        let h = 32;
        let step = 1e-3;
        let mut out_direct = vec![0.0f32; w * h];
        let mut out_pf64 = vec![0.0f32; w * h];
        let mut out_pfe = vec![0.0f32; w * h];

        kernels::render_direct_f64(
            &mut out_direct,
            kernels::TileGeom {
                tile_x: 0,
                tile_y: 0,
                tile_w: w as u32,
                tile_h: h as u32,
                img_w: w as u32,
                img_h: h as u32,
            },
            cre.to_f64(),
            cim.to_f64(),
            step,
            max_iter,
        );
        kernels::render_perturbation_f64(
            &mut out_pf64,
            kernels::TileGeom {
                tile_x: 0,
                tile_y: 0,
                tile_w: w as u32,
                tile_h: h as u32,
                img_w: w as u32,
                img_h: h as u32,
            },
            step,
            max_iter,
            &ref_f64,
            ref_len,
        );
        kernels::render_perturbation_floatexp(
            &mut out_pfe,
            kernels::TileGeom {
                tile_x: 0,
                tile_y: 0,
                tile_w: w as u32,
                tile_h: h as u32,
                img_w: w as u32,
                img_h: h as u32,
            },
            Floatexp::from_f64(step),
            max_iter,
            &ref_fe,
            ref_len,
        );

        for i in 0..(w * h) {
            assert!(
                (out_direct[i] - out_pf64[i]).abs() < 0.05,
                "f64 mismatch at {}: direct={} pf64={}",
                i,
                out_direct[i],
                out_pf64[i]
            );
            assert!(
                (out_pf64[i] - out_pfe[i]).abs() < 1e-4,
                "fe mismatch at {}: pf64={} pfe={}",
                i,
                out_pf64[i],
                out_pfe[i]
            );
        }
    }

    #[test]
    fn test_ultra_deep_zoom_1e350() {
        // 350 digits of precision -> ~20 limbs
        let limbs = 24;
        let cre = BigFixed::from_decimal("-0.743643887037158704752191506114774", limbs);
        let cim = BigFixed::from_decimal("0.131825904205311970493132056385139", limbs);
        let mut ref_f64 = Vec::new();
        let mut ref_f32 = Vec::new();
        let mut ref_fe = Vec::new();
        let max_iter = 200;
        let ref_len = compute_reference_orbit_impl(
            &cre,
            &cim,
            max_iter,
            &mut ref_f64,
            &mut ref_f32,
            &mut ref_fe,
        );
        assert!(ref_len > 10);

        // Pixel step = 2^-1162 (~ 10^-350)
        let step = Floatexp::new(0.5, -1161);
        let mut out_pfe = vec![0.0f32; 16];
        kernels::render_perturbation_floatexp(
            &mut out_pfe,
            kernels::TileGeom {
                tile_x: 0,
                tile_y: 0,
                tile_w: 4,
                tile_h: 4,
                img_w: 4,
                img_h: 4,
            },
            step,
            max_iter,
            &ref_fe,
            ref_len,
        );
        // Should complete cleanly without NaN
        for &v in &out_pfe {
            assert!(!v.is_nan());
        }
    }

    // --- Export (C ABI) tests. STATE is thread_local, so each test is isolated. ---

    fn set_center(re: &str, im: &str, limbs: usize) -> u32 {
        let p = io_reserve(re.len() + im.len());
        let buf = unsafe { core::slice::from_raw_parts_mut(p, re.len() + im.len()) };
        buf[..re.len()].copy_from_slice(re.as_bytes());
        buf[re.len()..].copy_from_slice(im.as_bytes());
        set_center_decimal(re.len(), im.len(), limbs)
    }

    fn center_str(is_im: u32, digits: usize) -> String {
        let n = get_center_decimal(is_im, digits);
        let p = io_ptr();
        let bytes = unsafe { core::slice::from_raw_parts(p, n) };
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    const DEEP_RE: &str = "-0.743643887037158704752191506114774";
    const DEEP_IM: &str = "0.131825904205311970493132056385139";

    #[test]
    fn test_set_get_center_roundtrip() {
        assert_eq!(set_center(DEEP_RE, DEEP_IM, 6), 1);
        assert!(center_str(0, 33).starts_with("-0.7436438870371587047521915061147"));
        assert!(center_str(1, 33).starts_with("0.1318259042053119704931320563851"));
    }

    #[test]
    fn test_set_center_rejects_bad_input() {
        assert_eq!(set_center("-0.25", "0.5", 4), 1);
        let before = (center_str(0, 20), center_str(1, 20));

        // Lengths beyond the buffer, including overflow of the sum.
        io_reserve(4);
        assert_eq!(set_center_decimal(3, 3, 4), 0);
        assert_eq!(set_center_decimal(usize::MAX, 2, 4), 0);

        // Invalid UTF-8 in either half.
        let p = io_reserve(2);
        unsafe { core::slice::from_raw_parts_mut(p, 2) }.copy_from_slice(&[b'1', 0xff]);
        assert_eq!(set_center_decimal(1, 1, 4), 0);
        assert_eq!(set_center_decimal(2, 0, 4), 0);

        assert_eq!((center_str(0, 20), center_str(1, 20)), before);
    }

    #[test]
    fn test_ref_reserve_sets_len() {
        let p = ref_reserve_f64(5);
        assert!(!p.is_null());
        STATE.with(|s| {
            let st = s.borrow();
            assert_eq!(st.ref_len, 5);
            assert_eq!(st.ref_f64.len(), 10);
        });
        ref_reserve_fe(7);
        STATE.with(|s| {
            let st = s.borrow();
            assert_eq!(st.ref_len, 7);
            assert_eq!(st.ref_fe.len(), 14);
        });
    }

    #[test]
    fn test_render_tile_exports_size_and_values() {
        assert_eq!(set_center("-0.5", "0.0", 4), 1);
        let len = compute_reference(100) as usize;
        let n = 8 * 6;
        let expected_len = |p: *const f32| {
            assert!(!p.is_null());
            let v = unsafe { core::slice::from_raw_parts(p, n) }.to_vec();
            STATE.with(|s| assert_eq!(s.borrow().tile_out.len(), n));
            v
        };
        let d = expected_len(render_tile_direct(4, 2, 8, 6, 32, 32, -0.5, 0.0, 0.01, 100));
        let pf = expected_len(render_tile_perturb_f64(4, 2, 8, 6, 32, 32, 0.01, 100));
        let fe = expected_len(render_tile_perturb_fe(4, 2, 8, 6, 32, 32, 0.64, -6, 100));
        assert!(len > 1);
        for i in 0..n {
            assert!((d[i] - pf[i]).abs() < 0.05, "direct vs f64 at {i}");
            assert!((pf[i] - fe[i]).abs() < 1e-4, "f64 vs fe at {i}");
        }
        // Oversized tile is refused rather than allocated.
        assert!(render_tile_direct(0, 0, u32::MAX, u32::MAX, 1, 1, 0.0, 0.0, 1.0, 1).is_null());
    }
}
