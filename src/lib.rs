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

#[no_mangle]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(bytes);
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

/// Frees a buffer obtained from `alloc`.
///
/// # Safety
/// `ptr` must be null, or a pointer returned by `alloc(bytes)` with the same `bytes`
/// that has not already been freed. The buffer must not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, bytes: usize) {
    if !ptr.is_null() && bytes > 0 {
        drop(Vec::from_raw_parts(ptr, 0, bytes));
    }
}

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

/// Sets the view center from two decimal strings, using `limbs` limbs of precision.
///
/// # Safety
/// `re_ptr`/`re_len` and `im_ptr`/`im_len` must each denote a valid, readable region
/// of WASM memory (e.g. allocated via `alloc`). Invalid UTF-8 is treated as "0".
#[no_mangle]
pub unsafe extern "C" fn set_center_decimal(
    re_ptr: *const u8,
    re_len: usize,
    im_ptr: *const u8,
    im_len: usize,
    limbs: usize,
) {
    let re_slice = core::slice::from_raw_parts(re_ptr, re_len);
    let im_slice = core::slice::from_raw_parts(im_ptr, im_len);
    let re_str = core::str::from_utf8(re_slice).unwrap_or("0");
    let im_str = core::str::from_utf8(im_slice).unwrap_or("0");
    let limbs = limbs.max(2);

    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.center_re = BigFixed::from_decimal(re_str, limbs);
        st.center_im = BigFixed::from_decimal(im_str, limbs);
    });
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
/// string with `digits` digits into `out_ptr` and returns the number of bytes written.
///
/// # Safety
/// `out_ptr` must be valid for writes of `max_len` bytes. At most `max_len` bytes are
/// written; longer output is truncated.
#[no_mangle]
pub unsafe extern "C" fn get_center_decimal(
    is_im: u32,
    digits: usize,
    out_ptr: *mut u8,
    max_len: usize,
) -> usize {
    let s_out = STATE.with(|s| {
        let st = s.borrow();
        if is_im != 0 {
            st.center_im.to_decimal(digits)
        } else {
            st.center_re.to_decimal(digits)
        }
    });
    let bytes = s_out.as_bytes();
    let copy_len = bytes.len().min(max_len);
    core::ptr::copy_nonoverlapping(bytes.as_ptr(), out_ptr, copy_len);
    copy_len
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

/// Replaces the f64 reference orbit with `len_pairs` (re, im) pairs read from `ptr`.
///
/// # Safety
/// `ptr` must be properly aligned for `f64` and valid for reads of `len_pairs * 2`
/// f64 values.
#[no_mangle]
pub unsafe extern "C" fn set_ref_f64(ptr: *const f64, len_pairs: usize) {
    let slice = core::slice::from_raw_parts(ptr, len_pairs * 2);
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.ref_f64.clear();
        st.ref_f64.extend_from_slice(slice);
        st.ref_len = len_pairs;
    });
}

/// Replaces the Floatexp reference orbit with `len_pairs` (re, im) pairs read from `ptr`.
///
/// # Safety
/// `ptr` must be properly aligned for `Floatexp` and valid for reads of
/// `len_pairs * 2` `Floatexp` values.
#[no_mangle]
pub unsafe extern "C" fn set_ref_fe(ptr: *const Floatexp, len_pairs: usize) {
    let slice = core::slice::from_raw_parts(ptr, len_pairs * 2);
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.ref_fe.clear();
        st.ref_fe.extend_from_slice(slice);
        st.ref_len = len_pairs;
    });
}

/// Renders a tile with the direct f64 kernel into `out_ptr`.
///
/// # Safety
/// `out_ptr` must be aligned for `f32` and valid for writes of `tile_w * tile_h`
/// f32 values, and must not overlap other live references.
#[no_mangle]
pub unsafe extern "C" fn render_tile_direct(
    out_ptr: *mut f32,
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
) {
    let out = core::slice::from_raw_parts_mut(out_ptr, (tile_w * tile_h) as usize);
    let geom = kernels::TileGeom {
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        img_w,
        img_h,
    };
    kernels::render_direct_f64(out, geom, center_re, center_im, pixel_step, max_iter);
}

/// Renders a tile with the f64 perturbation kernel, using the reference orbit
/// previously set by `compute_reference` or `set_ref_f64`.
///
/// # Safety
/// `out_ptr` must be aligned for `f32` and valid for writes of `tile_w * tile_h`
/// f32 values, and must not overlap other live references.
#[no_mangle]
pub unsafe extern "C" fn render_tile_perturb_f64(
    out_ptr: *mut f32,
    tile_x: u32,
    tile_y: u32,
    tile_w: u32,
    tile_h: u32,
    img_w: u32,
    img_h: u32,
    pixel_step: f64,
    max_iter: u32,
) {
    let out = core::slice::from_raw_parts_mut(out_ptr, (tile_w * tile_h) as usize);
    let geom = kernels::TileGeom {
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        img_w,
        img_h,
    };
    STATE.with(|s| {
        let st = s.borrow();
        kernels::render_perturbation_f64(out, geom, pixel_step, max_iter, &st.ref_f64, st.ref_len);
    });
}

/// Renders a tile with the Floatexp perturbation kernel, using the reference orbit
/// previously set by `compute_reference` or `set_ref_fe`.
///
/// # Safety
/// `out_ptr` must be aligned for `f32` and valid for writes of `tile_w * tile_h`
/// f32 values, and must not overlap other live references.
#[no_mangle]
pub unsafe extern "C" fn render_tile_perturb_fe(
    out_ptr: *mut f32,
    tile_x: u32,
    tile_y: u32,
    tile_w: u32,
    tile_h: u32,
    img_w: u32,
    img_h: u32,
    step_m: f64,
    step_e: i32,
    max_iter: u32,
) {
    let out = core::slice::from_raw_parts_mut(out_ptr, (tile_w * tile_h) as usize);
    let geom = kernels::TileGeom {
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        img_w,
        img_h,
    };
    let step = Floatexp::new(step_m, step_e);
    STATE.with(|s| {
        let st = s.borrow();
        kernels::render_perturbation_floatexp(out, geom, step, max_iter, &st.ref_fe, st.ref_len);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
