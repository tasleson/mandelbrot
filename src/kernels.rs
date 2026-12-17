use crate::floatexp::Floatexp;

/// Geometry of a tile within the full image, in pixels.
#[derive(Clone, Copy, Debug)]
pub struct TileGeom {
    /// Left edge of the tile in the image.
    pub tile_x: u32,
    /// Top edge of the tile in the image.
    pub tile_y: u32,
    /// Tile width.
    pub tile_w: u32,
    /// Tile height.
    pub tile_h: u32,
    /// Full image width.
    pub img_w: u32,
    /// Full image height.
    pub img_h: u32,
}

#[inline(always)]
fn smooth_iter(iter: u32, r2: f64) -> f32 {
    if r2 <= 1.0 {
        return iter as f32;
    }
    let log_zn = (r2 as f32).log2() * 0.5;
    let nu = log_zn.log2();
    (iter as f32 + 1.0 - nu).max(0.0)
}

#[inline(always)]
fn in_cardioid_or_bulb(x: f64, y: f64) -> bool {
    let y2 = y * y;
    // Period-2 bulb: (x + 1)^2 + y^2 < 1/16
    let xp1 = x + 1.0;
    if xp1 * xp1 + y2 < 0.0625 {
        return true;
    }
    // Main cardioid
    let xm = x - 0.25;
    let q = xm * xm + y2;
    q * (q + xm) < 0.25 * y2
}

/// Direct f64 Mandelbrot kernel (for zoom < 10^13).
/// Computes a tile of `(tile_w x tile_h)` pixels starting at `(start_x, start_y)`
/// in an image of `(img_w x img_h)`.
pub fn render_direct_f64(
    out: &mut [f32],
    geom: TileGeom,
    center_re: f64,
    center_im: f64,
    pixel_step: f64,
    max_iter: u32,
) {
    let TileGeom {
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        img_w,
        img_h,
    } = geom;
    let half_w = (img_w as f64) * 0.5;
    let half_h = (img_h as f64) * 0.5;
    let bailout = 256.0_f64;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let bailout_v = f64x2_splat(bailout);
        let two_v = f64x2_splat(2.0);

        for dy in 0..tile_h {
            let py = (tile_y + dy) as f64;
            let ci_val = center_im + (py - half_h) * pixel_step;
            let ci_v = f64x2_splat(ci_val);
            let row_offset = (dy * tile_w) as usize;

            let mut dx = 0u32;
            while dx + 1 < tile_w {
                let px0 = (tile_x + dx) as f64;
                let px1 = px0 + 1.0;
                let cr0 = center_re + (px0 - half_w) * pixel_step;
                let cr1 = center_re + (px1 - half_w) * pixel_step;

                let in0 = in_cardioid_or_bulb(cr0, ci_val);
                let in1 = in_cardioid_or_bulb(cr1, ci_val);
                if in0 && in1 {
                    out[row_offset + dx as usize] = -1.0;
                    out[row_offset + dx as usize + 1] = -1.0;
                    dx += 2;
                    continue;
                }

                let cr_v = f64x2(cr0, cr1);
                let mut zr = f64x2_splat(0.0);
                let mut zi = f64x2_splat(0.0);
                let mut iter0 = 0u32;
                let mut iter1 = 0u32;
                let mut r2_0 = 0.0f64;
                let mut r2_1 = 0.0f64;
                let mut done0 = in0;
                let mut done1 = in1;

                for i in 0..max_iter {
                    let zr2 = f64x2_mul(zr, zr);
                    let zi2 = f64x2_mul(zi, zi);
                    let mag2 = f64x2_add(zr2, zi2);

                    let escaped = f64x2_gt(mag2, bailout_v);
                    let mask = i64x2_bitmask(escaped);
                    if mask != 0 {
                        if !done0 && (mask & 1) != 0 {
                            done0 = true;
                            iter0 = i;
                            r2_0 = f64x2_extract_lane::<0>(mag2);
                        }
                        if !done1 && (mask & 2) != 0 {
                            done1 = true;
                            iter1 = i;
                            r2_1 = f64x2_extract_lane::<1>(mag2);
                        }
                        if done0 && done1 {
                            break;
                        }
                    }

                    let zri = f64x2_mul(zr, zi);
                    zr = f64x2_add(f64x2_sub(zr2, zi2), cr_v);
                    zi = f64x2_add(f64x2_mul(two_v, zri), ci_v);
                }

                out[row_offset + dx as usize] = if done0 && !in0 {
                    smooth_iter(iter0, r2_0)
                } else {
                    -1.0
                };
                out[row_offset + dx as usize + 1] = if done1 && !in1 {
                    smooth_iter(iter1, r2_1)
                } else {
                    -1.0
                };
                dx += 2;
            }

            if dx < tile_w {
                let px = (tile_x + dx) as f64;
                let cr = center_re + (px - half_w) * pixel_step;
                out[row_offset + dx as usize] = direct_pixel_scalar(cr, ci_val, max_iter, bailout);
            }
        }
        return;
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for dy in 0..tile_h {
            let py = (tile_y + dy) as f64;
            let ci = center_im + (py - half_h) * pixel_step;
            let row_offset = (dy * tile_w) as usize;
            for dx in 0..tile_w {
                let px = (tile_x + dx) as f64;
                let cr = center_re + (px - half_w) * pixel_step;
                out[row_offset + dx as usize] = direct_pixel_scalar(cr, ci, max_iter, bailout);
            }
        }
    }
}

#[inline(always)]
fn direct_pixel_scalar(cr: f64, ci: f64, max_iter: u32, bailout: f64) -> f32 {
    if in_cardioid_or_bulb(cr, ci) {
        return -1.0;
    }
    let mut zr = 0.0;
    let mut zi = 0.0;
    for i in 0..max_iter {
        let zr2 = zr * zr;
        let zi2 = zi * zi;
        let mag2 = zr2 + zi2;
        if mag2 > bailout {
            return smooth_iter(i, mag2);
        }
        zi = 2.0 * zr * zi + ci;
        zr = zr2 - zi2 + cr;
    }
    -1.0
}

/// Perturbation f64 Mandelbrot kernel with Zhuoran Rebasing (for zoom 10^12 to 10^145).
/// `ref_orbit` is `[Z0.re, Z0.im, Z1.re, Z1.im, ...]` of length `ref_len * 2`.
pub fn render_perturbation_f64(
    out: &mut [f32],
    geom: TileGeom,
    pixel_step: f64,
    max_iter: u32,
    ref_orbit: &[f64],
    ref_len: usize,
) {
    let TileGeom {
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        img_w,
        img_h,
    } = geom;
    let half_w = (img_w as f64) * 0.5;
    let half_h = (img_h as f64) * 0.5;
    let bailout = 256.0_f64;

    if ref_len == 0 {
        out.fill(-1.0);
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let bailout_v = f64x2_splat(bailout);
        let two_v = f64x2_splat(2.0);

        for dy in 0..tile_h {
            let py = (tile_y + dy) as f64;
            let dci_val = (py - half_h) * pixel_step;
            let dci_v = f64x2_splat(dci_val);
            let row_offset = (dy * tile_w) as usize;

            let mut dx = 0u32;
            while dx + 1 < tile_w {
                let px0 = (tile_x + dx) as f64;
                let px1 = px0 + 1.0;
                let dcr_v = f64x2((px0 - half_w) * pixel_step, (px1 - half_w) * pixel_step);

                let mut dr = f64x2_splat(0.0);
                let mut di = f64x2_splat(0.0);
                let mut m0 = 0usize;
                let mut m1 = 0usize;

                let mut done0 = false;
                let mut done1 = false;
                let mut iter0 = 0u32;
                let mut iter1 = 0u32;
                let mut r2_0 = 0.0f64;
                let mut r2_1 = 0.0f64;

                for i in 0..max_iter {
                    let zr_v = f64x2(ref_orbit[m0 * 2], ref_orbit[m1 * 2]);
                    let zi_v = f64x2(ref_orbit[m0 * 2 + 1], ref_orbit[m1 * 2 + 1]);

                    // z = Z_m + delta
                    let full_r = f64x2_add(zr_v, dr);
                    let full_i = f64x2_add(zi_v, di);
                    let z2 = f64x2_add(f64x2_mul(full_r, full_r), f64x2_mul(full_i, full_i));

                    let escaped = f64x2_gt(z2, bailout_v);
                    let esc_mask = i64x2_bitmask(escaped);
                    if esc_mask != 0 {
                        if !done0 && (esc_mask & 1) != 0 {
                            done0 = true;
                            iter0 = i;
                            r2_0 = f64x2_extract_lane::<0>(z2);
                        }
                        if !done1 && (esc_mask & 2) != 0 {
                            done1 = true;
                            iter1 = i;
                            r2_1 = f64x2_extract_lane::<1>(z2);
                        }
                        if done0 && done1 {
                            break;
                        }
                    }

                    // Zhuoran Rebasing check: |z|^2 < |delta|^2 or m >= ref_len - 1
                    let d2 = f64x2_add(f64x2_mul(dr, dr), f64x2_mul(di, di));
                    let rebase_mask = i64x2_bitmask(f64x2_lt(z2, d2));

                    let mut rebase0 = (rebase_mask & 1) != 0 || m0 + 1 >= ref_len;
                    let mut rebase1 = (rebase_mask & 2) != 0 || m1 + 1 >= ref_len;
                    // Don't rebase on iter 0 when delta == 0
                    if i == 0 {
                        rebase0 = false;
                        rebase1 = false;
                    }

                    if rebase0 || rebase1 {
                        if rebase0 {
                            dr = f64x2_replace_lane::<0>(dr, f64x2_extract_lane::<0>(full_r));
                            di = f64x2_replace_lane::<0>(di, f64x2_extract_lane::<0>(full_i));
                            m0 = 0;
                        }
                        if rebase1 {
                            dr = f64x2_replace_lane::<1>(dr, f64x2_extract_lane::<1>(full_r));
                            di = f64x2_replace_lane::<1>(di, f64x2_extract_lane::<1>(full_i));
                            m1 = 0;
                        }
                        // Re-fetch Z_m for the rebased lane(s)
                        let zr_v2 = f64x2(ref_orbit[m0 * 2], ref_orbit[m1 * 2]);
                        let zi_v2 = f64x2(ref_orbit[m0 * 2 + 1], ref_orbit[m1 * 2 + 1]);
                        let (ndr, ndi) =
                            perturb_step_simd(zr_v2, zi_v2, dr, di, dcr_v, dci_v, two_v);
                        dr = ndr;
                        di = ndi;
                    } else {
                        let (ndr, ndi) = perturb_step_simd(zr_v, zi_v, dr, di, dcr_v, dci_v, two_v);
                        dr = ndr;
                        di = ndi;
                    }
                    m0 += 1;
                    m1 += 1;
                }

                out[row_offset + dx as usize] = if done0 {
                    smooth_iter(iter0, r2_0)
                } else {
                    -1.0
                };
                out[row_offset + dx as usize + 1] = if done1 {
                    smooth_iter(iter1, r2_1)
                } else {
                    -1.0
                };
                dx += 2;
            }

            if dx < tile_w {
                let px = (tile_x + dx) as f64;
                let dcr = (px - half_w) * pixel_step;
                out[row_offset + dx as usize] =
                    perturb_pixel_scalar(dcr, dci_val, max_iter, bailout, ref_orbit, ref_len);
            }
        }
        return;
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for dy in 0..tile_h {
            let py = (tile_y + dy) as f64;
            let dci = (py - half_h) * pixel_step;
            let row_offset = (dy * tile_w) as usize;
            for dx in 0..tile_w {
                let px = (tile_x + dx) as f64;
                let dcr = (px - half_w) * pixel_step;
                out[row_offset + dx as usize] =
                    perturb_pixel_scalar(dcr, dci, max_iter, bailout, ref_orbit, ref_len);
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn perturb_step_simd(
    zr: core::arch::wasm32::v128,
    zi: core::arch::wasm32::v128,
    dr: core::arch::wasm32::v128,
    di: core::arch::wasm32::v128,
    dcr: core::arch::wasm32::v128,
    dci: core::arch::wasm32::v128,
    two: core::arch::wasm32::v128,
) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use core::arch::wasm32::*;
    // new_dr = 2*(zr*dr - zi*di) + (dr*dr - di*di) + dcr
    //        = (2*zr + dr)*dr - (2*zi + di)*di + dcr
    let two_zr_p_dr = f64x2_add(f64x2_mul(two, zr), dr);
    let two_zi_p_di = f64x2_add(f64x2_mul(two, zi), di);
    let new_dr = f64x2_add(
        f64x2_sub(f64x2_mul(two_zr_p_dr, dr), f64x2_mul(two_zi_p_di, di)),
        dcr,
    );
    // new_di = 2*(zr*di + zi*dr + dr*di) + dci
    //        = 2*(zr*di + zi*dr + dr*di) + dci
    let t1 = f64x2_mul(zr, di);
    let t2 = f64x2_mul(zi, dr);
    let t3 = f64x2_mul(dr, di);
    let new_di = f64x2_add(f64x2_mul(two, f64x2_add(f64x2_add(t1, t2), t3)), dci);
    (new_dr, new_di)
}

#[inline(always)]
fn perturb_pixel_scalar(
    dcr: f64,
    dci: f64,
    max_iter: u32,
    bailout: f64,
    ref_orbit: &[f64],
    ref_len: usize,
) -> f32 {
    let mut dr = 0.0;
    let mut di = 0.0;
    let mut m = 0usize;

    for i in 0..max_iter {
        let zr = ref_orbit[m * 2];
        let zi = ref_orbit[m * 2 + 1];
        let full_r = zr + dr;
        let full_i = zi + di;
        let z2 = full_r * full_r + full_i * full_i;
        if z2 > bailout {
            return smooth_iter(i, z2);
        }

        let d2 = dr * dr + di * di;
        let (use_zr, use_zi) = if (i > 0 && z2 < d2) || m + 1 >= ref_len {
            dr = full_r;
            di = full_i;
            m = 0;
            (ref_orbit[0], ref_orbit[1])
        } else {
            (zr, zi)
        };

        let new_dr = (2.0 * use_zr + dr) * dr - (2.0 * use_zi + di) * di + dcr;
        let new_di = 2.0 * (use_zr * di + use_zi * dr + dr * di) + dci;
        dr = new_dr;
        di = new_di;
        m += 1;
    }
    -1.0
}

/// Extended-exponent Perturbation Mandelbrot kernel (for arbitrary zoom > 10^140, e.g., 10^300..10^10000+).
/// `ref_orbit_fe` stores `[Z0.re, Z0.im, Z1.re, Z1.im, ...]` as `Floatexp`.
pub fn render_perturbation_floatexp(
    out: &mut [f32],
    geom: TileGeom,
    pixel_step: Floatexp,
    max_iter: u32,
    ref_orbit_fe: &[Floatexp],
    ref_len: usize,
) {
    let TileGeom {
        tile_x,
        tile_y,
        tile_w,
        tile_h,
        img_w,
        img_h,
    } = geom;
    let half_w = (img_w as f64) * 0.5;
    let half_h = (img_h as f64) * 0.5;
    let bailout = 256.0_f64;

    if ref_len == 0 {
        out.fill(-1.0);
        return;
    }

    for dy in 0..tile_h {
        let py = (tile_y + dy) as f64;
        let dci = Floatexp::from_f64(py - half_h) * pixel_step;
        let row_offset = (dy * tile_w) as usize;

        for dx in 0..tile_w {
            let px = (tile_x + dx) as f64;
            let dcr = Floatexp::from_f64(px - half_w) * pixel_step;

            let mut dr = Floatexp::ZERO;
            let mut di = Floatexp::ZERO;
            let mut m = 0usize;
            let mut escaped = false;
            let mut esc_iter = 0u32;
            let mut esc_r2 = 0.0f64;

            for i in 0..max_iter {
                let zr = ref_orbit_fe[m * 2];
                let zi = ref_orbit_fe[m * 2 + 1];

                let full_r = zr + dr;
                let full_i = zi + di;
                let z2_fe = full_r * full_r + full_i * full_i;
                let z2_f64 = z2_fe.to_f64();
                if z2_f64 > bailout {
                    escaped = true;
                    esc_iter = i;
                    esc_r2 = z2_f64;
                    break;
                }

                let d2_fe = dr * dr + di * di;
                let rebase = (i > 0 && (z2_fe - d2_fe).m < 0.0) || m + 1 >= ref_len;
                let (use_zr, use_zi) = if rebase {
                    dr = full_r;
                    di = full_i;
                    m = 0;
                    (ref_orbit_fe[0], ref_orbit_fe[1])
                } else {
                    (zr, zi)
                };

                // new_dr = (2*zr + dr)*dr - (2*zi + di)*di + dcr
                let two_zr_p_dr = Floatexp::mul_2(use_zr) + dr;
                let two_zi_p_di = Floatexp::mul_2(use_zi) + di;
                let term_r = two_zr_p_dr * dr - two_zi_p_di * di;
                let new_dr = term_r + dcr;

                // new_di = 2*(zr*di + zi*dr + dr*di) + dci
                let t1 = use_zr * di;
                let t2 = use_zi * dr;
                let t3 = dr * di;
                let sum_t = t1 + t2 + t3;
                let new_di = Floatexp::mul_2(sum_t) + dci;

                dr = new_dr;
                di = new_di;
                m += 1;
            }

            out[row_offset + dx as usize] = if escaped {
                smooth_iter(esc_iter, esc_r2)
            } else {
                -1.0
            };
        }
    }
}
