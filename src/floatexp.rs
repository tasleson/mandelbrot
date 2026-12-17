/// Extended-exponent floating-point number: `m * 2^e`, with `|m| in [0.5, 1.0)` or `m == 0.0`.
/// Enables perturbation calculations at arbitrary zoom depths (10^300, 10^10000, ...).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floatexp {
    pub m: f64,
    pub e: i32,
}

impl Floatexp {
    pub const ZERO: Self = Self { m: 0.0, e: 0 };

    #[inline(always)]
    pub fn from_f64(val: f64) -> Self {
        Self::new(val, 0)
    }

    #[inline(always)]
    pub fn new(mut m: f64, mut e: i32) -> Self {
        if m == 0.0 {
            return Self::ZERO;
        }
        let mut bits = m.to_bits();
        let mut exp_bits = ((bits >> 52) & 0x7FF) as i32;
        if exp_bits == 0 {
            // Subnormal: scale up by 2^54
            const TWO_POW_54: f64 = 18014398509481984.0; // 2^54
            m *= TWO_POW_54;
            e -= 54;
            bits = m.to_bits();
            exp_bits = ((bits >> 52) & 0x7FF) as i32;
        } else if exp_bits == 0x7FF {
            // NaN or Inf
            return Self { m, e: 0 };
        }
        e += exp_bits - 1022;
        let norm_bits = (bits & 0x800F_FFFF_FFFF_FFFF) | (1022u64 << 52);
        Self {
            m: f64::from_bits(norm_bits),
            e,
        }
    }

    #[inline(always)]
    pub fn to_f64(self) -> f64 {
        if self.m == 0.0 {
            return 0.0;
        }
        let new_exp = self.e + 1022;
        if new_exp >= 2047 {
            return if self.m.is_sign_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if new_exp <= 0 {
            if new_exp < -53 {
                return 0.0;
            }
            // Subnormal result
            let scale = f64::from_bits(((new_exp + 54 + 1022) as u64) << 52);
            // Wait: m has exp 1022. We want m * 2^e = (m * 2^54) * 2^(e - 54).
            // Actually simpler: scale by 2^(e):
            const TWO_POW_NEG_54: f64 = 5.551115123125783e-17; // 2^-54
            let shifted = Self {
                m: self.m,
                e: self.e + 54,
            };
            let _ = scale;
            return shifted.to_f64() * TWO_POW_NEG_54;
        }
        let bits = self.m.to_bits();
        let out_bits = (bits & 0x800F_FFFF_FFFF_FFFF) | ((new_exp as u64) << 52);
        f64::from_bits(out_bits)
    }

    #[inline(always)]
    pub fn abs_sq_cmp_gt(re: Self, im: Self, threshold: f64) -> bool {
        let r2 = re * re;
        let i2 = im * im;
        let sum = r2 + i2;
        sum.to_f64() > threshold
    }

    #[inline(always)]
    pub fn mul_2(a: Self) -> Self {
        if a.m == 0.0 {
            Self::ZERO
        } else {
            Self { m: a.m, e: a.e + 1 }
        }
    }

    #[inline(always)]
    pub fn lt_abs_sq(ar: Self, ai: Self, br: Self, bi: Self) -> bool {
        let a2 = ar * ar + ai * ai;
        let b2 = br * br + bi * bi;
        let diff = a2 - b2;
        diff.m < 0.0
    }
}

impl core::ops::Neg for Floatexp {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            m: -self.m,
            e: self.e,
        }
    }
}

impl core::ops::Add for Floatexp {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let (mut a, mut b) = (self, rhs);
        if a.m == 0.0 {
            return b;
        }
        if b.m == 0.0 {
            return a;
        }
        if a.e < b.e {
            core::mem::swap(&mut a, &mut b);
        }
        let diff = a.e - b.e;
        if diff > 54 {
            return a;
        }
        // 2^(-diff) has biased exponent 1023 - diff (always >= 969)
        let scale = f64::from_bits(((1023 - diff) as u64) << 52);
        Self::new(a.m + b.m * scale, a.e)
    }
}

impl core::ops::Sub for Floatexp {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl core::ops::Mul for Floatexp {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        if self.m == 0.0 || rhs.m == 0.0 {
            return Self::ZERO;
        }
        Self::new(self.m * rhs.m, self.e + rhs.e)
    }
}
