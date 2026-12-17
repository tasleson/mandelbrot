use crate::floatexp::Floatexp;

/// Arbitrary-precision signed fixed-point number (sign-magnitude).
/// `limbs` is little-endian: `limbs[0]` is least significant fractional limb (`2^(-64*(len-1))`),
/// `limbs[len - 1]` is the integer limb (`2^0`).
#[derive(Clone, Debug, PartialEq)]
pub struct BigFixed {
    pub neg: bool,
    pub limbs: Vec<u64>,
}

impl BigFixed {
    pub fn zero(num_limbs: usize) -> Self {
        Self {
            neg: false,
            limbs: vec![0; num_limbs.max(2)],
        }
    }

    pub fn from_i64(val: i64, num_limbs: usize) -> Self {
        let mut res = Self::zero(num_limbs);
        let n = res.limbs.len();
        res.neg = val < 0;
        res.limbs[n - 1] = val.unsigned_abs();
        res
    }

    pub fn from_f64(val: f64, num_limbs: usize) -> Self {
        Self::from_floatexp(Floatexp::from_f64(val), num_limbs)
    }

    pub fn from_floatexp(val: Floatexp, num_limbs: usize) -> Self {
        let mut res = Self::zero(num_limbs);
        if val.m == 0.0 {
            return res;
        }
        res.neg = val.m.is_sign_negative();
        // val = |m| * 2^e, where |m| in [0.5, 1.0)
        // IEEE-754 mantissa of |m|: 53 bits. Specifically |m| * 2^53 is an integer in [2^52, 2^53).
        let abs_m = val.m.abs();
        let bits = abs_m.to_bits();
        // 53-bit integer = |m| * 2^53
        let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
        // Total value = mantissa * 2^(e - 53).
        // Limb `k` has weight 2^(64 * (k - (n - 1))).
        // Bit `b` (total bit position relative to integer unit 2^0) is e - 53 .. e - 1.
        let n = res.limbs.len();
        let base_bit = val.e - 53; // bit 0 of mantissa sits at 2^base_bit
        let zero_bit_offset = (n as i32 - 1) * 64; // bit position of 2^0 in limbs
        let bit_pos = zero_bit_offset + base_bit;

        if bit_pos + 53 <= 0 {
            return Self::zero(num_limbs);
        }
        let limb_idx = bit_pos.div_euclid(64);
        let shift = bit_pos.rem_euclid(64) as u32;

        if limb_idx >= 0 && (limb_idx as usize) < n {
            res.limbs[limb_idx as usize] |= mantissa << shift;
        }
        if shift > 0 && limb_idx + 1 >= 0 && ((limb_idx + 1) as usize) < n {
            res.limbs[(limb_idx + 1) as usize] |= mantissa >> (64 - shift);
        }
        res
    }

    pub fn to_floatexp(&self) -> Floatexp {
        let n = self.limbs.len();
        for i in (0..n).rev() {
            let w = self.limbs[i];
            if w != 0 {
                let lz = w.leading_zeros() as i32;
                let top_bit = (i as i32 - (n as i32 - 1)) * 64 + (63 - lz);
                // Extract up to 64 bits starting from top_bit downward
                let shift_left = lz as u32;
                let mut hi = w << shift_left;
                if shift_left > 0 && i > 0 {
                    hi |= self.limbs[i - 1] >> (64 - shift_left);
                }
                // `hi` has bit 63 set, representing hi * 2^(-64) * 2^(top_bit + 1)
                // Wait: hi / 2^64 is in [0.5, 1.0).
                let m = (hi as f64) * 5.421010862427522e-20; // 2^-64
                let signed_m = if self.neg { -m } else { m };
                return Floatexp::new(signed_m, top_bit + 1);
            }
        }
        Floatexp::ZERO
    }

    pub fn to_f64(&self) -> f64 {
        self.to_floatexp().to_f64()
    }

    pub fn negate(&mut self) {
        if !self.is_zero() {
            self.neg = !self.neg;
        }
    }

    pub fn is_zero(&self) -> bool {
        self.limbs.iter().all(|&x| x == 0)
    }

    /// Compare magnitudes: returns Ordering of |self| vs |other|
    fn cmp_abs(&self, other: &Self) -> core::cmp::Ordering {
        debug_assert_eq!(self.limbs.len(), other.limbs.len());
        for i in (0..self.limbs.len()).rev() {
            if self.limbs[i] != other.limbs[i] {
                return self.limbs[i].cmp(&other.limbs[i]);
            }
        }
        core::cmp::Ordering::Equal
    }

    /// out = a + b (reuses out's buffer)
    pub fn add_into(a: &Self, b: &Self, out: &mut Self) {
        let n = a.limbs.len();
        debug_assert_eq!(n, b.limbs.len());
        debug_assert_eq!(n, out.limbs.len());

        if a.neg == b.neg {
            out.neg = a.neg;
            let mut carry: u128 = 0;
            for i in 0..n {
                let sum = (a.limbs[i] as u128) + (b.limbs[i] as u128) + carry;
                out.limbs[i] = sum as u64;
                carry = sum >> 64;
            }
        } else {
            match a.cmp_abs(b) {
                core::cmp::Ordering::Equal => {
                    out.neg = false;
                    out.limbs.fill(0);
                }
                core::cmp::Ordering::Greater => {
                    out.neg = a.neg;
                    Self::sub_abs_into(&a.limbs, &b.limbs, &mut out.limbs);
                }
                core::cmp::Ordering::Less => {
                    out.neg = b.neg;
                    Self::sub_abs_into(&b.limbs, &a.limbs, &mut out.limbs);
                }
            }
        }
    }

    /// out = a - b
    pub fn sub_into(a: &Self, b: &Self, out: &mut Self) {
        let n = a.limbs.len();
        debug_assert_eq!(n, b.limbs.len());
        debug_assert_eq!(n, out.limbs.len());

        if a.neg != b.neg {
            out.neg = a.neg;
            let mut carry: u128 = 0;
            for i in 0..n {
                let sum = (a.limbs[i] as u128) + (b.limbs[i] as u128) + carry;
                out.limbs[i] = sum as u64;
                carry = sum >> 64;
            }
        } else {
            match a.cmp_abs(b) {
                core::cmp::Ordering::Equal => {
                    out.neg = false;
                    out.limbs.fill(0);
                }
                core::cmp::Ordering::Greater => {
                    out.neg = a.neg;
                    Self::sub_abs_into(&a.limbs, &b.limbs, &mut out.limbs);
                }
                core::cmp::Ordering::Less => {
                    out.neg = !a.neg;
                    Self::sub_abs_into(&b.limbs, &a.limbs, &mut out.limbs);
                }
            }
        }
    }

    #[inline]
    fn sub_abs_into(a: &[u64], b: &[u64], out: &mut [u64]) {
        let mut borrow: i128 = 0;
        for i in 0..a.len() {
            let diff = (a[i] as i128) - (b[i] as i128) - borrow;
            if diff < 0 {
                out[i] = (diff + (1i128 << 64)) as u64;
                borrow = 1;
            } else {
                out[i] = diff as u64;
                borrow = 0;
            }
        }
    }

    /// out = a * b using a scratch buffer of length >= 2 * n
    pub fn mul_into(a: &Self, b: &Self, out: &mut Self, scratch: &mut Vec<u64>) {
        let n = a.limbs.len();
        debug_assert_eq!(n, b.limbs.len());
        debug_assert_eq!(n, out.limbs.len());

        if scratch.len() < 2 * n {
            scratch.resize(2 * n, 0);
        } else {
            scratch[..2 * n].fill(0);
        }

        for i in 0..n {
            let ai = a.limbs[i] as u128;
            if ai == 0 {
                continue;
            }
            let mut carry: u128 = 0;
            // Only need products that contribute to limbs >= n - 2
            let j_start = if i + 2 < n { n - 2 - i } else { 0 };
            for j in j_start..n {
                let prod = ai * (b.limbs[j] as u128) + (scratch[i + j] as u128) + carry;
                scratch[i + j] = prod as u64;
                carry = prod >> 64;
            }
            let mut k = i + n;
            while carry > 0 && k < 2 * n {
                let sum = (scratch[k] as u128) + carry;
                scratch[k] = sum as u64;
                carry = sum >> 64;
                k += 1;
            }
        }

        out.limbs.copy_from_slice(&scratch[(n - 1)..(2 * n - 1)]);
        out.neg = (a.neg != b.neg) && !out.is_zero();
    }

    /// Multiply by 2 in place
    pub fn mul2_inplace(&mut self) {
        let mut carry = 0u64;
        for limb in self.limbs.iter_mut() {
            let next_carry = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next_carry;
        }
    }

    /// Divide magnitude by u64 in place
    fn div_u64_inplace(&mut self, divisor: u64) {
        let d = divisor as u128;
        let mut rem: u128 = 0;
        for i in (0..self.limbs.len()).rev() {
            let cur = (rem << 64) | (self.limbs[i] as u128);
            self.limbs[i] = (cur / d) as u64;
            rem = cur % d;
        }
        if self.is_zero() {
            self.neg = false;
        }
    }

    /// Multiply fractional part (limbs[0..n-1]) by u64 and return integer carry
    fn mul_frac_u64(&mut self, factor: u64) -> u64 {
        let n = self.limbs.len();
        let f = factor as u128;
        let mut carry: u128 = 0;
        for i in 0..(n - 1) {
            let prod = (self.limbs[i] as u128) * f + carry;
            self.limbs[i] = prod as u64;
            carry = prod >> 64;
        }
        carry as u64
    }

    pub fn from_decimal(s: &str, num_limbs: usize) -> Self {
        let s = s.trim();
        if s.is_empty() {
            return Self::zero(num_limbs);
        }
        let (neg, s) = if let Some(rest) = s.strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = s.strip_prefix('+') {
            (false, rest)
        } else {
            (false, s)
        };

        let (int_str, frac_str) = match s.split_once('.') {
            Some((i, f)) => (i, f),
            None => (s, ""),
        };

        let mut res = Self::zero(num_limbs);
        let n = res.limbs.len();

        // Parse fractional part in 9-digit chunks from right to left
        let frac_bytes = frac_str.as_bytes();
        // Limit to reasonable digits based on precision (~20 digits per limb)
        let max_digits = n * 20;
        let used_len = frac_bytes.len().min(max_digits);
        let mut pos = used_len;
        while pos > 0 {
            let start = pos.saturating_sub(9);
            let chunk_str = core::str::from_utf8(&frac_bytes[start..pos]).unwrap_or("0");
            let chunk_val: u64 = chunk_str.parse().unwrap_or(0);
            let pow10: u64 = 10u64.pow((pos - start) as u32);
            // res.limbs[n - 1] += chunk_val; res /= pow10
            let sum = (res.limbs[n - 1] as u128) + (chunk_val as u128);
            res.limbs[n - 1] = sum as u64;
            res.div_u64_inplace(pow10);
            pos = start;
        }

        // Parse integer part
        let int_val: u64 = if int_str.is_empty() {
            0
        } else {
            int_str.parse().unwrap_or(0)
        };
        res.limbs[n - 1] = res.limbs[n - 1].wrapping_add(int_val);
        res.neg = neg && !res.is_zero();
        res
    }

    pub fn to_decimal(&self, digits: usize) -> String {
        let mut tmp = self.clone();
        let n = tmp.limbs.len();
        let int_part = tmp.limbs[n - 1];
        tmp.limbs[n - 1] = 0;

        let mut out = String::new();
        if self.neg {
            out.push('-');
        }
        out.push_str(&int_part.to_string());
        if digits == 0 {
            return out;
        }
        out.push('.');

        let mut remaining = digits;
        while remaining > 0 {
            let take = remaining.min(9);
            let factor = 10u64.pow(take as u32);
            let chunk = tmp.mul_frac_u64(factor);
            let chunk_str = format!("{:0width$}", chunk, width = take);
            out.push_str(&chunk_str);
            remaining -= take;
        }
        out
    }
}
