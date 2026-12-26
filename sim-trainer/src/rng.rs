//! Fast deterministic PRNG (Xoshiro256++ seeded via SplitMix64) with
//! Gaussian and Zipfian samplers. Zero external dependencies.

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn seed(mut x: u64) -> Self {
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    #[inline]
    pub fn range_usize(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % n
    }

    #[inline]
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Log-uniform sample in [lo, hi] (lo > 0).
    #[inline]
    pub fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let l = lo.ln();
        let h = hi.ln();
        (l + (h - l) * self.next_f64()).exp()
    }
}

/// Fast Zipfian sampler over `0..n` with exponent `s >= 0`.
pub struct ZipfSampler {
    n: usize,
    s: f64,
    cdf: Vec<f64>,
}

impl ZipfSampler {
    pub fn new(n: usize, s: f64) -> Self {
        let n = n.max(1);
        if s <= 1e-6 || n == 1 {
            return Self {
                n,
                s: 0.0,
                cdf: Vec::new(),
            };
        }
        // Build exact CDF for n <= 4096 (fast and exact).
        let cap = n.min(8192);
        let mut cdf = Vec::with_capacity(cap);
        let mut acc = 0.0;
        for i in 1..=cap {
            acc += 1.0 / (i as f64).powf(s);
            cdf.push(acc);
        }
        let inv = 1.0 / acc;
        for v in &mut cdf {
            *v *= inv;
        }
        Self { n: cap, s, cdf }
    }

    #[inline]
    pub fn sample(&self, rng: &mut Rng) -> usize {
        if self.s <= 1e-6 || self.n <= 1 {
            return rng.range_usize(self.n);
        }
        let u = rng.next_f64();
        match self.cdf.binary_search_by(|v| v.total_cmp(&u)) {
            Ok(idx) => idx.min(self.n - 1),
            Err(idx) => idx.min(self.n - 1),
        }
    }
}
