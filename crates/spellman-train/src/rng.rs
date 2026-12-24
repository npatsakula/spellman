//! Deterministic SplitMix64-seeded Xoshiro256++ PRNG for reproducible
//! training (row balancing, epoch shuffling, head init, lexical dropout).

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Seed a new generator deterministically using SplitMix64.
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let mut next = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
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
        let result = (self.s[0].wrapping_add(self.s[3]))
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

    /// Uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa precision -> exact multiple of 2^-24.
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Uniform `f32` in `[lo, hi)`.
    #[inline]
    pub fn uniform_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    /// Uniform `usize` in `0..n` (Lemire's nearly-divisionless rejection method).
    #[inline]
    pub fn gen_range(&mut self, n: usize) -> usize {
        assert!(n > 0, "gen_range called with n == 0");
        let n = n as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            let x = self.next_u64();
            let m = u128::from(x) * u128::from(n);
            let lo = m as u64;
            if lo >= threshold {
                return (m >> 64) as usize;
            }
        }
    }

    /// Fisher-Yates shuffle in place.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }

    /// Sample `k` distinct indices from `0..total` uniformly without
    /// replacement, returned in strictly ascending order.
    pub fn sample_indices(&mut self, total: usize, k: usize) -> Vec<usize> {
        if k >= total {
            return (0..total).collect();
        }
        if k == 0 {
            return Vec::new();
        }
        // Reservoir / Floyd's algorithm for small k, Fisher-Yates prefix otherwise.
        if k.saturating_mul(8) < total {
            let mut chosen = std::collections::HashSet::with_capacity(k);
            for j in (total - k)..total {
                let t = self.gen_range(j + 1);
                if !chosen.insert(t) {
                    chosen.insert(j);
                }
            }
            let mut out: Vec<usize> = chosen.into_iter().collect();
            out.sort_unstable();
            out
        } else {
            let mut pool: Vec<usize> = (0..total).collect();
            for i in 0..k {
                let j = i + self.gen_range(total - i);
                pool.swap(i, j);
            }
            pool.truncate(k);
            pool.sort_unstable();
            pool
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_indices_unique_sorted_in_bounds() {
        let mut rng = Rng::seed_from_u64(42);
        for (total, k) in [(10, 0), (10, 10), (1000, 10), (100, 60)] {
            let idx = rng.sample_indices(total, k);
            assert_eq!(idx.len(), k);
            for w in idx.windows(2) {
                assert!(w[0] < w[1]);
            }
            if let Some(&last) = idx.last() {
                assert!(last < total);
            }
        }
    }

    #[test]
    fn shuffle_preserves_multiset_and_is_deterministic() {
        let mut a: Vec<usize> = (0..100).collect();
        let mut b = a.clone();
        Rng::seed_from_u64(123).shuffle(&mut a);
        Rng::seed_from_u64(123).shuffle(&mut b);
        assert_eq!(a, b);
        assert_ne!(a, (0..100).collect::<Vec<_>>());
        a.sort_unstable();
        assert_eq!(a, (0..100).collect::<Vec<_>>());
    }
}
