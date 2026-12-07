//! A small deterministic pseudo-random generator for position sampling.
//!
//! Data generation picks random legal moves; the sequence must be reproducible
//! from the seed so that a shard can be regenerated exactly. `xorshift64*` is
//! sufficient for that and adds no dependency.

/// `xorshift64*`, seeded per run.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Seeds the generator. Zero is replaced so the sequence cannot collapse to
    /// the fixed point.
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    /// The next value of the sequence.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A value in `0..bound`.
    pub fn below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "cannot sample from an empty range");
        (self.next_u64() % bound as u64) as usize
    }

    /// A value in `[0, 1)` with 53 bits of resolution.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_reproducible() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn unit_stays_inside_the_half_open_interval() {
        let mut rng = Rng::new(11);
        let mut total = 0.0;
        for _ in 0..10_000 {
            let value = rng.unit();
            assert!((0.0..1.0).contains(&value), "{value}");
            total += value;
        }
        let mean = total / 10_000.0;
        assert!((mean - 0.5).abs() < 0.02, "mean {mean}");
    }

    #[test]
    fn stays_inside_the_bound() {
        let mut rng = Rng::new(7);
        let mut counts = [0usize; 5];
        for _ in 0..10_000 {
            let value = rng.below(5);
            counts[value] += 1;
        }
        assert!(counts.iter().all(|c| *c > 1_500), "{counts:?}");
    }
}
