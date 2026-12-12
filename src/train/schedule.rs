//! Learning-rate schedule: linear warm-up, then cosine decay to a tenth of the
//! peak.

use super::TrainConfig;

/// The rate used at `step`, counting from 1.
///
/// Warm-up protects the first steps from a large ratio between the randomly
/// initialised logits and the teacher target; the cosine tail lets the run
/// settle instead of oscillating around the minimum.
pub fn learning_rate(config: &TrainConfig, step: usize) -> f64 {
    let warmup = config.warmup_steps.max(1);
    if step <= warmup {
        return config.lr * step as f64 / warmup as f64;
    }
    let decay_steps = config.steps.saturating_sub(warmup).max(1);
    let progress = ((step - warmup) as f64 / decay_steps as f64).min(1.0);
    let floor = 0.1;
    config.lr * (floor + (1.0 - floor) * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(steps: usize, warmup_steps: usize) -> TrainConfig {
        TrainConfig {
            batch_size: 1,
            steps,
            lr: 1e-3,
            warmup_steps,
            weight_decay: 0.0,
            log_every: 1,
            save_every: 1,
            device: "cpu".to_string(),
            symmetry: false,
            distil: None,
        }
    }

    #[test]
    fn warmup_ends_at_the_peak() {
        let config = config(1000, 100);
        assert!((learning_rate(&config, 1) - 1e-5).abs() < 1e-12);
        assert!((learning_rate(&config, 100) - 1e-3).abs() < 1e-12);
    }

    #[test]
    fn the_tail_never_drops_below_a_tenth() {
        let config = config(1000, 100);
        for step in [101, 500, 999, 1000, 2000] {
            let lr = learning_rate(&config, step);
            assert!((1e-4..=1e-3).contains(&lr), "step {step}: {lr}");
        }
        assert!((learning_rate(&config, 1000) - 1e-4).abs() < 1e-12);
    }
}
