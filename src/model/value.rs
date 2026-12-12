//! One number per position: the value the side to move expects.

use anyhow::Result;
use candle_core::{Device, Tensor, Var};

use super::config::ModelConfig;
use super::dense::Dense;

/// Pools the 64 square tokens by their mean and reads one bounded number.
///
/// The mean is an average over the board, so every square contributes equally
/// regardless of the piece standing on it; the encoder has already moved the
/// board's content into the tokens. `tanh` keeps the output in `[-1, 1]`, the
/// range the target lives in, so a wrong sign costs the same everywhere instead
/// of a large error dominating the batch.
#[derive(Debug)]
pub struct ValueHead {
    output: Dense,
}

impl ValueHead {
    /// Creates the `d_model -> 1` readout.
    pub fn new(config: &ModelConfig, device: &Device) -> Result<Self> {
        Ok(Self {
            output: Dense::new(config.d_model, 1, device)?,
        })
    }

    /// Maps `[batch, 64, d_model]` to `[batch]`.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let pooled = xs.mean(1)?;
        Ok(self.output.forward(&pooled)?.squeeze(1)?.tanh()?)
    }

    /// Appends the readout's parameters.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.output.named_vars(prefix, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelVariant;

    #[test]
    fn the_value_head_emits_one_bounded_number_per_position() {
        let device = Device::Cpu;
        let config = ModelConfig {
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            d_ff: 32,
            lookahead: None,
            plies: 1,
            variant: ModelVariant::Plain,
            encoding: None,
            planes: None,
        };
        let head = ValueHead::new(&config, &device).unwrap();
        let xs = Tensor::randn(0f32, 1.0, (3, 64, config.d_model), &device).unwrap();
        let values = head.forward(&xs).unwrap();
        assert_eq!(values.dims(), &[3]);
        let values = values.to_vec1::<f32>().unwrap();
        assert!(values.iter().all(|value| (-1.0..=1.0).contains(value)));
    }
}
