//! Training: the loss, the schedule and the loop.

pub mod loss;
pub mod metrics;
pub mod schedule;

use std::path::Path;

use anyhow::{Context, Result};
use candle_core::Var;
use candle_nn::optim::{AdamW, Optimizer, ParamsAdamW};
use serde::{Deserialize, Serialize};

use crate::data::Batcher;
use crate::model::{ModelConfig, PolicyNet};
use crate::parse_device;

pub use loss::{distillation_loss, overlap, teacher_entropy, top1_agreement};

/// Everything a run needs besides the model shape and the data.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainConfig {
    /// Samples per step.
    pub batch_size: usize,
    /// Total optimizer steps.
    pub steps: usize,
    /// Peak learning rate.
    pub lr: f64,
    /// Steps of linear warm-up before the peak.
    pub warmup_steps: usize,
    /// AdamW decoupled weight decay.
    pub weight_decay: f64,
    /// Steps between loss logs.
    pub log_every: usize,
    /// Steps between checkpoints.
    pub save_every: usize,
    /// `cpu`, `cuda` or `metal`.
    pub device: String,
}

impl TrainConfig {
    /// Reads a TOML file.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading train config `{}`", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing train config `{}`", path.display()))
    }
}

/// Trains a fresh network on the shards in `data_dir`, writing checkpoints to
/// `out_dir`.
///
/// A step consumes one batch; when the shards are exhausted the reader starts
/// over, so `steps` alone decides the run's length.
pub fn train(
    data_dir: &Path,
    model_config: &ModelConfig,
    config: &TrainConfig,
    out_dir: &Path,
) -> Result<()> {
    if config.batch_size == 0 || config.steps == 0 {
        anyhow::bail!("batch_size and steps must be positive");
    }
    let device = parse_device(&config.device)?;
    let net = PolicyNet::new(model_config.clone(), &device)?;
    let vars: Vec<Var> = net.named_vars().into_iter().map(|(_, var)| var).collect();
    let mut optimizer = AdamW::new(
        vars,
        ParamsAdamW {
            lr: config.lr,
            weight_decay: config.weight_decay,
            ..ParamsAdamW::default()
        },
    )?;
    let mut batcher = Batcher::new(data_dir)?;
    let mut metrics = metrics::MetricsWriter::create(out_dir)?;
    eprintln!("writing {}", metrics.path().display());

    for step in 1..=config.steps {
        let batch = match batcher.next_batch(config.batch_size, &device)? {
            Some(batch) => batch,
            None => {
                batcher.rewind();
                batcher
                    .next_batch(config.batch_size, &device)?
                    .context("no usable training data: every shard record was skipped")?
            }
        };

        let lr = schedule::learning_rate(config, step);
        optimizer.set_learning_rate(lr);

        let logits = net.forward(&batch.planes)?;
        let loss = distillation_loss(&logits, &batch.mask, &batch.target)?;
        let loss_value = loss.to_scalar::<f32>()?;
        let top1 = top1_agreement(&logits, &batch.mask, &batch.target)?;
        let entropy = teacher_entropy(&batch.target)?;
        let overlap = overlap(&logits, &batch.mask, &batch.target)?;
        metrics.record(metrics::MetricPoint::new(
            step, loss_value, top1, lr, entropy, overlap,
        ))?;
        let grads = loss.backward()?;
        optimizer.step(&grads)?;

        if step % config.log_every == 0 || step == 1 {
            eprintln!(
                "step {step}/{} loss {loss_value:.4} kl {:.4} top1 {top1:.3} lr {lr:.2e} skipped {}",
                config.steps,
                loss_value - entropy,
                batcher.skipped()
            );
        }
        if step % config.save_every == 0 {
            let dir = out_dir.join(format!("step-{step:07}"));
            net.save(&dir)?;
            eprintln!("saved {}", dir.display());
        }
    }

    net.save(&out_dir.join("final"))?;
    eprintln!("saved {}", out_dir.join("final").display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::POLICY_SIZE;
    use crate::encode::planes::{BOARD_SQUARES, NUM_PLANES};
    use candle_core::{DType, Device, Tensor};

    /// A model this small trains in milliseconds, but it exercises the whole
    /// path: forward, masked log-softmax, backward, AdamW.
    #[test]
    fn a_few_steps_reduce_the_loss() {
        let device = Device::Cpu;
        let model_config = ModelConfig {
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            d_ff: 32,
        };
        let net = PolicyNet::new(model_config, &device).unwrap();
        let vars: Vec<Var> = net.named_vars().into_iter().map(|(_, var)| var).collect();
        let mut optimizer = AdamW::new(
            vars,
            ParamsAdamW {
                lr: 0.05,
                ..ParamsAdamW::default()
            },
        )
        .unwrap();

        let planes = Tensor::randn(0f32, 1.0, (2, NUM_PLANES, BOARD_SQUARES), &device).unwrap();
        let mask = Tensor::ones((2, POLICY_SIZE), DType::F32, &device).unwrap();
        let mut target = vec![0f32; 2 * POLICY_SIZE];
        target[3] = 1.0;
        target[POLICY_SIZE + 11] = 1.0;
        let target = Tensor::from_vec(target, (2, POLICY_SIZE), &device).unwrap();

        let mut first = f32::NAN;
        let mut last = f32::NAN;
        for step in 0..12 {
            let logits = net.forward(&planes).unwrap();
            let loss = distillation_loss(&logits, &mask, &target).unwrap();
            let value = loss.to_scalar::<f32>().unwrap();
            if step == 0 {
                first = value;
            }
            last = value;
            optimizer.backward_step(&loss).unwrap();
        }
        assert!(last < first, "loss went from {first} to {last}");
    }
}
