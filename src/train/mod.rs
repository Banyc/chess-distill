//! Training: the loss, the schedule and the loop.

pub mod evaluate;
pub mod loss;
pub mod metrics;
pub mod schedule;

use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{Device, Var};
use candle_nn::optim::{AdamW, Optimizer, ParamsAdamW};
use serde::{Deserialize, Serialize};

use crate::data::{Batch, Batcher};
use crate::model::{ModelConfig, Output, PolicyNet};
use crate::parse_device;

/// One forward for a batch: plain, or one ply of lookahead when the model's
/// shape asks for it.
///
/// The lookahead lives in the model config rather than the train config because
/// it changes the forward pass and therefore belongs to the checkpoint.
pub fn forward(net: &PolicyNet, batch: &Batch) -> Result<Output> {
    match net.config().lookahead {
        Some(candidates) => {
            net.forward_with_lookahead(&batch.planes, &batch.legal, &batch.positions, candidates)
        }
        None => net.forward_all(&batch.planes, &batch.legal),
    }
}

pub use evaluate::{
    Bucket, EvalBuckets, EvalDetail, EvalOptions, EvalSummary, detail, entropy_buckets, evaluate,
};
pub use loss::{distillation_loss, overlap_and_top1, teacher_entropy, value_loss};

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
    /// Train on half of every batch rotated 180° with the colours swapped.
    ///
    /// Chess is symmetric under that transform, so the target distribution maps
    /// onto mirrored move indices and the value changes sign with the side to
    /// move. Absent means off, so an archived run config still loads.
    #[serde(default)]
    pub symmetry: bool,
    /// Candidates to distil the model's own one-ply search from; absent means off.
    ///
    /// The search builds a target for every batch and the plain forward pass is
    /// trained against it, so nothing at inference needs the search.
    #[serde(default)]
    pub distil: Option<usize>,
    /// The backend guard: `train` accepts `cpu`, `cuda` or `metal`, `train-gpu`
    /// accepts `vulkan` and refuses any other value, so a run file cannot name
    /// a device the loop that reads it does not use.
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

/// The weights a run starts from: a fresh initialisation, or a checkpoint's.
///
/// A continuation keeps the weights only — Adam's moments start at zero and the
/// schedule starts at step 1, the same warm-start semantics as
/// `train-gpu --resume`.
fn initial_net(
    model_config: &ModelConfig,
    device: &Device,
    resume: Option<&Path>,
) -> Result<PolicyNet> {
    match resume {
        Some(dir) => PolicyNet::load(dir, device),
        None => PolicyNet::new(model_config.clone(), device),
    }
}

/// Trains a network on the shards in `data_dir`, writing checkpoints to
/// `out_dir`.
///
/// A step consumes one batch; when the shards are exhausted the reader starts
/// over, so `steps` alone decides the run's length. `resume` starts the run
/// from a checkpoint's weights instead of a fresh initialisation.
pub fn train(
    data_dir: &Path,
    model_config: &ModelConfig,
    config: &TrainConfig,
    out_dir: &Path,
    resume: Option<&Path>,
) -> Result<()> {
    if config.batch_size == 0 || config.steps == 0 {
        anyhow::bail!("batch_size and steps must be positive");
    }
    let device = parse_device(&config.device)?;
    let net = initial_net(model_config, &device, resume)?;
    let vars: Vec<Var> = net.named_vars().into_iter().map(|(_, var)| var).collect();
    let mut optimizer = AdamW::new(
        vars,
        ParamsAdamW {
            lr: config.lr,
            weight_decay: config.weight_decay,
            ..ParamsAdamW::default()
        },
    )?;
    let mut batcher = Batcher::new(data_dir, net.encoding())?;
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

        // Half of every batch is rotated and colour-swapped; the other half keeps
        // the orientation the teacher saw, so both are in the step.
        let batch = if config.symmetry {
            batch.mirrored(net.encoding())?
        } else {
            batch
        };

        // Distillation: the search refines the target, and the plain pass learns
        // it, so the search is never needed at inference.
        let batch = match config.distil {
            Some(candidates) => {
                let target =
                    net.searched_target(&batch.planes, &batch.legal, &batch.positions, candidates)?;
                batch.with_target(target)?
            }
            None => batch,
        };

        let output = forward(&net, &batch)?;
        let policy = distillation_loss(&output.policy, &batch.target)?;
        let value = value_loss(&output.value, &batch.value)?;
        let loss_value = policy.to_scalar::<f32>()?;
        let value_value = value.to_scalar::<f32>()?;
        let entropy = teacher_entropy(&batch.target);
        let (overlap, top1) = overlap_and_top1(&output.policy, &batch.target)?;
        metrics.record(metrics::MetricPoint::new(
            step,
            loss_value,
            top1,
            lr,
            entropy,
            overlap,
            value_value,
        ))?;

        // Both heads share the encoder, so the two objectives are one backward
        // pass. The logged `loss` stays the policy cross entropy, the number
        // this project is about; the value is its own column.
        let loss = policy.broadcast_add(&value)?;
        let grads = loss.backward()?;
        optimizer.step(&grads)?;

        if step % config.log_every == 0 || step == 1 {
            eprintln!(
                "step {step}/{} loss {loss_value:.4} kl {:.4} value {value_value:.4} top1 {top1:.3} lr {lr:.2e} skipped {}",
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
    use crate::encode::planes::{BOARD_SQUARES, Encoding};
    use crate::model::ModelVariant;
    use candle_core::{Device, Tensor};

    /// A model this small trains in milliseconds, but it exercises the whole
    /// path: forward over legal moves, softmax, backward, AdamW.
    #[test]
    fn the_value_head_receives_a_gradient() {
        let device = Device::Cpu;
        let net = PolicyNet::new(
            ModelConfig {
                d_model: 16,
                n_layers: 1,
                n_heads: 2,
                d_ff: 32,
                lookahead: None,
                plies: 1,
                variant: ModelVariant::Plain,
                encoding: None,
                planes: None,
            },
            &device,
        )
        .unwrap();
        let planes = Tensor::randn(
            0f32,
            1.0,
            (2, Encoding::Facts.planes(), BOARD_SQUARES),
            &device,
        )
        .unwrap();
        let legal = vec![vec![3u16, 11], vec![5u16, 17]];
        let output = net.forward_all(&planes, &legal).unwrap();
        let loss = value_loss(&output.value, &[0.5, -0.5]).unwrap();
        let grads = loss.backward().unwrap();

        let (name, var) = net
            .named_vars()
            .into_iter()
            .find(|(name, _)| name.starts_with("value."))
            .expect("the model has a value head");
        let gradient = grads
            .get(&var)
            .unwrap_or_else(|| panic!("{name} has no gradient"));
        let magnitude: f32 = gradient
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.abs())
            .sum();
        assert!(magnitude > 0.0, "{name} took no step");
    }

    #[test]
    fn a_resumed_net_starts_from_the_saved_weights() {
        let device = Device::Cpu;
        let model_config = ModelConfig {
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
        let dir =
            std::env::temp_dir().join(format!("chess-distill-cpu-resume-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        let saved = PolicyNet::new(model_config.clone(), &device).unwrap();
        saved.save(&dir).unwrap();

        let planes = Tensor::randn(
            0f32,
            1.0,
            (2, Encoding::Facts.planes(), BOARD_SQUARES),
            &device,
        )
        .unwrap();
        let legal = vec![vec![3u16, 11], vec![5u16, 17]];
        let before = saved
            .forward_legal(&planes, &legal)
            .unwrap()
            .values
            .to_vec1::<f32>()
            .unwrap();

        let resumed = initial_net(&model_config, &device, Some(&dir)).unwrap();
        let after = resumed
            .forward_legal(&planes, &legal)
            .unwrap()
            .values
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(
            before, after,
            "the resumed net does not reproduce its checkpoint"
        );

        assert!(
            initial_net(&model_config, &device, Some(&dir.join("absent"))).is_err(),
            "a missing checkpoint must not fall back to a fresh initialisation"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_few_steps_reduce_the_loss() {
        let device = Device::Cpu;
        let model_config = ModelConfig {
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

        let planes = Tensor::randn(
            0f32,
            1.0,
            (2, Encoding::Facts.planes(), BOARD_SQUARES),
            &device,
        )
        .unwrap();
        let legal = vec![vec![3u16, 11], vec![5u16, 17]];
        let target = vec![vec![1.0f32, 0.0], vec![0.0, 1.0]];

        let mut first = f32::NAN;
        let mut last = f32::NAN;
        for step in 0..12 {
            let logits = net.forward_legal(&planes, &legal).unwrap();
            let loss = distillation_loss(&logits, &target).unwrap();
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
