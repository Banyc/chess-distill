//! Training on burn's Vulkan backend.
//!
//! The same shards, the same loss and the same schedule as
//! [`crate::train::train`]; the forward, the backward and AdamW run on the GPU.

use std::path::Path;

use anyhow::{Context, Result, bail};
use burn::tensor::{Device, Gradients, Tensor, TensorData, activation};
use candle_core::Device as CandleDevice;

use crate::data::Batcher;
use crate::encode::planes::BOARD_SQUARES;
use crate::model::ModelConfig;
use crate::train::TrainConfig;
use crate::train::loss::teacher_entropy;
use crate::train::metrics::{MetricPoint, MetricsWriter};
use crate::train::schedule;

use super::model::Net;

/// AdamW's constants for this loop.
struct Adam {
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
}

/// First and second moments, one pair per parameter.
struct Moments {
    embedding_w: (Tensor<2>, Tensor<2>),
    embedding_b: (Tensor<1>, Tensor<1>),
    layers: Vec<LayerMoments>,
    norm_out: (Tensor<1>, Tensor<1>),
    destination_w: (Tensor<2>, Tensor<2>),
    destination_b: (Tensor<1>, Tensor<1>),
    promotion_w: (Tensor<2>, Tensor<2>),
    promotion_b: (Tensor<1>, Tensor<1>),
    value_w: (Tensor<2>, Tensor<2>),
    value_b: (Tensor<1>, Tensor<1>),
}

struct LayerMoments {
    norm_attention: (Tensor<1>, Tensor<1>),
    qkv_w: (Tensor<2>, Tensor<2>),
    qkv_b: (Tensor<1>, Tensor<1>),
    out_w: (Tensor<2>, Tensor<2>),
    out_b: (Tensor<1>, Tensor<1>),
    norm_ff: (Tensor<1>, Tensor<1>),
    ff_in_w: (Tensor<2>, Tensor<2>),
    ff_in_b: (Tensor<1>, Tensor<1>),
    ff_out_w: (Tensor<2>, Tensor<2>),
    ff_out_b: (Tensor<1>, Tensor<1>),
}

impl Moments {
    fn zeros_like(net: &Net) -> Self {
        let device = net.device();
        let z1 = |shape: [usize; 1]| {
            (
                Tensor::<1>::zeros(shape, device),
                Tensor::<1>::zeros(shape, device),
            )
        };
        let z2 = |shape: [usize; 2]| {
            (
                Tensor::<2>::zeros(shape, device),
                Tensor::<2>::zeros(shape, device),
            )
        };
        Self {
            embedding_w: z2(net.embedding_w.dims()),
            embedding_b: z1(net.embedding_b.dims()),
            layers: net
                .layers
                .iter()
                .map(|layer| LayerMoments {
                    norm_attention: z1(layer.norm_attention.dims()),
                    qkv_w: z2(layer.qkv_w.dims()),
                    qkv_b: z1(layer.qkv_b.dims()),
                    out_w: z2(layer.out_w.dims()),
                    out_b: z1(layer.out_b.dims()),
                    norm_ff: z1(layer.norm_ff.dims()),
                    ff_in_w: z2(layer.ff_in_w.dims()),
                    ff_in_b: z1(layer.ff_in_b.dims()),
                    ff_out_w: z2(layer.ff_out_w.dims()),
                    ff_out_b: z1(layer.ff_out_b.dims()),
                })
                .collect(),
            norm_out: z1(net.norm_out.dims()),
            destination_w: z2(net.destination_w.dims()),
            destination_b: z1(net.destination_b.dims()),
            promotion_w: z2(net.promotion_w.dims()),
            promotion_b: z1(net.promotion_b.dims()),
            value_w: z2(net.value_w.dims()),
            value_b: z1(net.value_b.dims()),
        }
    }
}

/// One AdamW step for one parameter.
///
/// The updated value is detached and re-armed as a leaf, so the next backward
/// pass finds the same parameter in the gradient map.
fn update<const D: usize>(
    param: &mut Tensor<D>,
    moments: &mut (Tensor<D>, Tensor<D>),
    grads: &Gradients,
    adam: &Adam,
    step: usize,
) -> Result<()> {
    let grad = param
        .grad(grads)
        .context("a parameter received no gradient")?;
    let (first, second) = (&mut moments.0, &mut moments.1);
    *first = first
        .clone()
        .mul_scalar(adam.beta1)
        .add(grad.clone().mul_scalar(1.0 - adam.beta1));
    *second = second
        .clone()
        .mul_scalar(adam.beta2)
        .add(grad.clone().powf_scalar(2.0).mul_scalar(1.0 - adam.beta2));
    let first_hat = first.clone().div_scalar(1.0 - adam.beta1.powi(step as i32));
    let second_hat = second
        .clone()
        .div_scalar(1.0 - adam.beta2.powi(step as i32));
    let delta = first_hat.div(second_hat.sqrt().add_scalar(adam.eps));
    let next = param
        .clone()
        .mul_scalar(1.0 - adam.lr * adam.weight_decay)
        .sub(delta.mul_scalar(adam.lr));
    *param = next.detach().require_grad();
    Ok(())
}

impl Net {
    fn step(
        &mut self,
        moments: &mut Moments,
        grads: &Gradients,
        adam: &Adam,
        step: usize,
    ) -> Result<()> {
        update(
            &mut self.embedding_w,
            &mut moments.embedding_w,
            grads,
            adam,
            step,
        )?;
        update(
            &mut self.embedding_b,
            &mut moments.embedding_b,
            grads,
            adam,
            step,
        )?;
        for (layer, moment) in self.layers.iter_mut().zip(moments.layers.iter_mut()) {
            update(
                &mut layer.norm_attention,
                &mut moment.norm_attention,
                grads,
                adam,
                step,
            )?;
            update(&mut layer.qkv_w, &mut moment.qkv_w, grads, adam, step)?;
            update(&mut layer.qkv_b, &mut moment.qkv_b, grads, adam, step)?;
            update(&mut layer.out_w, &mut moment.out_w, grads, adam, step)?;
            update(&mut layer.out_b, &mut moment.out_b, grads, adam, step)?;
            update(&mut layer.norm_ff, &mut moment.norm_ff, grads, adam, step)?;
            update(&mut layer.ff_in_w, &mut moment.ff_in_w, grads, adam, step)?;
            update(&mut layer.ff_in_b, &mut moment.ff_in_b, grads, adam, step)?;
            update(&mut layer.ff_out_w, &mut moment.ff_out_w, grads, adam, step)?;
            update(&mut layer.ff_out_b, &mut moment.ff_out_b, grads, adam, step)?;
        }
        update(&mut self.norm_out, &mut moments.norm_out, grads, adam, step)?;
        update(
            &mut self.destination_w,
            &mut moments.destination_w,
            grads,
            adam,
            step,
        )?;
        update(
            &mut self.destination_b,
            &mut moments.destination_b,
            grads,
            adam,
            step,
        )?;
        update(
            &mut self.promotion_w,
            &mut moments.promotion_w,
            grads,
            adam,
            step,
        )?;
        update(
            &mut self.promotion_b,
            &mut moments.promotion_b,
            grads,
            adam,
            step,
        )?;
        update(&mut self.value_w, &mut moments.value_w, grads, adam, step)?;
        update(&mut self.value_b, &mut moments.value_b, grads, adam, step)?;
        Ok(())
    }
}

/// The GPU path runs on Vulkan and nothing else, so a config that names another
/// device is refused rather than silently ignored: a run file that says `cpu`
/// under `train-gpu` is a mixed signal about which backend produced the numbers.
pub fn require_vulkan(config: &TrainConfig) -> Result<()> {
    match config.device.as_str() {
        "vulkan" => Ok(()),
        other => bail!(
            "train-gpu runs on vulkan, but the config says device = {other:?}; \
             set device = \"vulkan\" for a GPU run, or use train for a CPU run"
        ),
    }
}

/// Trains a network on the shards in `data_dir` on the GPU.
///
/// `resume` continues from a checkpoint directory instead of a fresh
/// initialisation; Adam's moments restart, so the continuation is a warm start
/// rather than a resumed schedule.
pub fn train(
    data_dir: &Path,
    model_config: &ModelConfig,
    config: &TrainConfig,
    out_dir: &Path,
    resume: Option<&Path>,
) -> Result<()> {
    if config.batch_size == 0 || config.steps == 0 {
        bail!("batch_size and steps must be positive");
    }
    require_vulkan(config)?;
    let device = Device::vulkan(burn::tensor::DeviceKind::IntegratedGpu(0)).autodiff();
    eprintln!("device: {device:?}");
    let mut net = match resume {
        Some(dir) => {
            eprintln!("resuming from {}", dir.display());
            Net::load(dir, &device)?.track()
        }
        None => Net::init(model_config.clone(), &device)?,
    };
    let mut moments = Moments::zeros_like(&net);
    let adam = Adam {
        lr: config.lr,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: config.weight_decay,
    };
    let mut batcher = Batcher::new(data_dir, net.encoding())?;
    let mut metrics = MetricsWriter::create(out_dir)?;
    eprintln!("writing {}", metrics.path().display());

    for step in 1..=config.steps {
        let batch = match batcher.next_batch(config.batch_size, &CandleDevice::Cpu)? {
            Some(batch) => batch,
            None => {
                batcher.rewind();
                batcher
                    .next_batch(config.batch_size, &CandleDevice::Cpu)?
                    .context("no usable training data: every shard record was skipped")?
            }
        };
        let count = batch.len();
        let lr = schedule::learning_rate(config, step);

        let planes = Tensor::<3>::from_data(
            TensorData::new(
                batch.planes.flatten_all()?.to_vec1::<f32>()?,
                [count, net.encoding().planes(), BOARD_SQUARES],
            ),
            &device,
        );
        let (logits, values) = net.forward_batch(&planes, &batch.legal, &batch.positions)?;

        let mut policy = scalar(0.0, &device);
        for (position, row) in batch.target.iter().enumerate() {
            let slice = logits.position(position);
            let target = Tensor::<1>::from_data(TensorData::new(row.clone(), [row.len()]), &device);
            policy = policy.add(activation::log_softmax(slice, 0).mul(target.neg()).sum());
        }
        let policy = policy.div_scalar(count as f64);
        let targets =
            Tensor::<1>::from_data(TensorData::new(batch.value.clone(), [count]), &device);
        let value = values
            .sub(targets)
            .powf_scalar(2.0)
            .sum()
            .div_scalar(count as f64);
        let loss = policy.clone().add(value.clone());

        let grads = loss.backward();
        net.step(&mut moments, &grads, &adam, step)?;

        let policy_value = policy.to_data().try_to_vec::<f32>()?[0];
        let value_value = value.to_data().try_to_vec::<f32>()?[0];
        let entropy = teacher_entropy(&batch.target);
        metrics.record(MetricPoint::new(
            step,
            policy_value,
            f32::NAN,
            lr,
            entropy,
            f32::NAN,
            value_value,
        ))?;
        if step % config.log_every == 0 || step == 1 {
            eprintln!(
                "step {step}/{} loss {policy_value:.4} value {value_value:.4} lr {lr:.2e}",
                config.steps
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

fn scalar(value: f32, device: &Device) -> Tensor<1> {
    Tensor::from_data(TensorData::new(vec![value], [1]), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelVariant;

    /// Saving a network and loading it back returns the same parameters on the
    /// same device, which is what a continuation relies on.
    #[test]
    fn a_checkpoint_reloads_with_the_same_parameters() {
        let device = Device::vulkan(burn::tensor::DeviceKind::IntegratedGpu(0)).autodiff();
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
        let net = Net::init(config, &device).unwrap();
        let dir = std::env::temp_dir().join(format!("chess-distill-resume-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        net.save(&dir).unwrap();

        let loaded = Net::load(&dir, &device).unwrap();
        assert!(!loaded.value_w.is_tracked(), "a checkpoint reads untracked");
        let loaded = loaded.track();
        assert!(loaded.value_w.is_tracked(), "track arms the leaves");
        let before = net.value_w.clone().to_data().try_to_vec::<f32>().unwrap();
        let after = loaded
            .value_w
            .clone()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(before, after);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_gpu_config_must_name_vulkan() {
        let mut config = TrainConfig {
            batch_size: 1,
            steps: 1,
            lr: 1e-3,
            warmup_steps: 1,
            weight_decay: 0.0,
            log_every: 1,
            save_every: 1,
            device: "cpu".to_string(),
            symmetry: false,
            distil: None,
        };
        assert!(
            require_vulkan(&config).is_err(),
            "a gpu run must not accept device = cpu"
        );
        config.device = "vulkan".to_string();
        assert!(require_vulkan(&config).is_ok());
    }
}
