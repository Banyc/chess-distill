//! Scoring a checkpoint on burn's backend.
//!
//! The same shards, the same batcher and the same six numbers as
//! [`crate::train::evaluate`]; only the forward pass runs on the GPU.

use std::path::Path;

use anyhow::{Result, bail};
use burn::tensor::{Device, Tensor, TensorData, activation};

use crate::data::Batcher;
use crate::encode::planes::BOARD_SQUARES;
use crate::train::EvalSummary;
use crate::train::loss::teacher_entropy;

use super::model::Net;

/// Scores `net` on every record under `data_dir`.
pub fn score(net: &Net, data_dir: &Path, batch_size: usize) -> Result<EvalSummary> {
    if batch_size == 0 {
        bail!("batch_size must be positive");
    }
    let device = net.device().clone();
    let mut batcher = Batcher::new(data_dir, net.encoding())?;
    let (mut positions, mut loss, mut entropy, mut overlap, mut top1, mut value) =
        (0usize, 0f64, 0f64, 0f64, 0f64, 0f64);

    while let Some(batch) = batcher.next_batch(batch_size, &candle_core::Device::Cpu)? {
        let count = batch.len();
        let planes = batch.planes.flatten_all()?.to_vec1::<f32>()?;
        let planes = Tensor::<3>::from_data(
            TensorData::new(planes, [count, net.encoding().planes(), BOARD_SQUARES]),
            &device,
        );
        let (logits, values) = net.forward_batch(&planes, &batch.legal, &batch.positions)?;
        let values = values.to_data().try_to_vec::<f32>()?;

        let mut batch_loss = scalar(0.0, &device);
        let mut batch_overlap = scalar(0.0, &device);
        let mut hits = 0.0f32;
        for (position, row) in batch.target.iter().enumerate() {
            let slice = logits.position(position);
            let target = Tensor::<1>::from_data(TensorData::new(row.clone(), [row.len()]), &device);
            batch_loss = batch_loss.add(
                activation::log_softmax(slice.clone(), 0)
                    .mul(target.clone().neg())
                    .sum(),
            );
            batch_overlap = batch_overlap.add(
                activation::softmax(slice.clone(), 0)
                    .mul(target.clone())
                    .sum(),
            );
            let predicted = slice.argmax(0).to_data().try_to_vec::<i32>()?[0] as usize;
            if predicted == argmax(row) {
                hits += 1.0;
            }
        }

        let batch_loss = batch_loss
            .div_scalar(count as f64)
            .to_data()
            .try_to_vec::<f32>()?[0];
        let batch_overlap = batch_overlap
            .div_scalar(count as f64)
            .to_data()
            .try_to_vec::<f32>()?[0];
        let batch_value = values
            .iter()
            .zip(&batch.value)
            .map(|(predicted, target)| (predicted - target) * (predicted - target))
            .sum::<f32>()
            / count as f32;

        let weight = count as f64;
        positions += count;
        loss += f64::from(batch_loss) * weight;
        overlap += f64::from(batch_overlap) * weight;
        entropy += f64::from(teacher_entropy(&batch.target)) * weight;
        top1 += f64::from(hits / count as f32) * weight;
        value += f64::from(batch_value) * weight;
    }

    if positions == 0 {
        bail!("no usable record under `{}`", data_dir.display());
    }
    let mean = |total: f64| (total / positions as f64) as f32;
    let loss = mean(loss);
    let entropy = mean(entropy);
    Ok(EvalSummary {
        positions,
        loss,
        entropy,
        kl: loss - entropy,
        overlap: mean(overlap),
        top1: mean(top1),
        value: mean(value),
    })
}

fn scalar(value: f32, device: &Device) -> Tensor<1> {
    Tensor::from_data(TensorData::new(vec![value], [1]), device)
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| index)
        .unwrap_or(0)
}
