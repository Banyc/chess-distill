//! Scoring a checkpoint on a directory of shards.
//!
//! This is the training loop's metrics without the step: the same batcher, the
//! same heads, the same loss functions, aggregated over the whole directory. It
//! exists so a run can be judged on positions it never trained on, which the
//! per-step columns cannot do.

use std::path::Path;

use anyhow::{Result, bail};
use candle_core::Device;

use crate::data::Batcher;
use crate::model::PolicyNet;
use crate::parse_device;

use super::loss::{distillation_loss, overlap_and_top1, teacher_entropy, value_loss};

/// Per-position means over a shard directory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalSummary {
    /// Positions scored.
    pub positions: usize,
    /// Policy cross entropy against the teacher.
    pub loss: f32,
    /// Teacher entropy `H(p)`, the floor of `loss`.
    pub entropy: f32,
    /// `loss - entropy`: the KL divergence the run still has to close.
    pub kl: f32,
    /// `sum_c p_c q_c`, the two distributions' collision probability.
    pub overlap: f32,
    /// Share of positions whose best legal move is the teacher's.
    pub top1: f32,
    /// Mean squared error of the value head.
    pub value: f32,
}

impl EvalSummary {
    /// One line, so a run's evaluation can be diffed as a file.
    pub fn line(&self) -> String {
        format!(
            "positions {} loss {:.4} entropy {:.4} kl {:.4} overlap {:.4} top1 {:.4} value {:.4}",
            self.positions, self.loss, self.entropy, self.kl, self.overlap, self.top1, self.value
        )
    }
}

/// Scores `checkpoint` on every record under `data_dir`.
///
/// The batch means are weighted by batch length, so a short final batch does
/// not get a full batch's weight.
pub fn evaluate(
    data_dir: &Path,
    checkpoint: &Path,
    batch_size: usize,
    device_name: &str,
) -> Result<EvalSummary> {
    if batch_size == 0 {
        bail!("batch_size must be positive");
    }
    let device = parse_device(device_name)?;
    let net = PolicyNet::load(checkpoint, &device)?;
    score(&net, &device, data_dir, batch_size)
}

/// Scores an already loaded network, which is what the tests use.
pub fn score(
    net: &PolicyNet,
    device: &Device,
    data_dir: &Path,
    batch_size: usize,
) -> Result<EvalSummary> {
    let mut batcher = Batcher::new(data_dir)?;
    let mut positions = 0usize;
    let (mut loss, mut entropy, mut overlap, mut top1, mut value) = (0f64, 0f64, 0f64, 0f64, 0f64);

    while let Some(batch) = batcher.next_batch(batch_size, device)? {
        let output = net.forward_all(&batch.planes, &batch.legal)?;
        let batch_loss = distillation_loss(&output.policy, &batch.target)?;
        let batch_value = value_loss(&output.value, &batch.value)?;
        let batch_entropy = teacher_entropy(&batch.target);
        let (batch_overlap, batch_top1) = overlap_and_top1(&output.policy, &batch.target)?;

        let count = batch.len() as f64;
        positions += batch.len();
        loss += f64::from(batch_loss.to_scalar::<f32>()?) * count;
        value += f64::from(batch_value.to_scalar::<f32>()?) * count;
        entropy += f64::from(batch_entropy) * count;
        overlap += f64::from(batch_overlap) * count;
        top1 += f64::from(batch_top1) * count;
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use candle_core::Device;

    use super::*;
    use crate::board::mv::legal_table;
    use crate::board::position::from_fen;
    use crate::data::shard::{ShardHeader, ShardRecord, ShardWriter};
    use crate::model::ModelConfig;
    use crate::teacher::{Score, TeacherParams};

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("chess-distill-eval-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Three positions with three scored moves each, and a checkpoint.
    fn fixture(name: &str) -> (PathBuf, PathBuf) {
        let dir = temp_dir(name);
        let data = dir.join("data");
        std::fs::create_dir_all(&data).unwrap();
        let mut writer = ShardWriter::create(
            &data.join("shard-0000.cdst"),
            ShardHeader::from(TeacherParams::default()),
        )
        .unwrap();
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/P7/8/8/8/8/8/K6k w - - 0 1",
        ] {
            let position = from_fen(fen).unwrap();
            let table = legal_table(&position);
            let moves = vec![
                (table[0].0, Score::Cp(30)),
                (table[1].0, Score::Cp(10)),
                (table[2].0, Score::Cp(-40)),
            ];
            writer
                .push(&ShardRecord {
                    fen: fen.to_string(),
                    moves,
                })
                .unwrap();
        }
        writer.finish().unwrap();

        let checkpoint = dir.join("ckpt");
        let net = PolicyNet::new(
            ModelConfig {
                d_model: 16,
                n_layers: 1,
                n_heads: 2,
                d_ff: 32,
            },
            &Device::Cpu,
        )
        .unwrap();
        net.save(&checkpoint).unwrap();
        (data, checkpoint)
    }

    #[test]
    fn evaluate_reports_the_training_loop_metrics() {
        let (data, checkpoint) = fixture("report");
        let summary = evaluate(&data, &checkpoint, 2, "cpu").unwrap();
        assert_eq!(summary.positions, 3);
        assert!((summary.kl - (summary.loss - summary.entropy)).abs() < 1e-6);

        // The same numbers, aggregated by hand with the training loop's own
        // functions and weighted by batch length.
        let device = Device::Cpu;
        let net = PolicyNet::load(&checkpoint, &device).unwrap();
        let mut batcher = Batcher::new(&data).unwrap();
        let (mut loss, mut entropy, mut overlap, mut top1, mut value) =
            (0f64, 0f64, 0f64, 0f64, 0f64);
        let mut positions = 0usize;
        while let Some(batch) = batcher.next_batch(2, &device).unwrap() {
            let output = net.forward_all(&batch.planes, &batch.legal).unwrap();
            let count = batch.len() as f64;
            positions += batch.len();
            let batch_loss = distillation_loss(&output.policy, &batch.target).unwrap();
            let batch_value = value_loss(&output.value, &batch.value).unwrap();
            let (batch_overlap, batch_top1) =
                overlap_and_top1(&output.policy, &batch.target).unwrap();
            loss += f64::from(batch_loss.to_scalar::<f32>().unwrap()) * count;
            value += f64::from(batch_value.to_scalar::<f32>().unwrap()) * count;
            entropy += f64::from(teacher_entropy(&batch.target)) * count;
            overlap += f64::from(batch_overlap) * count;
            top1 += f64::from(batch_top1) * count;
        }
        let mean = |total: f64| (total / positions as f64) as f32;
        assert_eq!(positions, summary.positions);
        for (reported, expected) in [
            (summary.loss, mean(loss)),
            (summary.entropy, mean(entropy)),
            (summary.overlap, mean(overlap)),
            (summary.top1, mean(top1)),
            (summary.value, mean(value)),
        ] {
            assert!(
                (reported - expected).abs() < 1e-6,
                "{reported} vs {expected}"
            );
        }
    }

    #[test]
    fn the_batch_size_does_not_change_the_means() {
        let (data, checkpoint) = fixture("batch");
        let whole = evaluate(&data, &checkpoint, 8, "cpu").unwrap();
        let singles = evaluate(&data, &checkpoint, 1, "cpu").unwrap();
        let ragged = evaluate(&data, &checkpoint, 2, "cpu").unwrap();
        for other in [singles, ragged] {
            assert_eq!(other.positions, whole.positions);
            assert!((other.loss - whole.loss).abs() < 1e-5);
            assert!((other.entropy - whole.entropy).abs() < 1e-5);
            assert!((other.overlap - whole.overlap).abs() < 1e-5);
            assert!((other.top1 - whole.top1).abs() < 1e-5);
            assert!((other.value - whole.value).abs() < 1e-5);
        }
    }
}
