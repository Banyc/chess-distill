//! Scoring a checkpoint on a directory of shards.
//!
//! This is the training loop's metrics without the step: the same batcher, the
//! same heads, the same loss functions, aggregated over the whole directory. It
//! exists so a run can be judged on positions it never trained on, which the
//! per-step columns cannot do.

use std::path::Path;

use anyhow::{Result, bail};
use candle_core::Device;
use candle_nn::ops::{log_softmax, softmax};

use crate::data::Batcher;
use crate::model::PolicyNet;
use crate::parse_device;

use super::loss::{distillation_loss, overlap_and_top1, target_row, teacher_entropy, value_loss};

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

/// Per-position decomposition of the `overlap` column.
///
/// `overlap` is `sum p q`, the collision probability of the student's
/// distribution `p` and the teacher's `q`. It moves when either distribution
/// moves, so a run that wins on KL can still lose on it. These six means say
/// which of the two moved: `student_entropy` is `H(p)`, `p_max` and `q_max` are
/// the two peaks, `q_square_sum` is the overlap a student identical to the
/// teacher would reach, and the last two split the overlap by whether the
/// student's best move is the teacher's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalDetail {
    /// Mean `H(p)` of the student over its legal moves.
    pub student_entropy: f32,
    /// Mean largest student probability.
    pub p_max: f32,
    /// Mean largest teacher probability.
    pub q_max: f32,
    /// Mean `sum q^2`: the overlap a perfect student would reach.
    pub q_square_sum: f32,
    /// Mean `sum p q` over the positions whose argmax is the teacher's.
    pub overlap_agreed: f32,
    /// Mean `sum p q` over the positions whose argmax is not the teacher's.
    pub overlap_disagreed: f32,
}

impl EvalDetail {
    /// One line, so a detail reading can be diffed as a file.
    pub fn line(&self) -> String {
        format!(
            "student_entropy {:.4} p_max {:.4} q_max {:.4} q_square_sum {:.4} overlap_agreed {:.4} overlap_disagreed {:.4}",
            self.student_entropy,
            self.p_max,
            self.q_max,
            self.q_square_sum,
            self.overlap_agreed,
            self.overlap_disagreed
        )
    }
}

/// Reads the `overlap` column apart on the same data `evaluate` scores.
///
/// The means are per position, so they compare with `EvalSummary`'s columns
/// directly; the split means are weighted by the positions that fall on each
/// side, so `top1 * overlap_agreed + (1 - top1) * overlap_disagreed` is the
/// overlap `evaluate` reports.
pub fn detail(
    data_dir: &Path,
    checkpoint: &Path,
    batch_size: usize,
    device_name: &str,
) -> Result<EvalDetail> {
    if batch_size == 0 {
        bail!("batch_size must be positive");
    }
    let device = parse_device(device_name)?;
    let net = PolicyNet::load(checkpoint, &device)?;
    let mut batcher = Batcher::new(data_dir, net.encoding())?;
    let (mut student_entropy, mut p_max, mut q_max, mut q_square_sum) = (0f64, 0f64, 0f64, 0f64);
    let (mut agreed, mut agreed_count, mut disagreed, mut disagreed_count) =
        (0f64, 0usize, 0f64, 0usize);
    let mut positions = 0usize;

    while let Some(batch) = batcher.next_batch(batch_size, &device)? {
        let output = super::forward(&net, &batch)?;
        for (index, row) in batch.target.iter().enumerate() {
            let slice = output.policy.position(index)?;
            let target = target_row(&slice, row)?;
            let probabilities = softmax(&slice, 0)?;
            let log_probabilities = log_softmax(&slice, 0)?;
            let entropy = probabilities
                .broadcast_mul(&log_probabilities)?
                .sum_all()?
                .neg()?
                .to_scalar::<f32>()?;
            let p_best = probabilities.max(0)?.to_scalar::<f32>()?;
            let overlap = probabilities
                .broadcast_mul(&target)?
                .sum_all()?
                .to_scalar::<f32>()?;

            let teacher = target.to_vec1::<f32>()?;
            let q_best = teacher.iter().fold(0f32, |best, q| best.max(*q));
            let q_sq: f32 = teacher.iter().map(|q| q * q).sum();
            let student_move = slice.argmax(0)?.to_scalar::<u32>()? as usize;
            let teacher_move = teacher
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(index, _)| index)
                .unwrap_or(0);

            student_entropy += f64::from(entropy);
            p_max += f64::from(p_best);
            q_max += f64::from(q_best);
            q_square_sum += f64::from(q_sq);
            if student_move == teacher_move {
                agreed += f64::from(overlap);
                agreed_count += 1;
            } else {
                disagreed += f64::from(overlap);
                disagreed_count += 1;
            }
        }
        positions += batch.len();
    }

    if positions == 0 {
        bail!("no usable record under `{}`", data_dir.display());
    }
    let mean = |total: f64| (total / positions as f64) as f32;
    let split = |total: f64, count: usize| {
        if count == 0 {
            f32::NAN
        } else {
            (total / count as f64) as f32
        }
    };
    Ok(EvalDetail {
        student_entropy: mean(student_entropy),
        p_max: mean(p_max),
        q_max: mean(q_max),
        q_square_sum: mean(q_square_sum),
        overlap_agreed: split(agreed, agreed_count),
        overlap_disagreed: split(disagreed, disagreed_count),
    })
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
    let mut batcher = Batcher::new(data_dir, net.encoding())?;
    let mut positions = 0usize;
    let (mut loss, mut entropy, mut overlap, mut top1, mut value) = (0f64, 0f64, 0f64, 0f64, 0f64);

    while let Some(batch) = batcher.next_batch(batch_size, device)? {
        let output = super::forward(net, &batch)?;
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
    use crate::encode::planes::Encoding;
    use crate::model::{ModelConfig, ModelVariant};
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
                lookahead: None,
                plies: 1,
                variant: ModelVariant::Plain,
                encoding: None,
                planes: None,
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
        let mut batcher = Batcher::new(&data, Encoding::Facts).unwrap();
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
    fn the_detail_split_reproduces_the_overlap() {
        let (data, checkpoint) = fixture("detail");
        let summary = evaluate(&data, &checkpoint, 2, "cpu").unwrap();
        let detail = detail(&data, &checkpoint, 2, "cpu").unwrap();

        assert!(detail.student_entropy >= 0.0);
        for probability in [detail.p_max, detail.q_max, detail.q_square_sum] {
            assert!(
                (0.0..=1.0).contains(&probability),
                "not a probability: {probability}"
            );
        }
        for split in [detail.overlap_agreed, detail.overlap_disagreed] {
            if split.is_nan() {
                continue;
            }
            assert!((0.0..=1.0).contains(&split), "not an overlap: {split}");
        }
        if !detail.overlap_disagreed.is_nan() && !detail.overlap_agreed.is_nan() {
            let rebuilt = summary.top1 * detail.overlap_agreed
                + (1.0 - summary.top1) * detail.overlap_disagreed;
            assert!(
                (summary.overlap - rebuilt).abs() < 1e-5,
                "{} vs {}",
                summary.overlap,
                rebuilt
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
