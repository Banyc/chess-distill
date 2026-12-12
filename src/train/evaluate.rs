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
use crate::model::{LegalLogits, PolicyNet};
use crate::parse_device;

use super::loss::{
    distillation_loss, overlap_and_top1, per_position_overlap_top1, position_losses, row_entropy,
    target_row, teacher_entropy, value_loss,
};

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

/// How an evaluation reads a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalOptions {
    /// Divides every logit before the loss; `1.0` is the model's own scale.
    pub logit_scale: f32,
    /// Teacher-entropy quantiles to report the means over; `0` reports none.
    pub buckets: usize,
}

impl EvalOptions {
    /// The model's own logits and no bucket table.
    pub const fn plain() -> Self {
        Self {
            logit_scale: 1.0,
            buckets: 0,
        }
    }

    fn validate(&self) -> Result<()> {
        if !(self.logit_scale.is_finite() && self.logit_scale > 0.0) {
            bail!(
                "a logit scale must be positive and finite, not {}",
                self.logit_scale
            );
        }
        Ok(())
    }
}

/// One teacher-entropy quantile of the holdout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bucket {
    /// Positions in the bucket.
    pub positions: usize,
    /// Mean teacher entropy, the bucket's own width.
    pub entropy: f32,
    /// Mean policy cross entropy.
    pub loss: f32,
    /// `loss - entropy`.
    pub kl: f32,
    /// Share whose best legal move is the teacher's.
    pub top1: f32,
    /// Mean `sum p q`.
    pub overlap: f32,
}

/// The holdout split by teacher entropy, sharp first.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalBuckets {
    /// One entry per quantile.
    pub buckets: Vec<Bucket>,
}

impl EvalBuckets {
    /// One line per bucket, so the table can be diffed as a file.
    pub fn lines(&self) -> Vec<String> {
        let count = self.buckets.len();
        self.buckets
            .iter()
            .enumerate()
            .map(|(index, bucket)| {
                format!(
                    "bucket {}/{} positions {} entropy {:.4} loss {:.4} kl {:.4} top1 {:.4} \
                     overlap {:.4}",
                    index + 1,
                    count,
                    bucket.positions,
                    bucket.entropy,
                    bucket.loss,
                    bucket.kl,
                    bucket.top1,
                    bucket.overlap
                )
            })
            .collect()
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
    options: EvalOptions,
) -> Result<EvalSummary> {
    Ok(load_and_score(data_dir, checkpoint, batch_size, device_name, options)?.0)
}

/// Scores `checkpoint` and splits the holdout into `options.buckets` quantiles
/// of teacher entropy.
pub fn entropy_buckets(
    data_dir: &Path,
    checkpoint: &Path,
    batch_size: usize,
    device_name: &str,
    options: EvalOptions,
) -> Result<(EvalSummary, EvalBuckets)> {
    if options.buckets == 0 {
        bail!("ask for at least one bucket");
    }
    let (summary, rows) = load_and_score(data_dir, checkpoint, batch_size, device_name, options)?;
    Ok((summary, quantiles(rows, options.buckets)))
}

fn load_and_score(
    data_dir: &Path,
    checkpoint: &Path,
    batch_size: usize,
    device_name: &str,
    options: EvalOptions,
) -> Result<(EvalSummary, Vec<Row>)> {
    if batch_size == 0 {
        bail!("batch_size must be positive");
    }
    options.validate()?;
    let device = parse_device(device_name)?;
    let net = PolicyNet::load(checkpoint, &device)?;
    score(&net, &device, data_dir, batch_size, options)
}

/// One position's row, filled only when a bucket table was asked for.
struct Row {
    entropy: f32,
    loss: f32,
    top1: f32,
    overlap: f32,
}

/// Scores an already loaded network, which is what the tests use.
fn score(
    net: &PolicyNet,
    device: &Device,
    data_dir: &Path,
    batch_size: usize,
    options: EvalOptions,
) -> Result<(EvalSummary, Vec<Row>)> {
    let mut batcher = Batcher::new(data_dir, net.encoding())?;
    let mut positions = 0usize;
    let (mut loss, mut entropy, mut overlap, mut top1, mut value) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut rows = Vec::new();

    while let Some(batch) = batcher.next_batch(batch_size, device)? {
        let output = super::forward(net, &batch)?;
        let policy = scale_logits(output.policy, options.logit_scale)?;
        let batch_loss = distillation_loss(&policy, &batch.target)?;
        let batch_value = value_loss(&output.value, &batch.value)?;
        let batch_entropy = teacher_entropy(&batch.target);
        let (batch_overlap, batch_top1) = overlap_and_top1(&policy, &batch.target)?;

        if options.buckets > 0 {
            let per_loss = position_losses(&policy, &batch.target)?.to_vec1::<f32>()?;
            let (per_overlap, per_top1) = per_position_overlap_top1(&policy, &batch.target)?;
            for index in 0..batch.len() {
                let row_entropy = row_entropy(&batch.target[index]);
                rows.push(Row {
                    entropy: row_entropy,
                    loss: per_loss[index],
                    top1: per_top1[index],
                    overlap: per_overlap[index],
                });
            }
        }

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
    Ok((
        EvalSummary {
            positions,
            loss,
            entropy,
            kl: loss - entropy,
            overlap: mean(overlap),
            top1: mean(top1),
            value: mean(value),
        },
        rows,
    ))
}

/// Divides every logit by `scale`; `1.0` returns the model's own.
fn scale_logits(policy: LegalLogits, scale: f32) -> Result<LegalLogits> {
    if scale == 1.0 {
        return Ok(policy);
    }
    Ok(LegalLogits {
        values: policy.values.affine(1.0 / f64::from(scale), 0.0)?,
        offsets: policy.offsets,
    })
}

/// Splits the rows into equal-count buckets, sharp teacher entropy first.
fn quantiles(mut rows: Vec<Row>, count: usize) -> EvalBuckets {
    rows.sort_by(|a, b| a.entropy.total_cmp(&b.entropy));
    let total = rows.len();
    let mut buckets = Vec::with_capacity(count);
    for index in 0..count {
        let start = index * total / count;
        let end = (index + 1) * total / count;
        let slice = &rows[start..end];
        if slice.is_empty() {
            continue;
        }
        let mean = |value: fn(&Row) -> f32| {
            slice.iter().map(|row| f64::from(value(row))).sum::<f64>() / slice.len() as f64
        };
        let entropy = mean(|row| row.entropy) as f32;
        let loss = mean(|row| row.loss) as f32;
        buckets.push(Bucket {
            positions: slice.len(),
            entropy,
            loss,
            kl: loss - entropy,
            top1: mean(|row| row.top1) as f32,
            overlap: mean(|row| row.overlap) as f32,
        });
    }
    EvalBuckets { buckets }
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
        let summary = evaluate(&data, &checkpoint, 2, "cpu", EvalOptions::plain()).unwrap();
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
        let summary = evaluate(&data, &checkpoint, 2, "cpu", EvalOptions::plain()).unwrap();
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
        let whole = evaluate(&data, &checkpoint, 8, "cpu", EvalOptions::plain()).unwrap();
        let singles = evaluate(&data, &checkpoint, 1, "cpu", EvalOptions::plain()).unwrap();
        let ragged = evaluate(&data, &checkpoint, 2, "cpu", EvalOptions::plain()).unwrap();
        for other in [singles, ragged] {
            assert_eq!(other.positions, whole.positions);
            assert!((other.loss - whole.loss).abs() < 1e-5);
            assert!((other.entropy - whole.entropy).abs() < 1e-5);
            assert!((other.overlap - whole.overlap).abs() < 1e-5);
            assert!((other.top1 - whole.top1).abs() < 1e-5);
            assert!((other.value - whole.value).abs() < 1e-5);
        }
    }

    #[test]
    fn the_buckets_reproduce_the_overall_means() {
        let (data, checkpoint) = fixture("buckets");
        let plain = evaluate(&data, &checkpoint, 2, "cpu", EvalOptions::plain()).unwrap();
        let (summary, buckets) = entropy_buckets(
            &data,
            &checkpoint,
            2,
            "cpu",
            EvalOptions {
                logit_scale: 1.0,
                buckets: 3,
            },
        )
        .unwrap();

        // One pass over the same positions: the summary cannot move.
        assert_eq!(summary, plain);
        assert_eq!(buckets.buckets.len(), 3);
        let weighted = |value: fn(&Bucket) -> f32| {
            buckets
                .buckets
                .iter()
                .map(|bucket| f64::from(value(bucket)) * bucket.positions as f64)
                .sum::<f64>()
                / plain.positions as f64
        };
        assert!((weighted(|bucket| bucket.loss) as f32 - plain.loss).abs() < 1e-5);
        assert!((weighted(|bucket| bucket.entropy) as f32 - plain.entropy).abs() < 1e-5);
        assert!((weighted(|bucket| bucket.top1) as f32 - plain.top1).abs() < 1e-5);
        assert!((weighted(|bucket| bucket.overlap) as f32 - plain.overlap).abs() < 1e-5);

        // Sharp-first, so the buckets' own entropies may not fall.
        for pair in buckets.buckets.windows(2) {
            assert!(pair[0].entropy <= pair[1].entropy + 1e-6);
        }
        assert_eq!(buckets.lines().len(), 3);
        assert!(buckets.lines()[0].starts_with("bucket 1/3"));
    }

    #[test]
    fn top1_survives_a_positive_logit_scale() {
        let (data, checkpoint) = fixture("scale");
        let plain = evaluate(&data, &checkpoint, 2, "cpu", EvalOptions::plain()).unwrap();
        let sharp = evaluate(
            &data,
            &checkpoint,
            2,
            "cpu",
            EvalOptions {
                logit_scale: 0.5,
                buckets: 0,
            },
        )
        .unwrap();
        // A monotone rescaling cannot reorder logits, so the argmax column is
        // the same; the distribution columns are not.
        assert!((sharp.top1 - plain.top1).abs() < 1e-6);
        assert!((sharp.loss - plain.loss).abs() > 1e-6);
    }

    #[test]
    fn a_bad_logit_scale_is_refused() {
        let (data, checkpoint) = fixture("bad-scale");
        for scale in [-1.0f32, 0.0, f32::NAN, f32::INFINITY] {
            let error = evaluate(
                &data,
                &checkpoint,
                2,
                "cpu",
                EvalOptions {
                    logit_scale: scale,
                    buckets: 0,
                },
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("logit scale"), "{scale}: {error}");
        }
    }
}
