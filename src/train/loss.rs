//! The distillation loss over each position's legal moves.
//!
//! The head emits one logit per legal move, so the softmax is taken over that
//! position's slice rather than over the whole index space:
//!
//! ```text
//! q_k = exp(z_k) / sum_{j in L_n} exp(z_j)      for k in L_n
//! ```
//!
//! and the loss is the cross entropy against the teacher distribution:
//!
//! ```text
//! L = -(1/N) sum_n sum_{k in L_n} p_k log q_k
//! ```
//!
//! Because `p` sums to 1 over `L_n`, this equals `H(p) + KL(p || q)`, and the
//! gradient with respect to a legal logit is `q_k - p_k`; `docs/loss.md`
//! derives it. An index outside `L_n` has no logit at all, so it receives
//! neither mass nor gradient: the mask is the shape of the computation, not a
//! constant added to the logits.

use anyhow::{Result, bail};
use candle_core::Tensor;
use candle_nn::ops::{log_softmax, softmax};

use crate::model::LegalLogits;

/// Mean cross entropy between the teacher target and the model, over the batch.
pub fn distillation_loss(logits: &LegalLogits, targets: &[Vec<f32>]) -> Result<Tensor> {
    Ok(position_losses(logits, targets)?.mean_all()?)
}

/// Each position's cross entropy, in the batch's order.
pub fn position_losses(logits: &LegalLogits, targets: &[Vec<f32>]) -> Result<Tensor> {
    check(logits, targets)?;
    let mut terms = Vec::with_capacity(targets.len());
    for (position, target) in targets.iter().enumerate() {
        let slice = logits.position(position)?;
        let target = target_row(&slice, target)?;
        let log_probabilities = log_softmax(&slice, 0)?;
        terms.push(log_probabilities.broadcast_mul(&target.neg()?)?.sum_all()?);
    }
    Ok(Tensor::stack(&terms, 0)?)
}

/// Mean teacher entropy `H(p)` over the batch, in nats.
///
/// The target is a short dense row per position, so this is read on the host:
/// `p log p` is skipped where `p = 0`, which is the only place the sum can
/// produce `0 * -inf = NaN`.
pub fn teacher_entropy(targets: &[Vec<f32>]) -> f32 {
    if targets.is_empty() {
        return f32::NAN;
    }
    let total: f64 = targets
        .iter()
        .map(|target| f64::from(row_entropy(target)))
        .sum();
    (total / targets.len() as f64) as f32
}

/// One position's teacher entropy `H(p)`, in nats.
pub fn row_entropy(target: &[f32]) -> f32 {
    -target
        .iter()
        .filter(|probability| **probability > 0.0)
        .map(|probability| f64::from(*probability) * f64::from(*probability).ln())
        .sum::<f64>() as f32
}

/// Mean overlap `sum_k p_k q_k` and mean argmax agreement over the batch.
///
/// Overlap reads both distributions, so it moves on every step; the argmax
/// agreement is a step function of the logits and only says whether the model's
/// first choice is the teacher's.
pub fn overlap_and_top1(logits: &LegalLogits, targets: &[Vec<f32>]) -> Result<(f32, f32)> {
    let (overlaps, hits) = per_position_overlap_top1(logits, targets)?;
    let overlap = overlaps.iter().map(|o| f64::from(*o)).sum::<f64>() / overlaps.len() as f64;
    let top1 = hits.iter().map(|h| f64::from(*h)).sum::<f64>() / hits.len() as f64;
    Ok((overlap as f32, top1 as f32))
}

/// Each position's overlap and its argmax agreement (`1.0` or `0.0`).
pub fn per_position_overlap_top1(
    logits: &LegalLogits,
    targets: &[Vec<f32>],
) -> Result<(Vec<f32>, Vec<f32>)> {
    check(logits, targets)?;
    let mut overlaps = Vec::with_capacity(targets.len());
    let mut hits = Vec::with_capacity(targets.len());
    for (position, row) in targets.iter().enumerate() {
        let slice = logits.position(position)?;
        let target = target_row(&slice, row)?;
        let model = softmax(&slice, 0)?;
        overlaps.push(
            model
                .broadcast_mul(&target)?
                .sum_all()?
                .to_scalar::<f32>()?,
        );

        let predicted = slice.argmax(0)?.to_scalar::<u32>()? as usize;
        let teacher = row
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(index, _)| index)
            .unwrap_or(0);
        hits.push(if predicted == teacher { 1.0 } else { 0.0 });
    }
    Ok((overlaps, hits))
}

/// Mean squared error between the value head and its targets.
pub fn value_loss(predictions: &Tensor, targets: &[f32]) -> Result<Tensor> {
    if predictions.elem_count() != targets.len() {
        bail!(
            "{} predictions for {} targets",
            predictions.elem_count(),
            targets.len()
        );
    }
    let target = Tensor::from_vec(targets.to_vec(), (targets.len(),), predictions.device())?;
    Ok(predictions.broadcast_sub(&target)?.sqr()?.mean_all()?)
}

pub(crate) fn target_row(slice: &Tensor, target: &[f32]) -> Result<Tensor> {
    Ok(Tensor::from_vec(
        target.to_vec(),
        (target.len(),),
        slice.device(),
    )?)
}

/// Checks that every position has a target row as long as its logit slice.
fn check(logits: &LegalLogits, targets: &[Vec<f32>]) -> Result<()> {
    let positions = logits.positions();
    if targets.len() != positions || logits.offsets.first() != Some(&0) {
        bail!("{} target rows for {positions} positions", targets.len());
    }
    for (position, target) in targets.iter().enumerate() {
        let expected = logits.offsets[position + 1] - logits.offsets[position];
        if target.len() != expected {
            bail!(
                "position {position}: {} target slots for {expected} logits",
                target.len()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Var};

    use super::*;

    fn device() -> Device {
        Device::Cpu
    }

    /// Logits for one position whose legal moves are `len` in number.
    fn one_position(values: &[f32]) -> LegalLogits {
        LegalLogits {
            values: Tensor::from_vec(values.to_vec(), (values.len(),), &device()).unwrap(),
            offsets: vec![0, values.len()],
        }
    }

    #[test]
    fn a_uniform_model_pays_the_uniform_log() {
        let logits = one_position(&[0.0, 0.0, 0.0, 0.0]);
        let target = vec![vec![0.25, 0.25, 0.25, 0.25]];
        let loss = distillation_loss(&logits, &target)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((loss - 4f32.ln()).abs() < 1e-5, "loss {loss}");
    }

    #[test]
    fn the_gradient_of_a_legal_logit_is_q_minus_p() {
        let values = vec![0.7f32, -0.2, 1.1];
        let target = vec![0.5f32, 0.3, 0.2];

        let row = Var::from_tensor(
            &Tensor::from_vec(values.clone(), (values.len(),), &device()).unwrap(),
        )
        .unwrap();
        let logits = LegalLogits {
            values: row.as_tensor().clone(),
            offsets: vec![0, values.len()],
        };
        let loss = distillation_loss(&logits, std::slice::from_ref(&target)).unwrap();
        let gradient = loss
            .backward()
            .unwrap()
            .get(&row)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        // q over the same logits, computed here.
        let weights = [0.7f32.exp(), (-0.2f32).exp(), 1.1f32.exp()];
        let total: f32 = weights.iter().sum();
        let epsilon = 1e-3;
        for index in 0..values.len() {
            let q = weights[index] / total;
            let expected = q - target[index];
            assert!(
                (gradient[index] - expected).abs() < 1e-5,
                "index {index}: {} vs q - p = {expected}",
                gradient[index]
            );

            let loss_at = |delta: f32| {
                let mut moved = values.clone();
                moved[index] += delta;
                distillation_loss(&one_position(&moved), std::slice::from_ref(&target))
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
            };
            let numeric = (loss_at(epsilon) - loss_at(-epsilon)) / (2.0 * epsilon);
            assert!(
                (numeric - expected).abs() < 1e-3,
                "index {index}: numeric {numeric} vs q - p = {expected}"
            );
        }
    }

    #[test]
    fn the_batch_mean_is_over_positions() {
        // Two positions of one legal move each: both losses are zero.
        let logits = LegalLogits {
            values: Tensor::from_vec(vec![0.3f32, -1.0], (2,), &device()).unwrap(),
            offsets: vec![0, 1, 2],
        };
        let loss = distillation_loss(&logits, &[vec![1.0], vec![1.0]])
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(loss.abs() < 1e-6, "loss {loss}");
    }

    #[test]
    fn entropy_sums_only_over_what_the_teacher_played() {
        let uniform = teacher_entropy(&[vec![0.25, 0.25, 0.25, 0.25]]);
        assert!((uniform - 4f32.ln()).abs() < 1e-5, "{uniform}");
        assert_eq!(teacher_entropy(&[vec![1.0, 0.0, 0.0]]), 0.0);
        let mixed = teacher_entropy(&[vec![0.5, 0.5], vec![1.0, 0.0]]);
        assert!((mixed - 2f32.ln() / 2.0).abs() < 1e-5, "{mixed}");
    }

    #[test]
    fn overlap_is_the_collision_probability() {
        let logits = one_position(&[-1.0, 0.0, 1.0]);
        let (overlap, top1) = overlap_and_top1(&logits, &[vec![0.0, 0.5, 0.5]]).unwrap();
        // softmax(-1, 0, 1) = (0.0900, 0.2447, 0.6652); the teacher splits the
        // last two evenly, so the overlap is (0.2447 + 0.6652) / 2.
        assert!((overlap - 0.454_97).abs() < 1e-4, "overlap {overlap}");
        assert_eq!(top1, 1.0);

        let (overlap, top1) = overlap_and_top1(&logits, &[vec![1.0, 0.0, 0.0]]).unwrap();
        assert!((overlap - 0.090_03).abs() < 1e-4, "overlap {overlap}");
        assert_eq!(top1, 0.0);
    }

    #[test]
    fn the_value_loss_is_a_mean_squared_error() {
        let predictions = Tensor::from_vec(vec![1.0f32, -1.0], (2,), &device()).unwrap();
        let loss = value_loss(&predictions, &[1.0, 1.0])
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((loss - 2.0).abs() < 1e-6, "loss {loss}");
        let zero = value_loss(&predictions, &[1.0, -1.0])
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(zero.abs() < 1e-6, "loss {zero}");
        assert!(value_loss(&predictions, &[1.0]).is_err());
    }

    #[test]
    fn a_target_row_of_the_wrong_length_is_an_error() {
        let logits = one_position(&[0.0, 0.0]);
        assert!(distillation_loss(&logits, &[vec![1.0]]).is_err());
        assert!(distillation_loss(&logits, &[vec![1.0], vec![1.0]]).is_err());
    }
}
