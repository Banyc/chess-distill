//! The distillation loss.
//!
//! The model produces one logit `z_i` per policy index. Over the legal indices
//! `L` of a position it induces
//!
//! ```text
//! q_i = exp(z_i) / sum_{j in L} exp(z_j)
//! ```
//!
//! and the loss is the cross entropy against the teacher distribution `p`:
//!
//! ```text
//! L(p, q) = - sum_{i in L} p_i log q_i
//! ```
//!
//! Because `p` sums to 1, this equals `H(p) + KL(p || q)`: minimizing it
//! matches the model's distribution to the teacher's, and the gradient with
//! respect to the logits is `q_i - p_i`.
//!
//! Illegal indices are removed by adding a large negative constant before the
//! softmax. `-1e9` rather than `-inf` because a row with no legal index (never
//! written by the generator, but possible in a corrupt shard) then yields a
//! finite loss instead of a NaN that poisons every weight on the next step.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::ops::{log_softmax, softmax};

/// Logit penalty for an index that is not legal in the position.
pub const ILLEGAL_LOGIT: f64 = -1e9;

/// Adds the mask penalty to the logits: legal indices unchanged, illegal
/// indices pushed far below any real logit.
pub fn mask_logits(logits: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let penalty = mask.affine(-1.0, 1.0)?.affine(ILLEGAL_LOGIT, 0.0)?;
    logits.broadcast_add(&penalty)
}

/// `log q_i` over the legal moves, `[batch, POLICY_SIZE]`.
pub fn log_probabilities(logits: &Tensor, mask: &Tensor) -> Result<Tensor> {
    log_softmax(&mask_logits(logits, mask)?, D::Minus1)
}

/// Mean cross entropy between the teacher target and the model, over the batch.
pub fn distillation_loss(logits: &Tensor, mask: &Tensor, target: &Tensor) -> Result<Tensor> {
    let log_probabilities = log_probabilities(logits, mask)?;
    let per_position = log_probabilities
        .broadcast_mul(&target.neg()?)?
        .sum(D::Minus1)?;
    per_position.mean_all()
}

/// Mean teacher entropy `H(p)` over the batch, in nats.
///
/// The zero entries of the dense target must contribute exactly zero, and
/// `0 * log 0` is `NaN`, so the log is taken of `p + 1e-30`: that term is then
/// `0 * -69.08 = 0`, and a non-zero `p` moves by far less than its own precision.
pub fn teacher_entropy(target: &Tensor) -> Result<f32> {
    let batch = target.dims()[0] as f64;
    let terms = target.broadcast_mul(&target.affine(1.0, 1e-30)?.log()?)?;
    terms
        .sum_all()?
        .affine(-1.0 / batch, 0.0)?
        .to_scalar::<f32>()
}

/// Mean `sum_c p_c q_c` over the batch: the probability that a move drawn from
/// the teacher and a move drawn from the model are the same move.
///
/// It reads both distributions, so it moves on every step, unlike the argmax
/// agreement, which is a step function of the logits.
pub fn overlap(logits: &Tensor, mask: &Tensor, target: &Tensor) -> Result<f32> {
    let batch = target.dims()[0] as f64;
    let model = softmax(&mask_logits(logits, mask)?, D::Minus1)?;
    target
        .broadcast_mul(&model)?
        .sum_all()?
        .affine(1.0 / batch, 0.0)?
        .to_scalar::<f32>()
}

/// Fraction of positions where the model's best legal move is the teacher's.
pub fn top1_agreement(logits: &Tensor, mask: &Tensor, target: &Tensor) -> Result<f32> {
    let predicted = mask_logits(logits, mask)?.argmax(D::Minus1)?;
    let teacher = target.argmax(D::Minus1)?;
    let agrees = predicted
        .broadcast_eq(&teacher)?
        .to_dtype(DType::F32)?
        .mean_all()?
        .to_scalar::<f32>()?;
    Ok(agrees)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::POLICY_SIZE;
    use candle_core::{Device, Var};

    fn logits(values: &[f32], device: &Device) -> Tensor {
        Tensor::from_vec(values.to_vec(), (1, POLICY_SIZE), device).unwrap()
    }

    fn mask(legal: &[usize], device: &Device) -> Tensor {
        let mut values = vec![0f32; POLICY_SIZE];
        for index in legal {
            values[*index] = 1.0;
        }
        Tensor::from_vec(values, (1, POLICY_SIZE), device).unwrap()
    }

    fn target(probabilities: &[(usize, f32)], device: &Device) -> Tensor {
        let mut values = vec![0f32; POLICY_SIZE];
        for (index, probability) in probabilities {
            values[*index] = *probability;
        }
        Tensor::from_vec(values, (1, POLICY_SIZE), device).unwrap()
    }

    #[test]
    fn legal_indices_are_untouched_and_illegal_ones_are_buried() {
        let device = Device::Cpu;
        let mut values = vec![0f32; POLICY_SIZE];
        values[3] = 2.0;
        values[4] = 99.0;
        let masked = mask_logits(&logits(&values, &device), &mask(&[3], &device))
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(masked[0][3], 2.0);
        assert!(masked[0][4] < -1e8);
    }

    #[test]
    fn matching_the_teacher_costs_less_than_contradicting_it() {
        let device = Device::Cpu;
        let legal = [2usize, 5];
        let mask = mask(&legal, &device);
        let teacher = target(&[(2, 0.75), (5, 0.25)], &device);

        let mut agreeing = vec![0f32; POLICY_SIZE];
        agreeing[2] = 1.0;
        agreeing[5] = 0.0;
        let mut contradicting = vec![0f32; POLICY_SIZE];
        contradicting[2] = 0.0;
        contradicting[5] = 1.0;

        let a = distillation_loss(&logits(&agreeing, &device), &mask, &teacher)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let b = distillation_loss(&logits(&contradicting, &device), &mask, &teacher)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(a < b);
        // log-softmax of the two logits {1, 0} gives 0.7311 and 0.2689, so the
        // cross entropy is 0.75·0.3133 + 0.25·1.3133 and its mirror image.
        assert!((a - 0.563_261_7).abs() < 1e-5, "loss {a}");
        assert!((b - 1.063_261_7).abs() < 1e-5, "loss {b}");
    }

    #[test]
    fn a_uniform_teacher_over_legal_moves_costs_the_uniform_log() {
        let device = Device::Cpu;
        let legal = [1usize, 7, 9, 11];
        let mask = mask(&legal, &device);
        let teacher = target(&legal.map(|i| (i, 0.25)), &device);
        let uniform = logits(&vec![0f32; POLICY_SIZE], &device);
        let loss = distillation_loss(&uniform, &mask, &teacher)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((loss - 4f32.ln()).abs() < 1e-5, "loss {loss}");
    }

    #[test]
    fn teacher_entropy_is_log_four_for_a_uniform_teacher() {
        let device = Device::Cpu;
        let legal = [1usize, 7, 9, 11];
        let teacher = target(&legal.map(|i| (i, 0.25)), &device);
        let entropy = teacher_entropy(&teacher).unwrap();
        assert!((entropy - 4f32.ln()).abs() < 1e-5, "entropy {entropy}");
    }

    #[test]
    fn teacher_entropy_of_a_point_mass_is_zero() {
        let device = Device::Cpu;
        let teacher = target(&[(7, 1.0)], &device);
        assert_eq!(teacher_entropy(&teacher).unwrap(), 0.0);
    }

    #[test]
    fn overlap_is_the_collision_probability() {
        let device = Device::Cpu;
        let legal = [1usize, 7, 9, 11];
        let mask = mask(&legal, &device);
        let teacher = target(&legal.map(|i| (i, 0.25)), &device);
        let uniform = logits(&vec![0f32; POLICY_SIZE], &device);
        let same = overlap(&uniform, &mask, &teacher).unwrap();
        assert!((same - 0.25).abs() < 1e-5, "overlap {same}");

        // All the model mass on a move the teacher does not play: no overlap.
        let mut contrary = vec![0f32; POLICY_SIZE];
        contrary[9] = 20.0;
        let contrary = logits(&contrary, &device);
        let wrong = overlap(&contrary, &mask, &target(&[(1, 1.0)], &device)).unwrap();
        assert!(wrong < 1e-4, "overlap {wrong}");
        // The same model against the uniform teacher keeps one quarter.
        assert!(overlap(&contrary, &mask, &teacher).unwrap() > wrong);
    }

    #[test]
    fn the_gradient_of_a_legal_logit_is_q_minus_p() {
        let device = Device::Cpu;
        let legal = [2usize, 5, 9];
        let mask = mask(&legal, &device);
        let teacher = target(&[(2, 0.5), (5, 0.3), (9, 0.2)], &device);
        let target_values = teacher.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        let mut values = vec![0f32; POLICY_SIZE];
        values[2] = 0.7;
        values[5] = -0.2;
        values[9] = 1.1;
        values[4] = 3.0; // illegal, and the largest logit in the row

        let row = Var::from_tensor(&logits(&values, &device)).unwrap();
        let loss = distillation_loss(row.as_tensor(), &mask, &teacher).unwrap();
        let gradient = loss
            .backward()
            .unwrap()
            .get(&row)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        // q over the legal set, computed here from the same logits.
        let weights = [0.7f32.exp(), (-0.2f32).exp(), 1.1f32.exp()];
        let total: f32 = weights.iter().sum();
        let q = |index: usize| {
            let position = legal.iter().position(|legal| *legal == index).unwrap();
            weights[position] / total
        };

        for index in legal {
            let expected = q(index) - target_values[index];
            assert!(
                (gradient[index] - expected).abs() < 1e-5,
                "index {index}: {} vs q - p = {expected}",
                gradient[index]
            );

            // A central difference on the same logit agrees with the formula.
            let epsilon = 1e-3;
            let loss_at = |delta: f32| {
                let mut moved = values.clone();
                moved[index] += delta;
                distillation_loss(&logits(&moved, &device), &mask, &teacher)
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

        // No legal mask entry, no mass and no target mass: nothing to move.
        for index in [0usize, 4, 20_479] {
            assert_eq!(gradient[index], 0.0, "illegal index {index} took a step");
        }
    }

    #[test]
    fn an_all_illegal_row_keeps_the_loss_finite() {
        let device = Device::Cpu;
        let mask = Tensor::zeros((1, POLICY_SIZE), DType::F32, &device).unwrap();
        let teacher = Tensor::zeros((1, POLICY_SIZE), DType::F32, &device).unwrap();
        let loss = distillation_loss(&logits(&vec![0f32; POLICY_SIZE], &device), &mask, &teacher)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(loss.is_finite(), "loss {loss}");
    }

    #[test]
    fn top1_compares_legal_choices_only() {
        let device = Device::Cpu;
        let mut values = vec![0f32; POLICY_SIZE];
        values[4] = 10.0; // illegal, the best raw logit
        values[7] = 1.0;
        let teacher = target(&[(7, 1.0)], &device);
        assert_eq!(
            top1_agreement(&logits(&values, &device), &mask(&[7], &device), &teacher).unwrap(),
            1.0
        );
        assert_eq!(
            top1_agreement(&logits(&values, &device), &mask(&[4, 7], &device), &teacher).unwrap(),
            0.0
        );
    }
}
