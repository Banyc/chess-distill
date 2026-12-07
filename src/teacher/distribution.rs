//! The teacher's move distribution.
//!
//! Stockfish's MultiPV mode ranks the best `k` moves of a position and scores
//! each one. Distillation needs a probability for every ranked move, so the
//! scores are passed through a Boltzmann (softmax) distribution:
//!
//! ```text
//! p_i = exp(s_i / T) / sum_j exp(s_j / T)
//! ```
//!
//! with `s_i` the score of move `i` in centipawns from the side to move's point
//! of view, and `T` the temperature in centipawns. A mate score has no
//! centipawn value, so it is projected onto a fixed `mate_cp`:
//! mate in `n` for the side to move is worth `mate_cp - n`, and being mated in
//! `n` is worth `-(mate_cp + n)`, which orders shorter mates above longer ones
//! on both sides of zero.
//!
//! See `docs/loss.md` for how the model is trained against this distribution.

use crate::board::MoveIndex;

/// A Stockfish score from the side to move's point of view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Score {
    /// Centipawns.
    Cp(i32),
    /// Mate in `n` moves for the side to move when positive, against it when
    /// negative.
    Mate(i32),
}

/// Mapping from scores to the distribution's exponent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TeacherParams {
    /// Temperature in centipawns. Smaller means the target concentrates on the
    /// best move; larger means it approaches uniform over the ranked moves.
    pub temperature_cp: f64,
    /// Centipawn value assigned to being mated.
    pub mate_cp: f64,
}

impl Default for TeacherParams {
    fn default() -> Self {
        Self {
            temperature_cp: 100.0,
            mate_cp: 10_000.0,
        }
    }
}

/// Projects a score onto the centipawn axis.
pub fn centipawns(score: Score, mate_cp: f64) -> f64 {
    match score {
        Score::Cp(cp) => f64::from(cp),
        Score::Mate(n) if n > 0 => mate_cp - f64::from(n),
        Score::Mate(n) => -(mate_cp + f64::from(n)),
    }
}

/// Centipawns at which the value target saturates: four pawns is
/// `tanh(1) = 0.76`, ten pawns is `0.9999`.
pub const VALUE_SCALE_CP: f64 = 400.0;

/// The teacher's value for a position, in `[-1, 1]`.
///
/// `tanh(score / VALUE_SCALE_CP)` keeps the sign from the side to move's point
/// of view, compresses a large advantage instead of clipping it, and maps a
/// mate to +1 or -1 because the projected mate score is far past the scale.
pub fn value_target(score: Score, params: &TeacherParams) -> f32 {
    (centipawns(score, params.mate_cp) / VALUE_SCALE_CP).tanh() as f32
}

/// Turns ranked scores into a probability per move.
///
/// The result has one entry per input move and sums to 1. Scores are shifted by
/// their maximum before exponentiation so that large scores neither overflow
/// nor underflow; the shift cancels in the ratio.
pub fn distribution(
    scored: &[(MoveIndex, Score)],
    params: &TeacherParams,
) -> Vec<(MoveIndex, f64)> {
    assert!(
        !scored.is_empty(),
        "a position with no scored move has no target"
    );
    assert!(
        params.temperature_cp > 0.0,
        "teacher temperature must be positive"
    );

    let logits: Vec<f64> = scored
        .iter()
        .map(|(_, score)| centipawns(*score, params.mate_cp) / params.temperature_cp)
        .collect();
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logits.iter().map(|logit| (logit - max).exp()).collect();
    let total: f64 = weights.iter().sum();

    scored
        .iter()
        .zip(weights)
        .map(|((index, _), weight)| (*index, weight / total))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(temperature_cp: f64) -> TeacherParams {
        TeacherParams {
            temperature_cp,
            ..TeacherParams::default()
        }
    }

    fn probabilities(scored: &[(MoveIndex, Score)], temperature_cp: f64) -> Vec<f64> {
        distribution(scored, &params(temperature_cp))
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }

    #[test]
    fn equal_scores_are_uniform() {
        let scored = [(1, Score::Cp(0)), (2, Score::Cp(0)), (3, Score::Cp(0))];
        for p in probabilities(&scored, 100.0) {
            assert!((p - 1.0 / 3.0).abs() < 1e-12);
        }
    }

    #[test]
    fn shifting_every_score_leaves_the_distribution_unchanged() {
        let base = [(1, Score::Cp(20)), (2, Score::Cp(-40)), (3, Score::Cp(90))];
        let shifted = [
            (1, Score::Cp(220)),
            (2, Score::Cp(160)),
            (3, Score::Cp(290)),
        ];
        let a = probabilities(&base, 100.0);
        let b = probabilities(&shifted, 100.0);
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-12);
        }
    }

    #[test]
    fn lower_temperature_concentrates_on_the_best_move() {
        let scored = [(0, Score::Cp(0)), (1, Score::Cp(100)), (2, Score::Cp(-100))];
        let cold = probabilities(&scored, 1.0);
        assert!(cold[1] > 0.999, "cold distribution is {cold:?}");
        let warm = probabilities(&scored, 1_000.0);
        assert!(warm[1] > warm[0] && warm[0] > warm[2]);
        assert!(warm[1] < 0.4, "warm distribution is {warm:?}");
    }

    #[test]
    fn the_value_target_is_signed_and_saturating() {
        let params = TeacherParams::default();
        assert_eq!(value_target(Score::Cp(0), &params), 0.0);
        let four = value_target(Score::Cp(400), &params);
        assert!((four - 1f32.tanh()).abs() < 1e-6, "{four}");
        let ten = value_target(Score::Cp(4_000), &params);
        assert!(ten > 0.999, "{ten}");
        assert!(value_target(Score::Cp(-400), &params) < -0.7);
        assert_eq!(value_target(Score::Mate(1), &params), 1.0);
        assert_eq!(value_target(Score::Mate(-1), &params), -1.0);
    }

    #[test]
    fn sums_to_one() {
        let scored = [
            (0, Score::Cp(123)),
            (1, Score::Mate(4)),
            (2, Score::Mate(-2)),
        ];
        let total: f64 = probabilities(&scored, 300.0).into_iter().sum();
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn mates_outrank_material_and_order_by_distance() {
        let mate_cp = 10_000.0;
        let values = [
            centipawns(Score::Mate(1), mate_cp),
            centipawns(Score::Mate(9), mate_cp),
            centipawns(Score::Cp(2_000), mate_cp),
            centipawns(Score::Cp(0), mate_cp),
            centipawns(Score::Mate(-9), mate_cp),
            centipawns(Score::Mate(-1), mate_cp),
        ];
        assert!(values.windows(2).all(|w| w[0] > w[1]), "{values:?}");
        assert_eq!(values[4], -9_991.0);
        assert_eq!(values[5], -9_999.0);
        assert_eq!(values[3], 0.0);
    }
}
