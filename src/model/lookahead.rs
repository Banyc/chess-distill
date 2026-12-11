//! One ply of lookahead inside the forward pass.
//!
//! A move's score is the value of the position it leads to, read from the same
//! trunk with no new parameters:
//!
//! ```text
//! score(m) = logit(m) + LOOKAHEAD_SCALE * (-v(child(p, m)))
//! ```
//!
//! The negation is the convention, not a detail: the value head is signed for
//! the side to move, and the side to move in the child is the opponent. A move
//! that leaves the opponent in a lost position has `v` near `-1` for them, so it
//! gains about `+LOOKAHEAD_SCALE` of logit here.
//!
//! Only the top `candidates` moves by the prior are scored, so the cost is
//! `candidates` extra positions per position instead of one per legal move, and
//! the gradient flows through the child forwards as well as through the parent's.

use anyhow::{Context, Result, anyhow, bail};
use candle_core::Tensor;

use crate::board::MoveIndex;
use crate::board::Position;
use shakmaty::Position as _;
use crate::board::mv::index as move_index;
use crate::board::position::legal_moves;
use crate::encode::encode;
use crate::encode::planes::{BOARD_SQUARES, ENCODED_SIZE, NUM_PLANES};

use super::PolicyNet;
use super::head::LegalLogits;
use super::Output;

/// Logits one unit of child value is worth, so a child value in `[-1, 1]` moves
/// the parent's logit by at most this much.
pub const LOOKAHEAD_SCALE: f32 = 4.0;

impl PolicyNet {
    /// Policy and value with one ply of lookahead over the top `candidates`
    /// moves of each position.
    ///
    /// `positions` must be the positions `planes` and `legal` came from, in the
    /// same order: the children are built by playing those moves, so a batch
    /// without them cannot be looked ahead from.
    pub fn forward_with_lookahead(
        &self,
        planes: &Tensor,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        candidates: usize,
    ) -> Result<Output> {
        if candidates == 0 {
            bail!("lookahead must score at least one candidate, not zero");
        }
        let batch = planes.dims()[0];
        if positions.len() != batch || legal.len() != batch {
            bail!(
                "lookahead needs one position and one move list per row: {batch} rows, \
                 {} positions, {} move lists",
                positions.len(),
                legal.len()
            );
        }

        let xs = self.encode(planes)?;
        let policy = self.head.forward_legal(&xs, legal)?;
        let value = self.value.forward(&xs)?;

        let (picks, children) = self.candidates(&policy, legal, positions, candidates)?;
        let count = picks.len();
        let device = planes.device();
        let children = Tensor::from_vec(
            children,
            (count, NUM_PLANES, BOARD_SQUARES),
            device,
        )
        .context("child planes")?;
        let child_value = self.value.forward(&self.encode(&children)?)?;
        // The child is scored for the opponent, so its value is negated to
        // become this move's value for the side to move.
        let gain = child_value.neg()?.affine(LOOKAHEAD_SCALE as f64, 0.0)?;
        let index = Tensor::from_vec(picks, (count,), device)?;
        let values = policy.values.index_add(&index, &gain, 0)?;
        Ok(Output {
            policy: LegalLogits {
                values,
                offsets: policy.offsets,
            },
            value,
        })
    }

    /// The top `candidates` slots of each position by the policy's own logits,
    /// and the planes of the positions those moves lead to.
    ///
    /// Returns the flat index of each picked slot in the concatenated logits,
    /// and the child planes back to back.
    fn candidates(
        &self,
        policy: &LegalLogits,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        candidates: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let mut picks = Vec::new();
        let mut planes = Vec::new();
        for (row, position) in positions.iter().enumerate() {
            let logits = policy.position(row)?.to_vec1::<f32>()?;
            if logits.len() != legal[row].len() {
                bail!(
                    "row {row} has {} logits and {} legal moves",
                    logits.len(),
                    legal[row].len()
                );
            }
            let moves = legal_moves(position);
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            for slot in order.into_iter().take(candidates) {
                let mv = *moves
                    .get(slot)
                    .with_context(|| format!("row {row} has no move at slot {slot}"))?;
                if move_index(mv) != legal[row][slot] {
                    bail!(
                        "row {row} slot {slot}: the move list indexes {}, the legal list {}",
                        move_index(mv),
                        legal[row][slot]
                    );
                }
                let child = position
                    .clone()
                    .play(mv)
                    .map_err(|error| anyhow!("row {row} slot {slot} does not play: {error}"))?;
                let encoded = encode(&child);
                debug_assert_eq!(encoded.len(), ENCODED_SIZE);
                planes.extend_from_slice(&encoded);
                picks.push((policy.offsets[row] + slot) as u32);
            }
        }
        Ok((picks, planes))
    }
}

/// `logit + LOOKAHEAD_SCALE * value`, the fold the lookahead applies, as a
/// scalar so the direction can be tested without a network.
pub fn boosted(logit: f32, child_value_for_mover: f32) -> f32 {
    logit + LOOKAHEAD_SCALE * child_value_for_mover
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::mv::index as move_index;
    use crate::board::position::{legal_moves, startpos};
    use crate::model::ModelConfig;
    use candle_core::Device;

    fn tiny() -> PolicyNet {
        PolicyNet::new(
            ModelConfig {
                d_model: 16,
                n_layers: 1,
                n_heads: 2,
                d_ff: 32,
                lookahead: Some(2),
            },
            &Device::Cpu,
        )
        .unwrap()
    }

    #[test]
    fn a_move_that_loses_the_child_scores_lower() {
        // The child's value is the opponent's, so the mover's gain is its
        // negation: +0.5 for the mover is a child value of -0.5.
        let good = boosted(0.0, 0.5);
        let bad = boosted(0.0, -0.5);
        assert!(good > bad, "{good} should beat {bad}");
        // And the scale is the documented one, not a sign accident.
        assert!((good - LOOKAHEAD_SCALE * 0.5).abs() < 1e-6);
        assert!((boosted(1.0, 0.0) - 1.0).abs() < 1e-6, "a level child changes nothing");
    }

    #[test]
    fn the_forward_adds_minus_the_child_value() {
        // Through the real forward, not the scalar helper: with every legal move
        // as a candidate, each logit must move by LOOKAHEAD_SCALE * -v(child),
        // where v is the same trunk's value for the position after the move.
        let net = tiny();
        let position = startpos();
        let moves = legal_moves(&position);
        let legal: Vec<MoveIndex> = moves.iter().map(|mv| move_index(*mv)).collect();
        let planes = Tensor::from_vec(
            encode(&position),
            (1, NUM_PLANES, BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();

        let plain = net.forward_all(&planes, std::slice::from_ref(&legal)).unwrap();
        let looked = net
            .forward_with_lookahead(
                &planes,
                std::slice::from_ref(&legal),
                &[position.clone()],
                legal.len(),
            )
            .unwrap();
        let before = plain.policy.values.to_vec1::<f32>().unwrap();
        let after = looked.policy.values.to_vec1::<f32>().unwrap();

        let mut children = Vec::new();
        let mut child_positions = Vec::new();
        for mv in &moves {
            let child = position.clone().play(*mv).unwrap();
            children.extend_from_slice(&encode(&child));
            child_positions.push(child);
        }
        let children =
            Tensor::from_vec(children, (moves.len(), NUM_PLANES, BOARD_SQUARES), &Device::Cpu)
                .unwrap();
        let child_legals: Vec<Vec<MoveIndex>> = child_positions
            .iter()
            .map(|child| legal_moves(child).iter().map(|mv| move_index(*mv)).collect())
            .collect();
        let child_value = net
            .forward_all(&children, &child_legals)
            .unwrap()
            .value
            .to_vec1::<f32>()
            .unwrap();

        for (slot, value) in child_value.iter().enumerate() {
            let expected = -LOOKAHEAD_SCALE * value;
            let got = after[slot] - before[slot];
            assert!(
                (got - expected).abs() < 1e-5,
                "slot {slot}: forward moved the logit by {got}, the child value {value} asks for \
                 {expected}"
            );
        }

        // The ordering, which holds whatever the trunk's output sign happens to
        // be: the move whose child is worst for the mover - the largest child
        // value, since the child is scored for the opponent - changes by the
        // least of all the moves. The absolute sign of that change is the
        // child's, not the test's; the equality above is what pins the negation.
        let worst = child_value
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let dropped = after[worst] - before[worst];
        for (slot, _) in child_value.iter().enumerate() {
            assert!(
                after[slot] - before[slot] >= dropped,
                "slot {slot} fell further than the worst child, at {worst}"
            );
        }
        assert!(
            (dropped + LOOKAHEAD_SCALE * child_value[worst]).abs() < 1e-5,
            "the worst child's move moved by {dropped}, not minus its value"
        );
    }

    #[test]
    fn every_picked_child_is_the_position_after_its_move() {
        let net = tiny();
        let position = startpos();
        let legal: Vec<MoveIndex> = legal_moves(&position).iter().map(|mv| move_index(*mv)).collect();
        let moves = legal_moves(&position);
        let planes = Tensor::from_vec(
            encode(&position),
            (1, NUM_PLANES, BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();
        let policy = net.head.forward_legal(&net.encode(&planes).unwrap(), &[legal.clone()]).unwrap();

        let (picks, children) = net
            .candidates(&policy, std::slice::from_ref(&legal), &[position.clone()], 3)
            .unwrap();

        assert_eq!(picks.len(), 3, "three candidates were asked for");
        assert_eq!(children.len(), 3 * ENCODED_SIZE);
        for (n, pick) in picks.iter().enumerate() {
            let slot = *pick as usize - policy.offsets[0];
            let child = position.clone().play(moves[slot]).unwrap();
            assert_eq!(
                &children[n * ENCODED_SIZE..(n + 1) * ENCODED_SIZE],
                encode(&child).as_slice(),
                "candidate {n} is not the position after its move"
            );
        }
    }

    #[test]
    fn lookahead_moves_the_logits_and_keeps_the_offsets() {
        let net = tiny();
        let position = startpos();
        let legal: Vec<MoveIndex> = legal_moves(&position).iter().map(|mv| move_index(*mv)).collect();
        let planes = Tensor::from_vec(
            encode(&position),
            (1, NUM_PLANES, BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();

        let plain = net.forward_all(&planes, std::slice::from_ref(&legal)).unwrap();
        let looked = net
            .forward_with_lookahead(&planes, std::slice::from_ref(&legal), &[position], 4)
            .unwrap();

        assert_eq!(plain.policy.offsets, looked.policy.offsets);
        let before = plain.policy.values.to_vec1::<f32>().unwrap();
        let after = looked.policy.values.to_vec1::<f32>().unwrap();
        assert_eq!(before.len(), after.len());
        assert!(
            before.iter().zip(&after).any(|(a, b)| (a - b).abs() > 1e-6),
            "no logit moved, so the child values reached nothing"
        );
        // The value is the parent's, not the child's.
        let plain_value = plain.value.to_vec1::<f32>().unwrap();
        let looked_value = looked.value.to_vec1::<f32>().unwrap();
        assert_eq!(plain_value, looked_value);
    }

    #[test]
    fn a_config_without_the_key_loads_with_lookahead_off() {
        let text = "d_model = 16\nn_layers = 1\nn_heads = 2\nd_ff = 32\n";
        let config: ModelConfig = toml::from_str(text).unwrap();
        assert_eq!(config.lookahead, None, "a checkpoint from before lookahead");
        let text = format!("{text}lookahead = 8\n");
        let config: ModelConfig = toml::from_str(&text).unwrap();
        assert_eq!(config.lookahead, Some(8));
        config.validate().unwrap();
        let zero = format!("{text}").replace("lookahead = 8", "lookahead = 0");
        let config: ModelConfig = toml::from_str(&zero).unwrap();
        assert!(config.validate().is_err(), "zero candidates is refused");
    }
}
