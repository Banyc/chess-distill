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
use candle_core::{DType, Device, Tensor};

use crate::board::MoveIndex;
use crate::board::Position;
use crate::board::mv::index as move_index;
use crate::board::position::legal_moves;
use crate::encode::encode;
use crate::encode::planes::BOARD_SQUARES;
use shakmaty::Position as _;

use super::Output;
use super::PolicyNet;
use super::head::LegalLogits;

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

        let (picks, child_planes, child_positions) =
            self.candidates(&policy, legal, positions, candidates)?;
        let count = picks.len();
        let device = planes.device();
        let children = Tensor::from_vec(
            child_planes,
            (count, self.encoding.planes(), BOARD_SQUARES),
            device,
        )
        .context("child planes")?;
        let child_legal: Vec<Vec<MoveIndex>> = child_positions
            .iter()
            .map(|child| {
                legal_moves(child)
                    .iter()
                    .map(|mv| move_index(*mv))
                    .collect()
            })
            .collect();
        // A finished child has no policy to read and no reply to weigh: the game
        // is over, so at two plies its value is a fact of the rules, not a trunk
        // estimate. At one ply the rule stays "minus the child's value" for
        // every child, finished or not — that is the arithmetic the depth-1 arms
        // in docs/runs/ were trained with, and it has to reproduce.
        let deep = self.config.plies > 1;
        let live: Vec<usize> = (0..count)
            .filter(|child| !deep || !child_legal[*child].is_empty())
            .collect();
        let mut score = Tensor::zeros((count,), DType::F32, device)?;
        if !live.is_empty() {
            let index = Tensor::from_vec(
                live.iter().map(|child| *child as u32).collect::<Vec<u32>>(),
                (live.len(),),
                device,
            )?;
            let live_planes = children.index_select(&index, 0)?.contiguous()?;
            let live_legal: Vec<Vec<MoveIndex>> = live
                .iter()
                .map(|child| child_legal[*child].clone())
                .collect();
            let live_positions: Vec<Position> = live
                .iter()
                .map(|child| child_positions[*child].clone())
                .collect();
            // The child is scored for the opponent, so its score is negated to
            // become this move's score for the side to move. One ply leaves the
            // child's own value there; two leave the best of its replies.
            let live_scores = self.node_scores(
                &live_planes,
                &live_legal,
                &live_positions,
                self.config.plies - 1,
                candidates,
                device,
            )?;
            score = score.index_add(&index, &live_scores, 0)?;
        }
        let score = if deep {
            let terminal: Vec<f32> = (0..count)
                .map(|child| {
                    if child_legal[child].is_empty() {
                        if child_positions[child].checkers().is_empty() {
                            0.0
                        } else {
                            -1.0
                        }
                    } else {
                        0.0
                    }
                })
                .collect();
            score.add(&Tensor::from_vec(terminal, (count,), device)?)?
        } else {
            score
        };
        let gain = score.neg()?.affine(LOOKAHEAD_SCALE as f64, 0.0)?;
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
    /// the child planes back to back, and the children themselves.
    fn candidates(
        &self,
        policy: &LegalLogits,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        candidates: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<Position>)> {
        let mut picks = Vec::new();
        let mut planes = Vec::new();
        let mut children = Vec::new();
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
                let encoded = encode(&child, self.encoding);
                debug_assert_eq!(encoded.len(), self.encoding.encoded_size());
                planes.extend_from_slice(&encoded);
                children.push(child);
                picks.push((policy.offsets[row] + slot) as u32);
            }
        }
        Ok((picks, planes, children))
    }

    /// The children of every node, laid out `[nodes × candidates]` with the
    /// short rows padded by repeating their last real child, plus a mask that is
    /// 1 for a real child and 0 for a padding row.
    ///
    /// The padding exists so a node's children can be reduced with one `min`
    /// over a rectangular tensor; the mask hides the repeats from that `min`.
    fn children_of(
        &self,
        policy: &LegalLogits,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        candidates: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut planes =
            Vec::with_capacity(positions.len() * candidates * self.encoding.encoded_size());
        let mut mask = Vec::with_capacity(positions.len() * candidates);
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
            let mut real = 0usize;
            let mut last = Vec::new();
            for picked in order.into_iter().take(candidates) {
                let mv = *moves
                    .get(picked)
                    .with_context(|| format!("row {row} has no move at slot {picked}"))?;
                if move_index(mv) != legal[row][picked] {
                    bail!(
                        "row {row} slot {picked}: the move list indexes {}, the legal list {}",
                        move_index(mv),
                        legal[row][picked]
                    );
                }
                let child = position
                    .clone()
                    .play(mv)
                    .map_err(|error| anyhow!("row {row} slot {picked} does not play: {error}"))?;
                last = encode(&child, self.encoding);
                planes.extend_from_slice(&last);
                real += 1;
            }
            if real == 0 {
                bail!("row {row} has no legal move to look ahead from");
            }
            for _ in real..candidates {
                planes.extend_from_slice(&last);
            }
            for slot in 0..candidates {
                mask.push(if slot < real { 1.0 } else { 0.0 });
            }
        }
        Ok((planes, mask))
    }

    /// Each node's score for its own side to move, `plies` deep.
    ///
    /// Zero plies is the trunk's value. One ply is the best of the node's
    /// children by the negamax rule, `-min` of their scores, which is the same
    /// rule the root applies to a move.
    fn node_scores(
        &self,
        planes: &Tensor,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        plies: usize,
        candidates: usize,
        device: &Device,
    ) -> Result<Tensor> {
        if plies == 0 {
            return self.value.forward(&self.encode(planes)?);
        }
        if plies > 1 {
            bail!(
                "lookahead is implemented one or two plies deep, not {}",
                plies + 1
            );
        }
        let x = self.encode(planes)?;
        let policy = self.head.forward_legal(&x, legal)?;
        let (grand_planes, mask) = self.children_of(&policy, legal, positions, candidates)?;
        let rows = positions.len();
        let total = rows * candidates;
        let grand = Tensor::from_vec(
            grand_planes,
            (total, self.encoding.planes(), BOARD_SQUARES),
            device,
        )
        .context("grandchild planes")?;
        let values = self.value.forward(&self.encode(&grand)?)?;
        let mask = Tensor::from_vec(mask, (total,), device)?;
        let keep = mask.affine(-1.0, 1.0)?;
        let big = values.affine(0.0, PADDING)?;
        let padded = values.mul(&mask)?.add(&big.mul(&keep)?)?;
        Ok(padded.reshape((rows, candidates))?.min(1)?.neg()?)
    }
}

/// `logit + LOOKAHEAD_SCALE * value`, the fold the lookahead applies, as a
/// scalar so the direction can be tested without a network.
pub fn boosted(logit: f32, child_value_for_mover: f32) -> f32 {
    logit + LOOKAHEAD_SCALE * child_value_for_mover
}

/// A value a padding row is lifted to, so the `min` over a node's children
/// never selects it.
const PADDING: f64 = 1.0e9;

/// The negamax combination: a node's score is the best of its children's
/// negated scores, which is minus the smallest of them.
pub fn best_of(child_scores: &[f32]) -> f32 {
    -child_scores
        .iter()
        .fold(f32::INFINITY, |low, score| low.min(*score))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::mv::index as move_index;
    use crate::board::position::{from_fen, legal_moves, startpos};
    use crate::encode::planes::Encoding;
    use crate::model::{ModelConfig, ModelVariant};
    use candle_core::Device;

    fn tiny() -> PolicyNet {
        PolicyNet::new(
            ModelConfig {
                d_model: 16,
                n_layers: 1,
                n_heads: 2,
                d_ff: 32,
                lookahead: Some(2),
                plies: 1,
                variant: ModelVariant::Plain,
                encoding: None,
                planes: None,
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
        assert!(
            (boosted(1.0, 0.0) - 1.0).abs() < 1e-6,
            "a level child changes nothing"
        );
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
            encode(&position, Encoding::Facts),
            (1, Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();

        let plain = net
            .forward_all(&planes, std::slice::from_ref(&legal))
            .unwrap();
        let looked = net
            .forward_with_lookahead(
                &planes,
                std::slice::from_ref(&legal),
                std::slice::from_ref(&position),
                legal.len(),
            )
            .unwrap();
        let before = plain.policy.values.to_vec1::<f32>().unwrap();
        let after = looked.policy.values.to_vec1::<f32>().unwrap();

        let mut children = Vec::new();
        let mut child_positions = Vec::new();
        for mv in &moves {
            let child = position.clone().play(*mv).unwrap();
            children.extend_from_slice(&encode(&child, Encoding::Facts));
            child_positions.push(child);
        }
        let children = Tensor::from_vec(
            children,
            (moves.len(), Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();
        let child_legals: Vec<Vec<MoveIndex>> = child_positions
            .iter()
            .map(|child| {
                legal_moves(child)
                    .iter()
                    .map(|mv| move_index(*mv))
                    .collect()
            })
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
        let legal: Vec<MoveIndex> = legal_moves(&position)
            .iter()
            .map(|mv| move_index(*mv))
            .collect();
        let moves = legal_moves(&position);
        let planes = Tensor::from_vec(
            encode(&position, Encoding::Facts),
            (1, Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();
        let policy = net
            .head
            .forward_legal(&net.encode(&planes).unwrap(), std::slice::from_ref(&legal))
            .unwrap();

        let (picks, children, child_positions) = net
            .candidates(
                &policy,
                std::slice::from_ref(&legal),
                std::slice::from_ref(&position),
                3,
            )
            .unwrap();

        assert_eq!(picks.len(), 3, "three candidates were asked for");
        assert_eq!(children.len(), 3 * Encoding::Facts.encoded_size());
        assert_eq!(child_positions.len(), 3);
        for (n, pick) in picks.iter().enumerate() {
            let slot = *pick as usize - policy.offsets[0];
            let child = position.clone().play(moves[slot]).unwrap();
            assert_eq!(
                &children
                    [n * Encoding::Facts.encoded_size()..(n + 1) * Encoding::Facts.encoded_size()],
                encode(&child, Encoding::Facts).as_slice(),
                "candidate {n} is not the position after its move"
            );
        }
    }

    #[test]
    fn lookahead_moves_the_logits_and_keeps_the_offsets() {
        let net = tiny();
        let position = startpos();
        let legal: Vec<MoveIndex> = legal_moves(&position)
            .iter()
            .map(|mv| move_index(*mv))
            .collect();
        let planes = Tensor::from_vec(
            encode(&position, Encoding::Facts),
            (1, Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();

        let plain = net
            .forward_all(&planes, std::slice::from_ref(&legal))
            .unwrap();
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
    fn best_of_is_the_opponents_best_reply() {
        // A node's score is the best of its children's negated scores, i.e.
        // minus the smallest of them: the opponent picks the child that is
        // worst for us.
        assert!((best_of(&[0.5, -0.2]) - 0.2).abs() < 1e-6);
        assert!((best_of(&[-1.0]) - 1.0).abs() < 1e-6);
        assert!((best_of(&[0.3, 0.3]) + 0.3).abs() < 1e-6, "a tie is a tie");
    }

    #[test]
    fn two_plies_take_the_opponents_best_reply() {
        // With every legal move a candidate at both levels, a move's logit must
        // move by SCALE * min over its grandchildren's values: two plies is
        // `-best_of(children)`, and with all of them present the padding never
        // enters.
        let net = PolicyNet::new(
            ModelConfig {
                d_model: 16,
                n_layers: 1,
                n_heads: 2,
                d_ff: 32,
                lookahead: Some(64),
                plies: 2,
                variant: ModelVariant::Plain,
                encoding: None,
                planes: None,
            },
            &Device::Cpu,
        )
        .unwrap();
        let position = startpos();
        let moves = legal_moves(&position);
        let legal: Vec<MoveIndex> = moves.iter().map(|mv| move_index(*mv)).collect();
        let planes = Tensor::from_vec(
            encode(&position, Encoding::Facts),
            (1, Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();

        let plain = net
            .forward_all(&planes, std::slice::from_ref(&legal))
            .unwrap();
        let looked = net
            .forward_with_lookahead(
                &planes,
                std::slice::from_ref(&legal),
                std::slice::from_ref(&position),
                64,
            )
            .unwrap();
        let before = plain.policy.values.to_vec1::<f32>().unwrap();
        let after = looked.policy.values.to_vec1::<f32>().unwrap();

        // Brute force: every grandchild of every child, valued by the trunk.
        let mut grandchildren = Vec::new();
        let mut spans = Vec::new();
        for mv in &moves {
            let child = position.clone().play(*mv).unwrap();
            let replies = legal_moves(&child);
            spans.push((grandchildren.len(), replies.len()));
            for reply in &replies {
                grandchildren.push(child.clone().play(*reply).unwrap());
            }
        }
        let flat: Vec<f32> = grandchildren
            .iter()
            .flat_map(|pos| encode(pos, Encoding::Facts))
            .collect();
        let count = grandchildren.len();
        let flat = Tensor::from_vec(
            flat,
            (count, Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();
        let replies: Vec<Vec<MoveIndex>> = grandchildren
            .iter()
            .map(|g| legal_moves(g).iter().map(|mv| move_index(*mv)).collect())
            .collect();
        let values = net
            .forward_all(&flat, &replies)
            .unwrap()
            .value
            .to_vec1::<f32>()
            .unwrap();

        for (slot, (start, len)) in spans.iter().enumerate() {
            let worst = values[*start..start + len]
                .iter()
                .fold(f32::INFINITY, |low, v| low.min(*v));
            let expected = LOOKAHEAD_SCALE * worst;
            let got = after[slot] - before[slot];
            assert!(
                (got - expected).abs() < 2e-5,
                "move {slot}: forward moved by {got}, the opponent's best reply asks for {expected}"
            );
        }
    }

    #[test]
    fn a_mating_move_gets_the_terminal_value_not_an_estimate() {
        // Ra8# from a1: the child has no legal move and is in check, so its value
        // is -1 for the child's side and this move's gain must be +SCALE. That
        // path never reaches the trunk, which is what keeps a finished game from
        // asking the policy head for a move list it does not have.
        let net = PolicyNet::new(
            ModelConfig {
                d_model: 16,
                n_layers: 1,
                n_heads: 2,
                d_ff: 32,
                lookahead: Some(64),
                plies: 2,
                variant: ModelVariant::Plain,
                encoding: None,
                planes: None,
            },
            &Device::Cpu,
        )
        .unwrap();
        let position = from_fen("7k/5ppp/8/8/8/8/8/R6K w - - 0 1").unwrap();
        let moves = legal_moves(&position);
        let legal: Vec<MoveIndex> = moves.iter().map(|mv| move_index(*mv)).collect();
        let mate = moves
            .iter()
            .position(|mv| legal_moves(&position.clone().play(*mv).unwrap()).is_empty())
            .expect("the position has a mate in one");
        let planes = Tensor::from_vec(
            encode(&position, Encoding::Facts),
            (1, Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();

        let plain = net
            .forward_all(&planes, std::slice::from_ref(&legal))
            .unwrap();
        let looked = net
            .forward_with_lookahead(&planes, std::slice::from_ref(&legal), &[position], 64)
            .unwrap();
        let before = plain.policy.values.to_vec1::<f32>().unwrap();
        let after = looked.policy.values.to_vec1::<f32>().unwrap();

        let mating = after[mate] - before[mate];
        assert!(
            (mating - LOOKAHEAD_SCALE).abs() < 1e-4,
            "mate in one gained {mating}, not {LOOKAHEAD_SCALE}"
        );
        for slot in 0..before.len() {
            assert!(
                after[slot] - before[slot] <= mating + 1e-4,
                "slot {slot} gained more than the mate"
            );
        }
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
        let zero = text.replace("lookahead = 8", "lookahead = 0");
        let config: ModelConfig = toml::from_str(&zero).unwrap();
        assert!(config.validate().is_err(), "zero candidates is refused");
    }
}

impl PolicyNet {
    /// The policy the model's own one-ply search would prefer, as a target.
    ///
    /// `softmax(logit + LOOKAHEAD_SCALE * (-v(child)))` over the legal moves,
    /// with the logits and the child values taken as constants. The search runs
    /// once per batch to build a target and the plain forward pass is trained
    /// against it, so nothing at inference needs the search — the shape that
    /// failed was the opposite, with the search inside the forward.
    pub fn searched_target(
        &self,
        planes: &Tensor,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        candidates: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if candidates == 0 {
            bail!("distillation needs at least one candidate, not zero");
        }
        let batch = planes.dims()[0];
        if positions.len() != batch || legal.len() != batch {
            bail!(
                "distillation needs one position and one move list per row: {batch} rows, \
                 {} positions, {} move lists",
                positions.len(),
                legal.len()
            );
        }
        let device = planes.device();
        let xs = self.encode(planes)?;
        let policy = self.head.forward_legal(&xs, legal)?;

        // The children of every row's top candidates, valued in one forward.
        let mut child_planes: Vec<f32> = Vec::new();
        let mut picks: Vec<Vec<(usize, usize)>> = Vec::with_capacity(batch);
        for (row, position) in positions.iter().enumerate() {
            let prior = policy.position(row)?.to_vec1::<f32>()?;
            let moves = legal_moves(position);
            let mut order: Vec<usize> = (0..prior.len()).collect();
            order.sort_by(|a, b| prior[*b].total_cmp(&prior[*a]));
            let mut row_picks = Vec::new();
            for slot in order.into_iter().take(candidates) {
                let mv = *moves
                    .get(slot)
                    .with_context(|| format!("row {row} has no move at slot {slot}"))?;
                let child = position
                    .clone()
                    .play(mv)
                    .map_err(|error| anyhow!("row {row} slot {slot} does not play: {error}"))?;
                child_planes.extend_from_slice(&encode(&child, self.encoding));
                row_picks.push((slot, child_planes.len() / self.encoding.encoded_size() - 1));
            }
            picks.push(row_picks);
        }
        let count = child_planes.len() / self.encoding.encoded_size();
        let children = Tensor::from_vec(
            child_planes,
            (count, self.encoding.planes(), BOARD_SQUARES),
            device,
        )
        .context("child planes")?;
        let values = self
            .value
            .forward(&self.encode(&children)?)?
            .to_vec1::<f32>()?;

        let mut targets = Vec::with_capacity(batch);
        for (row, row_picks) in picks.iter().enumerate() {
            let mut logits = policy.position(row)?.to_vec1::<f32>()?;
            for (slot, child) in row_picks {
                // The child is scored for the opponent, so its value is negated.
                logits[*slot] += LOOKAHEAD_SCALE * -values[*child];
            }
            targets.push(softmax_host(&logits));
        }
        Ok(targets)
    }
}

/// `softmax` over a slice of logits, in host arithmetic.
pub(crate) fn softmax_host(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = values.iter().map(|value| (value - max).exp()).collect();
    let total: f32 = exp.iter().sum();
    exp.iter().map(|value| value / total).collect()
}

#[cfg(test)]
mod distil_tests {
    use super::*;
    use crate::board::mv::index as move_index;
    use crate::board::position::{legal_moves, startpos};
    use crate::encode::planes::Encoding;
    use crate::model::{ModelConfig, ModelVariant};
    use candle_core::Device;

    #[test]
    fn the_searched_target_is_a_distribution_that_moves_away_from_the_prior() {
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
        let position = startpos();
        let legal: Vec<MoveIndex> = legal_moves(&position)
            .iter()
            .map(|mv| move_index(*mv))
            .collect();
        let planes = Tensor::from_vec(
            encode(&position, Encoding::Facts),
            (1, Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();

        let prior = net
            .forward_all(&planes, std::slice::from_ref(&legal))
            .unwrap()
            .policy
            .position(0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let target = net
            .searched_target(&planes, std::slice::from_ref(&legal), &[position], 4)
            .unwrap();

        assert_eq!(target.len(), 1);
        assert_eq!(target[0].len(), legal.len());
        let total: f32 = target[0].iter().sum();
        assert!((total - 1.0).abs() < 1e-4, "the target sums to {total}");
        let moved: f32 = target[0]
            .iter()
            .zip(&prior)
            .map(|(target, prior)| (target - prior).abs())
            .sum();
        assert!(
            moved > 1e-4,
            "the target is the prior: nothing was searched"
        );
    }
}
