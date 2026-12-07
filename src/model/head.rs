//! From square tokens to logits over moves.
//!
//! A move's index is `(origin, destination, promotion)`, so the head scores an
//! ordered pair of squares and adds a promotion term:
//!
//! - the origin token is the query side, the destination token the key side,
//!   and their scaled dot product scores the pair;
//! - a small linear map of the origin token scores the four promotion pieces,
//!   added on top of the same pair score.
//!
//! Two outputs are built from those scores. [`PolicyHead::forward_legal`]
//! gathers one value per legal move, in the order the position lists them: that
//! is what training and play read, and it holds `sum |L_n|` values for a batch
//! instead of `batch x 20480`. [`PolicyHead::forward`] expands all five planes
//! into the whole index space; it is the reference the gather is checked
//! against, and nothing in the training path uses it.

use anyhow::{Result, bail};
use candle_core::{Device, Tensor, Var};

use crate::board::MoveIndex;
use crate::board::POLICY_SIZE;
use crate::board::mv::PROMOTION_COUNT;
use crate::encode::planes::BOARD_SQUARES;

use super::config::ModelConfig;
use super::dense::Dense;

/// Promotion planes besides the non-promotion plane.
const PROMOTION_ROLES: usize = PROMOTION_COUNT - 1;

/// Concatenated legal logits.
///
/// Position `p` owns `values[offsets[p]..offsets[p + 1]]`, one value per move of
/// the move list it was built from, in that list's order.
#[derive(Debug)]
pub struct LegalLogits {
    /// One value per legal move of the batch, concatenated.
    pub values: Tensor,
    /// Slice starts, with the total at the end.
    pub offsets: Vec<usize>,
}

impl LegalLogits {
    /// Number of positions in the batch.
    pub fn positions(&self) -> usize {
        self.offsets.len() - 1
    }

    /// One position's slice.
    pub fn position(&self, position: usize) -> Result<Tensor> {
        let start = self.offsets[position];
        Ok(self
            .values
            .narrow(0, start, self.offsets[position + 1] - start)?)
    }
}

/// The policy head.
#[derive(Debug)]
pub struct PolicyHead {
    destination: Dense,
    promotion: Dense,
    d_model: usize,
}

impl PolicyHead {
    /// Creates the destination projection and the promotion map.
    pub fn new(config: &ModelConfig, device: &Device) -> Result<Self> {
        Ok(Self {
            destination: Dense::new(config.d_model, config.d_model, device)?,
            promotion: Dense::new(config.d_model, PROMOTION_ROLES, device)?,
            d_model: config.d_model,
        })
    }

    /// Maps `[batch, 64, d_model]` to `[batch, POLICY_SIZE]`: every index, legal
    /// or not.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, tokens, d_model) = xs.dims3()?;
        if tokens != BOARD_SQUARES || d_model != self.d_model {
            bail!(
                "expected tokens [{batch}, {BOARD_SQUARES}, {}], got {:?}",
                self.d_model,
                xs.dims()
            );
        }
        let pairs = self.pair_scores(xs)?;
        let promotions = self.promotion_deltas(xs)?;
        let base = pairs.unsqueeze(3)?;
        let promoted = base.broadcast_add(&promotions.unsqueeze(2)?)?;
        let all = Tensor::cat(&[base, promoted], 3)?;
        Ok(all.reshape((batch, POLICY_SIZE))?)
    }

    /// Maps `[batch, 64, d_model]` and one move list per position to the logits
    /// of exactly those moves.
    pub fn forward_legal(&self, xs: &Tensor, legal: &[Vec<MoveIndex>]) -> Result<LegalLogits> {
        let (batch, tokens, d_model) = xs.dims3()?;
        if tokens != BOARD_SQUARES || d_model != self.d_model {
            bail!(
                "expected tokens [{batch}, {BOARD_SQUARES}, {}], got {:?}",
                self.d_model,
                xs.dims()
            );
        }
        if legal.len() != batch {
            bail!("{} move lists for a batch of {batch}", legal.len());
        }

        let pairs = self.pair_scores(xs)?.flatten_all()?;
        let promotions = self.promotion_deltas(xs)?.flatten_all()?;
        let total: usize = legal.iter().map(Vec::len).sum();
        let mut offsets = vec![0];
        let mut pair_index = Vec::with_capacity(total);
        let mut promotion_index = Vec::with_capacity(total);
        // The promotion term is added for a real promotion and weighted out
        // otherwise, so one gather serves both: a zero weight carries a zero
        // gradient back to that promotion score.
        let mut promotion_keep = Vec::with_capacity(total);
        let mut running = 0;

        for (position, moves) in legal.iter().enumerate() {
            if moves.is_empty() {
                bail!("position {position} has no legal move");
            }
            for index in moves {
                let (from, to, promotion) = unpack(*index);
                pair_index.push(
                    (position * BOARD_SQUARES * BOARD_SQUARES + from * BOARD_SQUARES + to) as u32,
                );
                let (column, keep) = match promotion {
                    0 => (0, 0.0f32),
                    role => (role - 1, 1.0f32),
                };
                promotion_index.push(
                    (position * BOARD_SQUARES * PROMOTION_ROLES + from * PROMOTION_ROLES + column)
                        as u32,
                );
                promotion_keep.push(keep);
            }
            running += moves.len();
            offsets.push(running);
        }

        let device = xs.device();
        let pair_index = Tensor::from_vec(pair_index, (total,), device)?;
        let promotion_index = Tensor::from_vec(promotion_index, (total,), device)?;
        let promotion_keep = Tensor::from_vec(promotion_keep, (total,), device)?;
        let base = pairs.index_select(&pair_index, 0)?;
        let extra = promotions
            .index_select(&promotion_index, 0)?
            .broadcast_mul(&promotion_keep)?;
        Ok(LegalLogits {
            values: base.broadcast_add(&extra)?,
            offsets,
        })
    }

    /// `[batch, 64, 64]` scaled scores of every ordered square pair.
    fn pair_scores(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, tokens, d_model) = xs.dims3()?;
        let flat = xs.reshape((batch * tokens, d_model))?;
        let destinations = self
            .destination
            .forward(&flat)?
            .reshape((batch, tokens, d_model))?;
        Ok(xs
            .matmul(&destinations.transpose(1, 2)?.contiguous()?)?
            .affine(1.0 / (d_model as f64).sqrt(), 0.0)?)
    }

    /// `[batch, 64, 4]` promotion deltas, one per promotion role.
    fn promotion_deltas(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, tokens, d_model) = xs.dims3()?;
        Ok(self
            .promotion
            .forward(&xs.reshape((batch * tokens, d_model))?)?
            .reshape((batch, tokens, PROMOTION_ROLES))?)
    }

    /// Appends the head's parameters.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.destination
            .named_vars(&format!("{prefix}.destination"), out);
        self.promotion
            .named_vars(&format!("{prefix}.promotion"), out);
    }
}

/// `(origin, destination, promotion)` of a policy index.
fn unpack(index: MoveIndex) -> (usize, usize, usize) {
    let index = index as usize;
    let promotion = index % PROMOTION_COUNT;
    let pair = index / PROMOTION_COUNT;
    (pair / BOARD_SQUARES, pair % BOARD_SQUARES, promotion)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_inverts_the_index_layout() {
        for index in [0u16, 1, 4, 5, 3980, 20_479] {
            let (from, to, promotion) = unpack(index);
            let rebuilt = ((from * BOARD_SQUARES + to) * PROMOTION_COUNT + promotion) as u16;
            assert_eq!(rebuilt, index);
        }
        let (from, to, promotion) = unpack(3980); // e2e4
        assert_eq!((from, to, promotion), (12, 28, 0));
    }
}
