//! From square tokens to one logit per move index.
//!
//! A move's index is `(origin, destination, promotion)`, so the head scores an
//! ordered pair of squares and adds a promotion term:
//!
//! - the origin token is the query side, the destination token the key side,
//!   and their scaled dot product scores the plane of non-promotion moves;
//! - a small linear map of the origin token scores the four promotion pieces,
//!   added on top of the same pair score.
//!
//! The five resulting `[batch, 64, 64]` planes are flattened in index order,
//! giving `[batch, 20480]` logits. Illegal indices stay in the output and are
//! masked by the loss and by play; the model never has to learn which of the
//! 20480 combinations are legal.

use anyhow::{Result, bail};
use candle_core::{Device, Tensor, Var};

use crate::board::POLICY_SIZE;
use crate::encode::planes::BOARD_SQUARES;

use super::config::ModelConfig;
use super::dense::Dense;

/// Promotion planes besides the non-promotion plane.
const PROMOTION_ROLES: usize = 4;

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

    /// Maps `[batch, 64, d_model]` to `[batch, POLICY_SIZE]`.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, tokens, d_model) = xs.dims3()?;
        if tokens != BOARD_SQUARES || d_model != self.d_model {
            bail!(
                "expected tokens [{batch}, {BOARD_SQUARES}, {}], got {:?}",
                self.d_model,
                xs.dims()
            );
        }
        let flat = xs.reshape((batch * BOARD_SQUARES, d_model))?;
        let destinations =
            self.destination
                .forward(&flat)?
                .reshape((batch, BOARD_SQUARES, d_model))?;

        // [batch, origin, destination]
        let pairs = xs
            .matmul(&destinations.transpose(1, 2)?.contiguous()?)?
            .affine(1.0 / (d_model as f64).sqrt(), 0.0)?;

        // The promotion term depends only on the origin square: it is added to
        // every destination of that origin, and the mask removes the pairs that
        // are not promotions.
        let promotions =
            self.promotion
                .forward(&flat)?
                .reshape((batch, BOARD_SQUARES, PROMOTION_ROLES))?;
        let base = pairs.unsqueeze(3)?;
        let promoted = pairs
            .unsqueeze(3)?
            .broadcast_add(&promotions.unsqueeze(2)?)?;

        let all = Tensor::cat(&[base, promoted], 3)?;
        Ok(all.reshape((batch, POLICY_SIZE))?)
    }

    /// Appends the head's parameters.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.destination
            .named_vars(&format!("{prefix}.destination"), out);
        self.promotion
            .named_vars(&format!("{prefix}.promotion"), out);
    }
}
