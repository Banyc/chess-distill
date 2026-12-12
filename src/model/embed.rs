//! From planes to one token per square.

use anyhow::{Result, bail};
use candle_core::{Device, Tensor, Var};

use crate::encode::planes::{BOARD_SQUARES, Encoding};

use super::config::ModelConfig;
use super::dense::Dense;
use super::position::square_encoding;

/// Projects the planes of each square to `d_model` and adds the square's fixed
/// 2-D encoding.
///
/// The encoding is geometry, not a parameter: [`square_encoding`] builds it from
/// the file and the rank, so a checkpoint holds no position table.
#[derive(Debug)]
pub struct Embedding {
    projection: Dense,
    position: Tensor,
    d_model: usize,
    planes: usize,
}

impl Embedding {
    /// Creates the projection and the 64 square encodings.
    pub fn new(config: &ModelConfig, encoding: Encoding, device: &Device) -> Result<Self> {
        Ok(Self {
            projection: Dense::new(encoding.planes(), config.d_model, device)?,
            position: Tensor::from_vec(
                square_encoding(config.d_model),
                (BOARD_SQUARES, config.d_model),
                device,
            )?,
            d_model: config.d_model,
            planes: encoding.planes(),
        })
    }

    /// Maps `[batch, planes, 64]` to `[batch, 64, d_model]`.
    pub fn forward(&self, planes: &Tensor) -> Result<Tensor> {
        let (batch, plane_count, squares) = planes.dims3()?;
        if plane_count != self.planes || squares != BOARD_SQUARES {
            bail!(
                "expected planes [{batch}, {}, {BOARD_SQUARES}], got {:?}",
                self.planes,
                planes.dims()
            );
        }
        let xs = planes
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch * BOARD_SQUARES, self.planes))?;
        let xs = self
            .projection
            .forward(&xs)?
            .reshape((batch, BOARD_SQUARES, self.d_model))?;
        Ok(xs.broadcast_add(&self.position)?)
    }

    /// Appends the projection's parameters.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.projection
            .named_vars(&format!("{prefix}.projection"), out);
    }
}
