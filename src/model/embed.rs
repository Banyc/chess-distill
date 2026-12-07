//! From planes to one token per square.

use anyhow::{Result, bail};
use candle_core::{Device, Tensor, Var};

use crate::encode::planes::{BOARD_SQUARES, NUM_PLANES};

use super::config::ModelConfig;
use super::dense::Dense;

/// Projects the planes of each square to `d_model` and adds a learned
/// per-square position vector.
#[derive(Debug)]
pub struct Embedding {
    projection: Dense,
    position: Var,
    d_model: usize,
}

impl Embedding {
    /// Creates the projection and the 64 position vectors.
    pub fn new(config: &ModelConfig, device: &Device) -> Result<Self> {
        Ok(Self {
            projection: Dense::new(NUM_PLANES, config.d_model, device)?,
            position: Var::randn(0f32, 0.02, (BOARD_SQUARES, config.d_model), device)?,
            d_model: config.d_model,
        })
    }

    /// Maps `[batch, NUM_PLANES, 64]` to `[batch, 64, d_model]`.
    pub fn forward(&self, planes: &Tensor) -> Result<Tensor> {
        let (batch, plane_count, squares) = planes.dims3()?;
        if plane_count != NUM_PLANES || squares != BOARD_SQUARES {
            bail!(
                "expected planes [{batch}, {NUM_PLANES}, {BOARD_SQUARES}], got {:?}",
                planes.dims()
            );
        }
        let xs = planes
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch * BOARD_SQUARES, NUM_PLANES))?;
        let xs = self
            .projection
            .forward(&xs)?
            .reshape((batch, BOARD_SQUARES, self.d_model))?;
        Ok(xs.broadcast_add(self.position.as_tensor())?)
    }

    /// Appends the projection and position parameters.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.projection
            .named_vars(&format!("{prefix}.projection"), out);
        out.push((format!("{prefix}.position"), self.position.clone()));
    }
}
