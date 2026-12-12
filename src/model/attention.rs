//! Multi-head self-attention over the 64 square tokens.
//!
//! The board is a complete graph of 64 tokens, so attention needs no mask:
//! every square may look at every other square in both directions, which is
//! what a chess position requires (a bishop's reach is the attention pattern,
//! not a fixed neighbourhood).

use anyhow::{Result, bail};
use candle_core::{D, Device, Tensor, Var};
use candle_nn::ops::softmax;

use super::config::ModelConfig;
use super::dense::Dense;

/// One multi-head self-attention block.
#[derive(Debug)]
pub struct Attention {
    qkv: Dense,
    output: Dense,
    n_heads: usize,
    head_dim: usize,
    d_model: usize,
}

impl Attention {
    /// Creates the query/key/value projection and the output projection.
    pub fn new(config: &ModelConfig, device: &Device) -> Result<Self> {
        Ok(Self {
            qkv: Dense::new(config.d_model, 3 * config.d_model, device)?,
            output: Dense::new(config.d_model, config.d_model, device)?,
            n_heads: config.n_heads,
            head_dim: config.head_dim(),
            d_model: config.d_model,
        })
    }

    /// Maps `[batch, 64, d_model]` to the same shape, adding `pair_bias` — a
    /// `[1, 1, 64, 64]` direction-by-distance term — to every head's pair
    /// score when one is given.
    pub fn forward(&self, xs: &Tensor, pair_bias: Option<&Tensor>) -> Result<Tensor> {
        let (batch, tokens, d_model) = xs.dims3()?;
        if d_model != self.d_model {
            bail!("expected d_model {d_model} to be {}", self.d_model);
        }
        let (heads, head_dim) = (self.n_heads, self.head_dim);

        let qkv = self
            .qkv
            .forward(&xs.reshape((batch * tokens, d_model))?)?
            .reshape((batch, tokens, 3, heads, head_dim))?;
        let query = split_head(&qkv, 0)?;
        let key = split_head(&qkv, 1)?;
        let value = split_head(&qkv, 2)?;

        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = query
            .matmul(&key.transpose(2, 3)?.contiguous()?)?
            .affine(scale, 0.0)?;
        let scores = match pair_bias {
            Some(bias) => scores.broadcast_add(bias)?,
            None => scores,
        };
        let weights = softmax(&scores, D::Minus1)?;
        let context = weights
            .matmul(&value)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, tokens, d_model))?;
        Ok(self
            .output
            .forward(&context.reshape((batch * tokens, d_model))?)?
            .reshape((batch, tokens, d_model))?)
    }

    /// Appends the query/key/value and output parameters.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.qkv.named_vars(&format!("{prefix}.qkv"), out);
        self.output.named_vars(&format!("{prefix}.output"), out);
    }
}

/// `[batch, tokens, 3, heads, head_dim] -> [batch, heads, tokens, head_dim]`.
fn split_head(qkv: &Tensor, which: usize) -> Result<Tensor> {
    Ok(qkv
        .narrow(2, which, 1)?
        .squeeze(2)?
        .transpose(1, 2)?
        .contiguous()?)
}
