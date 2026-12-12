//! Pre-normalised transformer encoder layers.

use anyhow::Result;
use candle_core::{Device, Tensor, Var};

use super::attention::Attention;
use super::config::ModelConfig;
use super::dense::{Dense, RmsNorm};
use super::pair_bias;
use crate::encode::planes::BOARD_SQUARES;

/// `x + attention(norm(x))`, then `x + feed_forward(norm(x))`.
///
/// Pre-normalisation keeps the residual stream unscaled, so a deep stack adds
/// layers without amplifying the signal.
#[derive(Debug)]
pub struct Layer {
    norm_attention: RmsNorm,
    attention: Attention,
    norm_ff: RmsNorm,
    ff_in: Dense,
    ff_out: Dense,
}

impl Layer {
    /// Creates one encoder layer.
    pub fn new(config: &ModelConfig, device: &Device) -> Result<Self> {
        Ok(Self {
            norm_attention: RmsNorm::new(config.d_model, device)?,
            attention: Attention::new(config, device)?,
            norm_ff: RmsNorm::new(config.d_model, device)?,
            ff_in: Dense::new(config.d_model, config.d_ff, device)?,
            ff_out: Dense::new(config.d_ff, config.d_model, device)?,
        })
    }

    /// Maps `[batch, tokens, d_model]` to the same shape, with `pair_bias`
    /// added to the attention pair scores when one is given.
    pub fn forward(&self, xs: &Tensor, pair_bias: Option<&Tensor>) -> Result<Tensor> {
        let (batch, tokens, d_model) = xs.dims3()?;
        let attended = self
            .attention
            .forward(&self.norm_attention.forward(xs)?, pair_bias)?;
        let xs = xs.broadcast_add(&attended)?;

        let hidden = self.norm_ff.forward(&xs)?;
        let hidden = self
            .ff_in
            .forward(&hidden.reshape((batch * tokens, d_model))?)?
            .gelu()?;
        let hidden = self
            .ff_out
            .forward(&hidden)?
            .reshape((batch, tokens, d_model))?;
        Ok(xs.broadcast_add(&hidden)?)
    }

    /// Appends the layer's parameters.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.norm_attention
            .named_vars(&format!("{prefix}.norm_attention"), out);
        self.attention
            .named_vars(&format!("{prefix}.attention"), out);
        self.norm_ff.named_vars(&format!("{prefix}.norm_ff"), out);
        self.ff_in.named_vars(&format!("{prefix}.ff_in"), out);
        self.ff_out.named_vars(&format!("{prefix}.ff_out"), out);
    }
}

/// A stack of [`Layer`]s and the final normalisation.
#[derive(Debug)]
pub struct Encoder {
    layers: Vec<Layer>,
    norm_out: RmsNorm,
    /// Passes through the stack; the recorded architecture makes one.
    passes: usize,
    /// The direction-by-distance table every pass shares; absent when the
    /// variant has no pair-score term.
    pair_bias: Option<Var>,
    /// The table slot of every square pair: geometry, never a parameter.
    pair_bias_slots: Option<Tensor>,
}

impl Encoder {
    /// Creates `config.n_layers` layers.
    pub fn new(config: &ModelConfig, device: &Device) -> Result<Self> {
        let layers = (0..config.n_layers)
            .map(|_| Layer::new(config, device))
            .collect::<Result<Vec<_>>>()?;
        let (pair_bias, pair_bias_slots) = if config.variant.has_pair_bias() {
            (
                Some(pair_bias::zeros(device)?),
                Some(pair_bias::slot_tensor(device)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            layers,
            norm_out: RmsNorm::new(config.d_model, device)?,
            passes: config.variant.passes(),
            pair_bias,
            pair_bias_slots,
        })
    }

    /// Maps `[batch, tokens, d_model]` to the same shape.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let pair_bias = self.expanded_pair_bias()?;
        let mut xs = xs.clone();
        for _ in 0..self.passes {
            for layer in &self.layers {
                xs = layer.forward(&xs, pair_bias.as_ref())?;
            }
        }
        self.norm_out.forward(&xs)
    }

    /// The pair term for every square pair, `[1, 1, 64, 64]`, broadcast over
    /// heads and batch.
    fn expanded_pair_bias(&self) -> Result<Option<Tensor>> {
        let (Some(table), Some(slots)) = (&self.pair_bias, &self.pair_bias_slots) else {
            return Ok(None);
        };
        let picked = table.as_tensor().index_select(slots, 0)?;
        Ok(Some(picked.reshape((
            1,
            1,
            BOARD_SQUARES,
            BOARD_SQUARES,
        ))?))
    }

    /// Appends every layer's parameters, the pair-score table, then the final
    /// normalisation.
    pub fn named_vars(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        for (index, layer) in self.layers.iter().enumerate() {
            layer.named_vars(&format!("{prefix}.layers.{index}"), out);
        }
        if let Some(table) = &self.pair_bias {
            out.push((format!("{prefix}.pair_bias"), table.clone()));
        }
        self.norm_out.named_vars(&format!("{prefix}.norm_out"), out);
    }
}
