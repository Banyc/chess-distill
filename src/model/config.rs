//! Network shape.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

/// The transformer's dimensions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// Width of a square's token.
    pub d_model: usize,
    /// Number of encoder layers.
    pub n_layers: usize,
    /// Attention heads per layer; `d_model` must be divisible by it.
    pub n_heads: usize,
    /// Hidden width of each layer's feed-forward network.
    pub d_ff: usize,
    /// Candidates to rescore with one ply of lookahead; absent means off.
    ///
    /// A candidate's score is the value of the position it leads to, from the
    /// same trunk, so lookahead adds no parameters. It belongs to the shape
    /// rather than to the run: a checkpoint trained with lookahead is scored
    /// and played with it, which is why it lives here and not in the train
    /// config.
    #[serde(default)]
    pub lookahead: Option<usize>,
    /// Plies the lookahead searches. 1 scores a move by the value of the child
    /// it leads to; 2 scores it by the best of the opponent's replies, the same
    /// weights at every level.
    ///
    /// Absent means 1, so a checkpoint written before this key behaves as it
    /// did. It belongs to the shape for the same reason `lookahead` does.
    #[serde(default = "one_ply")]
    pub plies: usize,
}

fn one_ply() -> usize {
    1
}

impl ModelConfig {
    /// Rejects a shape the layers cannot build.
    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0 || self.n_layers == 0 || self.n_heads == 0 || self.d_ff == 0 {
            bail!("every dimension must be positive: {self:?}");
        }
        if self.n_heads > self.d_model || !self.d_model.is_multiple_of(self.n_heads) {
            bail!(
                "d_model ({}) must be a positive multiple of n_heads ({})",
                self.d_model,
                self.n_heads
            );
        }
        if let Some(candidates) = self.lookahead {
            if candidates == 0 {
                bail!("lookahead must score at least one candidate, not zero");
            }
        }
        if !(1..=2).contains(&self.plies) {
            bail!("plies must be 1 or 2, not {}", self.plies);
        }
        Ok(())
    }

    /// Width of one attention head.
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Reads a TOML file.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading model config `{}`", path.display()))?;
        let config: Self = toml::from_str(&text)
            .with_context(|| format!("parsing model config `{}`", path.display()))?;
        config.validate()?;
        Ok(config)
    }

    /// Writes a TOML file.
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = toml::to_string(self).context("serializing model config")?;
        std::fs::write(path, text)
            .with_context(|| format!("writing model config `{}`", path.display()))
    }
}
