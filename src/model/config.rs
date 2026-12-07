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
