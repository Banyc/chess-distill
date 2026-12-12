//! Network shape.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::encode::planes::{ALL_PLANES, Encoding};

/// Which attention architecture the weights were built for.
///
/// The variant belongs to the shape rather than to the run: a checkpoint
/// writes it into its `model.toml`, so eval, play and match build the graph
/// the file records instead of guessing one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelVariant {
    /// No pair-score term, one pass through the layer stack.
    Plain,
    /// Plain attention plus a learned direction-by-distance term on the pair
    /// score.
    Bias,
    /// The layer stack run twice with the same parameters.
    Loop,
}

impl ModelVariant {
    /// Every variant, so the names and the parser cannot drift.
    pub const ALL: [Self; 3] = [Self::Plain, Self::Bias, Self::Loop];

    /// The variant a `model.toml` that omits the key describes.
    pub const fn plain() -> Self {
        Self::Plain
    }

    /// The name `--model` spells, and the name `model.toml` stores.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Bias => "bias",
            Self::Loop => "loop",
        }
    }

    /// Reads the name `--model` spells.
    pub fn named(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|variant| variant.name() == name)
            .with_context(|| {
                format!(
                    "unknown model variant `{name}`: expected one of {:?}",
                    Self::ALL.map(Self::name)
                )
            })
    }

    /// Passes through the layer stack; the recorded architecture makes one.
    pub const fn passes(self) -> usize {
        match self {
            Self::Loop => 2,
            Self::Plain | Self::Bias => 1,
        }
    }

    /// Whether attention adds the direction-by-distance table.
    pub const fn has_pair_bias(self) -> bool {
        matches!(self, Self::Bias)
    }
}

impl std::fmt::Display for ModelVariant {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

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
    /// Attention architecture. Omitted means the recorded architecture, so a
    /// `model.toml` written before the key behaves as it did.
    #[serde(default = "ModelVariant::plain")]
    pub variant: ModelVariant,
    /// Input planes the weights were built for. Omitted means the file predates
    /// the key: a loader then reads the encoding off the embedding's width, so a
    /// checkpoint names its own planes either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<Encoding>,
    /// Planes to feed the network, as a bitmask over the encoding; absent means
    /// all of them.
    ///
    /// It changes the input, not the shape: a masked plane is multiplied by
    /// zero, so a checkpoint without the key behaves as it always did, and an
    /// arm that tests a subset stays comparable with the arms that use all 34.
    #[serde(default)]
    pub planes: Option<u64>,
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
        if let Some(0) = self.lookahead {
            bail!("lookahead must score at least one candidate, not zero");
        }
        if !(1..=2).contains(&self.plies) {
            bail!("plies must be 1 or 2, not {}", self.plies);
        }
        if let Some(mask) = self.planes {
            if mask == 0 {
                bail!("planes masks every plane out; omit the key to keep all of them");
            }
            let known = (1u64 << ALL_PLANES) - 1;
            if mask & !known != 0 {
                bail!("planes has bits above plane {}: {mask:#x}", ALL_PLANES - 1);
            }
        }
        Ok(())
    }

    /// Width of one attention head.
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// The encoding a fresh model builds.
    ///
    /// A config file that predates the key gets the encoding HEAD writes, which
    /// is what every run since the fork was trained with; a file that names one
    /// gets that one.
    pub fn buildable_encoding(&self) -> Encoding {
        self.encoding.unwrap_or(Encoding::Facts)
    }

    /// Fills in the encoding the weights carry when the file predates the key,
    /// and refuses a file that disagrees with its own weights.
    pub fn resolve_encoding(&mut self, recorded: Encoding) -> Result<()> {
        match self.encoding {
            None => {
                self.encoding = Some(recorded);
                Ok(())
            }
            Some(named) if named == recorded => Ok(()),
            Some(named) => bail!(
                "the model config records encoding `{named}` but the weights carry `{recorded}`"
            ),
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> ModelConfig {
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
        }
    }

    #[test]
    fn a_config_without_the_key_is_plain() {
        let text = "d_model = 16\nn_layers = 1\nn_heads = 2\nd_ff = 32\n";
        let config: ModelConfig = toml::from_str(text).unwrap();
        assert_eq!(config.variant, ModelVariant::Plain);
    }

    #[test]
    fn every_variant_round_trips_under_its_own_name() {
        for variant in ModelVariant::ALL {
            let mut config = shape();
            config.variant = variant;
            let text = toml::to_string(&config).unwrap();
            assert!(
                text.contains(&format!("variant = \"{}\"", variant.name())),
                "{text}"
            );
            let back: ModelConfig = toml::from_str(&text).unwrap();
            assert_eq!(back.variant, variant);
            assert_eq!(ModelVariant::named(variant.name()).unwrap(), variant);
        }
    }

    #[test]
    fn names_are_exact_and_a_refusal_lists_the_variants() {
        for wrong in ["", "Bias", "plain "] {
            let error = ModelVariant::named(wrong).unwrap_err().to_string();
            for variant in ModelVariant::ALL {
                assert!(error.contains(variant.name()), "{error}");
            }
        }
    }

    #[test]
    fn only_the_loop_makes_a_second_pass() {
        assert_eq!(ModelVariant::Loop.passes(), 2);
        for variant in [ModelVariant::Plain, ModelVariant::Bias] {
            assert_eq!(variant.passes(), 1);
        }
        assert!(ModelVariant::Bias.has_pair_bias());
        assert!(!ModelVariant::Plain.has_pair_bias());
    }

    const BASE: &str = "d_model = 16\nn_layers = 1\nn_heads = 2\nd_ff = 32\n";

    #[test]
    fn a_config_without_the_planes_key_keeps_all_of_them() {
        let config: ModelConfig = toml::from_str(BASE).unwrap();
        assert_eq!(config.planes, None, "a checkpoint from before the key");
        config.validate().unwrap();
    }

    #[test]
    fn a_plane_mask_must_keep_something_and_known_planes_only() {
        let zero: ModelConfig = toml::from_str(&format!("{BASE}planes = 0\n")).unwrap();
        assert!(zero.validate().is_err(), "masking every plane is refused");

        let above = format!("{BASE}planes = {}\n", 1u64 << ALL_PLANES);
        let config: ModelConfig = toml::from_str(&above).unwrap();
        assert!(
            config.validate().is_err(),
            "a bit above the encoding is refused"
        );

        let kept = (1u64 << 26) - 1;
        let config: ModelConfig = toml::from_str(&format!("{BASE}planes = {kept}\n")).unwrap();
        config.validate().unwrap();
        assert_eq!(config.planes, Some(kept));
    }
}
