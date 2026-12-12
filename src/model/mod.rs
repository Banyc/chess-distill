//! The policy network: a transformer encoder over the 64 squares.

mod attention;
mod config;
mod dense;
mod embed;
mod encoder;
mod head;
pub mod lookahead;
pub mod merge;
pub(crate) mod pair_bias;
pub mod position;
mod value;

pub use config::{ModelConfig, ModelVariant};
pub use head::LegalLogits;
pub use position::square_encoding;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{Device, Tensor, Var, safetensors};

use crate::board::MoveIndex;
use crate::encode::planes::Encoding;

use embed::Embedding;
use encoder::Encoder;
use head::PolicyHead;
use value::ValueHead;

/// Name of the configuration file inside a checkpoint directory.
pub const CONFIG_FILE: &str = "model.toml";
/// Name of the weights file inside a checkpoint directory.
pub const WEIGHTS_FILE: &str = "model.safetensors";

/// The encoding a checkpoint's weights carry, read off the embedding's width.
///
/// The weights are what a graph has to match, so this is the answer even when
/// the `model.toml` beside them predates the key.
pub fn weights_encoding(dir: &Path) -> Result<Encoding> {
    let config = ModelConfig::load(&dir.join(CONFIG_FILE))?;
    if let Some(named) = config.encoding {
        return Ok(named);
    }
    let path = dir.join(WEIGHTS_FILE);
    let tensors = safetensors::load(&path, &candle_core::Device::Cpu)
        .with_context(|| format!("reading weights from `{}`", path.display()))?;
    let embedding = tensors
        .get("embedding.projection.weight")
        .with_context(|| {
            format!(
                "checkpoint `{}` has no `embedding.projection.weight`",
                dir.display()
            )
        })?;
    encoding_from_embedding(embedding, dir)
}

/// The encoding an embedding of `[d_model, planes]` was built for.
fn encoding_from_embedding(embedding: &Tensor, dir: &Path) -> Result<Encoding> {
    let width = embedding.dims();
    if width.len() != 2 {
        bail!(
            "checkpoint `{}` has a {width:?} embedding, not [d_model, planes]",
            dir.display()
        );
    }
    Encoding::from_planes(width[1])
}

/// Planes in, one logit per legal move out, and one value out.
#[derive(Debug)]
pub struct PolicyNet {
    config: ModelConfig,
    encoding: Encoding,
    embedding: Embedding,
    encoder: Encoder,
    head: PolicyHead,
    value: ValueHead,
}

/// Policy and value for one batch.
#[derive(Debug)]
pub struct Output {
    /// One logit per legal move, per position.
    pub policy: LegalLogits,
    /// One number per position, in `[-1, 1]`.
    pub value: Tensor,
}

impl PolicyNet {
    /// Builds the network with fresh weights, recording the encoding it builds.
    pub fn new(config: ModelConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        let encoding = config.buildable_encoding();
        let mut config = config;
        config.encoding = Some(encoding);
        Ok(Self {
            embedding: Embedding::new(&config, encoding, device)?,
            encoder: Encoder::new(&config, device)?,
            head: PolicyHead::new(&config, device)?,
            value: ValueHead::new(&config, device)?,
            encoding,
            config,
        })
    }

    /// The configuration the weights belong to.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The planes the weights were built for.
    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// Maps planes `[batch, planes, 64]` to logits `[batch, POLICY_SIZE]`.
    ///
    /// Every index, legal or not. `forward_legal` is the path training and play
    /// use; this one is the reference it is checked against.
    pub fn forward(&self, planes: &Tensor) -> Result<Tensor> {
        let xs = self.encode(planes)?;
        self.head.forward(&xs)
    }

    /// Maps planes and one move list per position to the logits of exactly
    /// those moves.
    ///
    /// The result holds `sum |L_n|` values, not `batch x POLICY_SIZE`.
    pub fn forward_legal(&self, planes: &Tensor, legal: &[Vec<MoveIndex>]) -> Result<LegalLogits> {
        let xs = self.encode(planes)?;
        self.head.forward_legal(&xs, legal)
    }

    /// Both heads, from one pass through the encoder.
    pub fn forward_all(&self, planes: &Tensor, legal: &[Vec<MoveIndex>]) -> Result<Output> {
        let xs = self.encode(planes)?;
        Ok(Output {
            policy: self.head.forward_legal(&xs, legal)?,
            value: self.value.forward(&xs)?,
        })
    }

    /// Planes to square tokens.
    fn encode(&self, planes: &Tensor) -> Result<Tensor> {
        let xs = self.embedding.forward(planes)?;
        self.encoder.forward(&xs)
    }

    /// Every parameter, with the name it is stored under.
    pub fn named_vars(&self) -> Vec<(String, Var)> {
        let mut vars = Vec::new();
        self.embedding.named_vars("embedding", &mut vars);
        self.encoder.named_vars("encoder", &mut vars);
        self.head.named_vars("head", &mut vars);
        self.value.named_vars("value", &mut vars);
        vars
    }

    /// Writes the configuration and the weights into `dir`.
    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating checkpoint directory `{}`", dir.display()))?;
        self.config.save(&dir.join(CONFIG_FILE))?;
        let tensors: HashMap<String, Tensor> = self
            .named_vars()
            .into_iter()
            .map(|(name, var)| (name, var.as_tensor().clone()))
            .collect();
        safetensors::save(&tensors, dir.join(WEIGHTS_FILE))
            .with_context(|| format!("writing weights to `{}`", dir.display()))
    }

    /// Reads a checkpoint written by [`PolicyNet::save`] onto `device`.
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let mut config = ModelConfig::load(&dir.join(CONFIG_FILE))?;
        let path = dir.join(WEIGHTS_FILE);
        let tensors = safetensors::load(&path, device)
            .with_context(|| format!("reading weights from `{}`", path.display()))?;
        let embedding = tensors
            .get("embedding.projection.weight")
            .with_context(|| {
                format!(
                    "checkpoint `{}` has no `embedding.projection.weight`",
                    dir.display()
                )
            })?;
        // The weights have to name the planes only when the file does not: the
        // group encodings share widths (pins and see are both 35), so width alone
        // cannot identify one.
        if config.encoding.is_none() {
            config.resolve_encoding(encoding_from_embedding(embedding, dir)?)?;
        }
        let net = Self::new(config, device)?;
        let mut named_vars = net.named_vars();
        let stray = tensors
            .keys()
            .find(|name| !named_vars.iter().any(|(expected, _)| expected == *name));
        if let Some(stray) = stray {
            bail!(
                "checkpoint `{}` holds `{stray}`, which its recorded architecture does not use",
                dir.display()
            );
        }
        for (name, var) in named_vars.drain(..) {
            let tensor = tensors.get(&name).with_context(|| {
                format!("checkpoint `{}` has no parameter `{name}`", dir.display())
            })?;
            var.set(tensor)
                .with_context(|| format!("parameter `{name}` does not match the model shape"))?;
        }
        Ok(net)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::planes::{BOARD_SQUARES, Encoding};

    fn tiny() -> ModelConfig {
        ModelConfig {
            d_model: 16,
            n_layers: 2,
            n_heads: 4,
            d_ff: 32,
            lookahead: None,
            plies: 1,
            variant: ModelVariant::Plain,
            encoding: None,
            planes: None,
        }
    }

    #[test]
    fn the_legal_path_matches_the_dense_one() {
        use crate::board::mv::legal_table;
        use crate::board::position::from_fen;
        use crate::encode::encode;

        let net = PolicyNet::new(tiny(), &Device::Cpu).unwrap();
        let positions: Vec<_> = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/P7/8/8/8/8/8/K6k w - - 0 1",
        ]
        .into_iter()
        .map(|fen| from_fen(fen).unwrap())
        .collect();
        let legal: Vec<Vec<MoveIndex>> = positions
            .iter()
            .map(|position| {
                legal_table(position)
                    .into_iter()
                    .map(|(index, _)| index)
                    .collect()
            })
            .collect();
        let planes: Vec<f32> = positions
            .iter()
            .flat_map(|pos| encode(pos, Encoding::Facts))
            .collect();
        assert_eq!(
            planes.len(),
            positions.len() * Encoding::Facts.encoded_size()
        );
        let planes = Tensor::from_vec(
            planes,
            (positions.len(), Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap();

        let dense = net.forward(&planes).unwrap().to_vec2::<f32>().unwrap();
        let logits = net.forward_legal(&planes, &legal).unwrap();
        assert_eq!(logits.positions(), positions.len());
        let values = logits
            .values
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(values.len(), legal.iter().map(Vec::len).sum::<usize>());

        for (position, moves) in legal.iter().enumerate() {
            for (slot, index) in moves.iter().enumerate() {
                let expected = dense[position][*index as usize];
                let actual = values[logits.offsets[position] + slot];
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "position {position} index {index}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn forward_produces_one_logit_per_move_index() {
        let net = PolicyNet::new(tiny(), &Device::Cpu).unwrap();
        let planes = Tensor::zeros(
            (2, Encoding::Facts.planes(), BOARD_SQUARES),
            candle_core::DType::F32,
            &Device::Cpu,
        )
        .unwrap();
        let logits = net.forward(&planes).unwrap();
        assert_eq!(logits.dims(), &[2, crate::board::POLICY_SIZE]);
    }

    #[test]
    fn weights_survive_a_save_and_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("chess-distill-ckpt-{}", std::process::id()));
        let net = PolicyNet::new(tiny(), &Device::Cpu).unwrap();
        net.save(&dir).unwrap();

        let loaded = PolicyNet::load(&dir, &Device::Cpu).unwrap();
        assert_eq!(loaded.config(), net.config());

        let planes = Tensor::zeros(
            (1, Encoding::Facts.planes(), BOARD_SQUARES),
            candle_core::DType::F32,
            &Device::Cpu,
        )
        .unwrap();
        let before = net
            .forward(&planes)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let after = loaded
            .forward(&planes)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(before, after);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Copies every parameter a second network shares by name.
    fn share_weights(from: &PolicyNet, into: &PolicyNet) {
        let source = from.named_vars();
        for (name, var) in into.named_vars() {
            if let Some((_, value)) = source.iter().find(|(other, _)| *other == name) {
                var.set(value.as_tensor()).unwrap();
            }
        }
    }

    /// Stored scalars.
    fn parameters(net: &PolicyNet) -> usize {
        net.named_vars()
            .iter()
            .map(|(_, var)| var.as_tensor().elem_count())
            .sum()
    }

    fn variant(variant: ModelVariant) -> ModelConfig {
        let mut config = tiny();
        config.variant = variant;
        config
    }

    fn planes() -> Tensor {
        Tensor::randn(
            0f32,
            1.0,
            (2, Encoding::Facts.planes(), BOARD_SQUARES),
            &Device::Cpu,
        )
        .unwrap()
    }

    fn logits(net: &PolicyNet, planes: &Tensor) -> Vec<f32> {
        net.forward(planes)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    #[test]
    fn a_zero_pair_table_leaves_the_plain_forward_untouched() {
        let device = Device::Cpu;
        let plain = PolicyNet::new(tiny(), &device).unwrap();
        let biased = PolicyNet::new(variant(ModelVariant::Bias), &device).unwrap();
        share_weights(&plain, &biased);
        let planes = planes();
        assert_eq!(logits(&plain, &planes), logits(&biased, &planes));
    }

    #[test]
    fn a_moved_pair_table_changes_the_pair_scores() {
        let device = Device::Cpu;
        let plain = PolicyNet::new(tiny(), &device).unwrap();
        let biased = PolicyNet::new(variant(ModelVariant::Bias), &device).unwrap();
        share_weights(&plain, &biased);
        let table = biased
            .named_vars()
            .into_iter()
            .find(|(name, _)| name == "encoder.pair_bias")
            .expect("the bias variant carries the table")
            .1;
        let moved = Tensor::full(0.5f32, pair_bias::ENTRIES, &device).unwrap();
        table.set(&moved).unwrap();
        let planes = planes();
        assert_ne!(logits(&plain, &planes), logits(&biased, &planes));
    }

    #[test]
    fn the_loop_ties_every_weight_and_runs_the_stack_twice() {
        let device = Device::Cpu;
        let plain = PolicyNet::new(tiny(), &device).unwrap();
        let looped = PolicyNet::new(variant(ModelVariant::Loop), &device).unwrap();
        let names = |net: &PolicyNet| -> Vec<String> {
            net.named_vars().into_iter().map(|(name, _)| name).collect()
        };
        assert_eq!(names(&plain), names(&looped), "tying may not add a name");
        assert_eq!(parameters(&plain), parameters(&looped));
        share_weights(&plain, &looped);
        let planes = planes();
        assert_ne!(
            logits(&plain, &planes),
            logits(&looped, &planes),
            "two passes cannot equal one"
        );
    }

    #[test]
    fn the_bias_adds_exactly_one_table() {
        let device = Device::Cpu;
        let plain = PolicyNet::new(tiny(), &device).unwrap();
        let biased = PolicyNet::new(variant(ModelVariant::Bias), &device).unwrap();
        assert_eq!(parameters(&biased), parameters(&plain) + pair_bias::ENTRIES);
    }

    #[test]
    fn the_recorded_config_parameter_counts_hold_at_head() {
        let config = ModelConfig::load(Path::new("configs/model/default.toml")).unwrap();
        let device = Device::Cpu;
        let plain = PolicyNet::new(config.clone(), &device).unwrap();
        // The 34-plane encoding's recorded count.
        assert_eq!(parameters(&plain), 813_829);

        let mut looped = config.clone();
        looped.variant = ModelVariant::Loop;
        assert_eq!(
            parameters(&PolicyNet::new(looped, &device).unwrap()),
            813_829
        );

        let mut biased = config;
        biased.variant = ModelVariant::Bias;
        assert_eq!(
            parameters(&PolicyNet::new(biased, &device).unwrap()),
            813_829 + pair_bias::ENTRIES
        );
    }

    #[test]
    fn a_checkpoint_is_refused_under_another_architecture() {
        let device = Device::Cpu;
        let dir =
            std::env::temp_dir().join(format!("chess-distill-variant-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        PolicyNet::new(variant(ModelVariant::Bias), &device)
            .unwrap()
            .save(&dir)
            .unwrap();

        // A config that disagrees with the weights is the shape a silent read
        // would take: the table would be dropped without a word.
        let mut recorded = ModelConfig::load(&dir.join(CONFIG_FILE)).unwrap();
        recorded.variant = ModelVariant::Plain;
        recorded.save(&dir.join(CONFIG_FILE)).unwrap();

        let error = PolicyNet::load(&dir, &device).unwrap_err().to_string();
        assert!(error.contains("encoder.pair_bias"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
