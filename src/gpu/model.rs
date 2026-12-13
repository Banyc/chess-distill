//! The policy network on burn's Vulkan backend.
//!
//! Same arithmetic as [`crate::model::PolicyNet`], written against burn's
//! tensors so it can run on the GPU. The parameters are read from the candle
//! checkpoint by name, which is what makes the two implementations comparable:
//! one file, two forwards, and the holdout line has to agree.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use burn::tensor::{Device, Distribution, Int, Tensor, TensorData, activation};
use candle_core::Tensor as CandleTensor;
use candle_core::{Device as CandleDevice, Shape as CandleShape};

use burn::tensor::IndexingUpdateOp;

use crate::board::MoveIndex;
use crate::board::Position;
use crate::board::mv::PROMOTION_COUNT;
use crate::board::mv::index as move_index;
use crate::board::position::legal_moves;
use crate::encode::encode;
use crate::encode::planes::{BOARD_SQUARES, Encoding};
use crate::model::lookahead::{LOOKAHEAD_SCALE, softmax_host};
use crate::model::pair_bias;
use crate::model::{CONFIG_FILE, ModelConfig, WEIGHTS_FILE, square_encoding};
use shakmaty::Position as _;

/// Promotion planes besides the non-promotion plane.
const PROMOTION_ROLES: usize = PROMOTION_COUNT - 1;

/// Concatenated legal logits, one slice per position.
#[derive(Debug)]
pub struct LegalLogits {
    /// One value per legal move of the batch, concatenated.
    pub values: Tensor<1>,
    /// Slice starts, with the total at the end.
    pub offsets: Vec<usize>,
}

impl LegalLogits {
    /// One position's slice.
    pub fn position(&self, position: usize) -> Tensor<1> {
        let start = self.offsets[position];
        self.values
            .clone()
            .narrow(0, start, self.offsets[position + 1] - start)
    }
}

/// One pre-norm encoder layer.
pub(crate) struct Layer {
    pub(crate) norm_attention: Tensor<1>,
    pub(crate) qkv_w: Tensor<2>,
    pub(crate) qkv_b: Tensor<1>,
    pub(crate) out_w: Tensor<2>,
    pub(crate) out_b: Tensor<1>,
    pub(crate) norm_ff: Tensor<1>,
    pub(crate) ff_in_w: Tensor<2>,
    pub(crate) ff_in_b: Tensor<1>,
    pub(crate) ff_out_w: Tensor<2>,
    pub(crate) ff_out_b: Tensor<1>,
}

/// The network, parameters in burn tensors on one device.
pub struct Net {
    pub(crate) config: ModelConfig,
    pub(crate) encoding: Encoding,
    pub(crate) embedding_w: Tensor<2>,
    pub(crate) embedding_b: Tensor<1>,
    pub(crate) position: Tensor<2>,
    /// Planes to feed, one or zero per input plane; absent means all of them.
    pub(crate) plane_mask: Option<Tensor<3>>,
    pub(crate) layers: Vec<Layer>,
    /// The direction-by-distance table every pass shares; absent when the
    /// variant has no pair-score term.
    pub(crate) pair_bias: Option<Tensor<1>>,
    /// The table slot of every square pair: geometry, never a parameter.
    pub(crate) pair_bias_slots: Option<Tensor<1, Int>>,
    pub(crate) norm_out: Tensor<1>,
    pub(crate) destination_w: Tensor<2>,
    pub(crate) destination_b: Tensor<1>,
    pub(crate) promotion_w: Tensor<2>,
    pub(crate) promotion_b: Tensor<1>,
    pub(crate) value_w: Tensor<2>,
    pub(crate) value_b: Tensor<1>,
    pub(crate) device: Device,
}

impl Net {
    /// Reads a candle checkpoint into burn tensors on `device`.
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let mut config = ModelConfig::load(&dir.join(CONFIG_FILE))?;
        config.validate()?;
        let map = candle_core::safetensors::load(dir.join(WEIGHTS_FILE), &candle_core::Device::Cpu)
            .with_context(|| format!("reading `{}`", dir.display()))?;
        let embedding = map.get("embedding.projection.weight").with_context(|| {
            format!(
                "checkpoint `{}` has no `embedding.projection.weight`",
                dir.display()
            )
        })?;
        let width = embedding.dims();
        if width.len() != 2 {
            bail!(
                "checkpoint `{}` has a {width:?} embedding, not [d_model, planes]",
                dir.display()
            );
        }
        if config.encoding.is_none() {
            config.resolve_encoding(Encoding::from_planes(width[1])?)?;
        }
        let encoding = config.encoding.expect("resolved just above");
        let mut layers = Vec::with_capacity(config.n_layers);
        for index in 0..config.n_layers {
            let prefix = format!("encoder.layers.{index}");
            layers.push(Layer {
                norm_attention: load(&map, &format!("{prefix}.norm_attention.weight"), device)?,
                qkv_w: load(&map, &format!("{prefix}.attention.qkv.weight"), device)?,
                qkv_b: load(&map, &format!("{prefix}.attention.qkv.bias"), device)?,
                out_w: load(&map, &format!("{prefix}.attention.output.weight"), device)?,
                out_b: load(&map, &format!("{prefix}.attention.output.bias"), device)?,
                norm_ff: load(&map, &format!("{prefix}.norm_ff.weight"), device)?,
                ff_in_w: load(&map, &format!("{prefix}.ff_in.weight"), device)?,
                ff_in_b: load(&map, &format!("{prefix}.ff_in.bias"), device)?,
                ff_out_w: load(&map, &format!("{prefix}.ff_out.weight"), device)?,
                ff_out_b: load(&map, &format!("{prefix}.ff_out.bias"), device)?,
            });
        }
        let pair_bias = if config.variant.has_pair_bias() {
            Some(load(&map, "encoder.pair_bias", device)?)
        } else {
            if map.contains_key("encoder.pair_bias") {
                bail!(
                    "checkpoint `{}` holds `encoder.pair_bias`, which its recorded \
                     architecture does not use",
                    dir.display()
                );
            }
            None
        };
        let pair_bias_slots = config
            .variant
            .has_pair_bias()
            .then(|| pair_bias_slots(device));
        Ok(Self {
            encoding,
            pair_bias,
            pair_bias_slots,
            embedding_w: load(&map, "embedding.projection.weight", device)?,
            embedding_b: load(&map, "embedding.projection.bias", device)?,
            position: encoded(device, config.d_model)?,
            plane_mask: plane_mask(&config, encoding, device)?,
            layers,
            norm_out: load(&map, "encoder.norm_out.weight", device)?,
            destination_w: load(&map, "head.destination.weight", device)?,
            destination_b: load(&map, "head.destination.bias", device)?,
            promotion_w: load(&map, "head.promotion.weight", device)?,
            promotion_b: load(&map, "head.promotion.bias", device)?,
            value_w: load(&map, "value.weight", device)?,
            value_b: load(&map, "value.bias", device)?,
            device: device.clone(),
            config,
        })
    }

    /// The device the parameters live on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The shape the parameters were built for.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The planes the parameters were built for.
    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// The pair term for every square pair, `[1, 1, 64, 64]`, broadcast over
    /// heads and batch at the point it is added.
    fn expanded_pair_bias(&self) -> Option<Tensor<4>> {
        let (Some(table), Some(slots)) = (&self.pair_bias, &self.pair_bias_slots) else {
            return None;
        };
        Some(
            table
                .clone()
                .select(0, slots.clone())
                .reshape([1, 1, BOARD_SQUARES, BOARD_SQUARES]),
        )
    }

    /// `[batch, planes, 64]` to `[batch, 64, d_model]`.
    fn encode(&self, planes: &Tensor<3>) -> Result<Tensor<3>> {
        let dims = planes.dims();
        let (batch, plane_count, squares) = (dims[0], dims[1], dims[2]);
        let expected = self.encoding.planes();
        if plane_count != expected || squares != BOARD_SQUARES {
            bail!("expected planes [{batch}, {expected}, {BOARD_SQUARES}], got {dims:?}");
        }
        let d = self.config.d_model;
        let tokens = batch * BOARD_SQUARES;

        // A masked plane is zeroed here rather than left out of the tensor, so
        // the shape and every stored weight stay the same as an arm that uses
        // all of them.
        let planes = match &self.plane_mask {
            Some(mask) => planes
                .clone()
                .mul(mask.clone().expand([batch, expected, BOARD_SQUARES])),
            None => planes.clone(),
        };

        let x = planes.swap_dims(1, 2).reshape([tokens, expected]);
        let x =
            dense(x, &self.embedding_w, &self.embedding_b, d).reshape([batch, BOARD_SQUARES, d]);
        let position =
            self.position
                .clone()
                .unsqueeze_dim::<3>(0)
                .expand([batch, BOARD_SQUARES, d]);
        let mut x = x.add(position);
        let pair_bias = self.expanded_pair_bias();
        for _ in 0..self.config.variant.passes() {
            for layer in &self.layers {
                x = layer.forward(x, &self.config, pair_bias.as_ref());
            }
        }
        Ok(rms_norm(x, &self.norm_out, d))
    }

    /// Policy logits for exactly the moves each position lists.
    pub fn forward_legal(
        &self,
        planes: &Tensor<3>,
        legal: &[Vec<MoveIndex>],
    ) -> Result<LegalLogits> {
        let batch = planes.dims()[0];
        if legal.len() != batch {
            bail!("{} move lists for a batch of {batch}", legal.len());
        }
        let x = self.encode(planes)?;
        self.policy_from(&x, legal)
    }

    /// Policy and value with one ply of lookahead over the top `candidates`
    /// moves of each position.
    ///
    /// The same rule as [`crate::model::PolicyNet::forward_with_lookahead`]: a
    /// move is scored by the value of the position it leads to, read from the
    /// same trunk and negated, because the child is scored for the opponent.
    pub fn forward_with_lookahead(
        &self,
        planes: &Tensor<3>,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        candidates: usize,
    ) -> Result<(LegalLogits, Tensor<1>)> {
        if candidates == 0 {
            bail!("lookahead must score at least one candidate, not zero");
        }
        let batch = planes.dims()[0];
        if positions.len() != batch || legal.len() != batch {
            bail!(
                "lookahead needs one position and one move list per row: {batch} rows, \
                 {} positions, {} move lists",
                positions.len(),
                legal.len()
            );
        }

        let x = self.encode(planes)?;
        let policy = self.policy_from(&x, legal)?;
        let value = self.value_from(&x)?;

        let (picks, child_planes, child_positions) =
            self.candidates(&policy, legal, positions, candidates)?;
        let count = picks.len();
        let children = Tensor::<3>::from_data(
            TensorData::new(child_planes, [count, self.encoding.planes(), BOARD_SQUARES]),
            &self.device,
        );
        let child_legal: Vec<Vec<MoveIndex>> = child_positions
            .iter()
            .map(|child| {
                legal_moves(child)
                    .iter()
                    .map(|mv| move_index(*mv))
                    .collect()
            })
            .collect();
        // A finished child has no policy to read and no reply to weigh: at two
        // plies its value is a fact of the rules. At one ply the rule stays
        // "minus the child's value" for every child, so depth 1 reproduces the
        // recorded arms exactly.
        let deep = self.config.plies > 1;
        let live: Vec<usize> = (0..count)
            .filter(|child| !deep || !child_legal[*child].is_empty())
            .collect();
        let mut score = Tensor::<1>::zeros([count], &self.device);
        if !live.is_empty() {
            let index = indices(
                &live.iter().map(|child| *child as i32).collect::<Vec<i32>>(),
                &self.device,
            );
            let live_planes = children.clone().select(0, index.clone());
            let live_legal: Vec<Vec<MoveIndex>> = live
                .iter()
                .map(|child| child_legal[*child].clone())
                .collect();
            let live_positions: Vec<Position> = live
                .iter()
                .map(|child| child_positions[*child].clone())
                .collect();
            let live_scores = self.node_scores(
                &live_planes,
                &live_legal,
                &live_positions,
                self.config.plies - 1,
                candidates,
            )?;
            score = score.select_assign(0, index, live_scores, IndexingUpdateOp::Add);
        }
        let score = if deep {
            let terminal: Vec<f32> = (0..count)
                .map(|child| {
                    if child_legal[child].is_empty() {
                        if child_positions[child].checkers().is_empty() {
                            0.0
                        } else {
                            -1.0
                        }
                    } else {
                        0.0
                    }
                })
                .collect();
            score.add(Tensor::<1>::from_data(
                TensorData::new(terminal, [count]),
                &self.device,
            ))
        } else {
            score
        };
        let gain = score.neg().mul_scalar(LOOKAHEAD_SCALE as f64);
        let values = policy.values.select_assign(
            0,
            indices(&picks, &self.device),
            gain,
            IndexingUpdateOp::Add,
        );
        Ok((
            LegalLogits {
                values,
                offsets: policy.offsets,
            },
            value,
        ))
    }

    /// The top `candidates` slots of each node by its own policy, the children
    /// those moves lead to, and the children themselves.
    fn candidates(
        &self,
        policy: &LegalLogits,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        candidates: usize,
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<Position>)> {
        let mut picks = Vec::new();
        let mut planes = Vec::new();
        let mut children = Vec::new();
        for (row, position) in positions.iter().enumerate() {
            let logits = policy.position(row).to_data().try_to_vec::<f32>()?;
            if logits.len() != legal[row].len() {
                bail!(
                    "row {row} has {} logits and {} legal moves",
                    logits.len(),
                    legal[row].len()
                );
            }
            let moves = legal_moves(position);
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            for slot in order.into_iter().take(candidates) {
                let mv = *moves
                    .get(slot)
                    .with_context(|| format!("row {row} has no move at slot {slot}"))?;
                if move_index(mv) != legal[row][slot] {
                    bail!(
                        "row {row} slot {slot}: the move list indexes {}, the legal list {}",
                        move_index(mv),
                        legal[row][slot]
                    );
                }
                let child = position.clone().play(mv).map_err(|error| {
                    anyhow::anyhow!("row {row} slot {slot} does not play: {error}")
                })?;
                let encoded = encode(&child, self.encoding);
                debug_assert_eq!(encoded.len(), self.encoding.encoded_size());
                planes.extend_from_slice(&encoded);
                children.push(child);
                picks.push((policy.offsets[row] + slot) as i32);
            }
        }
        Ok((picks, planes, children))
    }

    /// The children of every node, laid out `[nodes × candidates]` with short
    /// rows padded by repeating their last real child, plus a mask that is 1 for
    /// a real child and 0 for a padding row.
    fn children_of(
        &self,
        policy: &LegalLogits,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        candidates: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut planes =
            Vec::with_capacity(positions.len() * candidates * self.encoding.encoded_size());
        let mut mask = Vec::with_capacity(positions.len() * candidates);
        for (row, position) in positions.iter().enumerate() {
            let logits = policy.position(row).to_data().try_to_vec::<f32>()?;
            if logits.len() != legal[row].len() {
                bail!(
                    "row {row} has {} logits and {} legal moves",
                    logits.len(),
                    legal[row].len()
                );
            }
            let moves = legal_moves(position);
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            let mut real = 0usize;
            let mut last = Vec::new();
            for picked in order.into_iter().take(candidates) {
                let mv = *moves
                    .get(picked)
                    .with_context(|| format!("row {row} has no move at slot {picked}"))?;
                if move_index(mv) != legal[row][picked] {
                    bail!(
                        "row {row} slot {picked}: the move list indexes {}, the legal list {}",
                        move_index(mv),
                        legal[row][picked]
                    );
                }
                let child = position.clone().play(mv).map_err(|error| {
                    anyhow::anyhow!("row {row} slot {picked} does not play: {error}")
                })?;
                last = encode(&child, self.encoding);
                planes.extend_from_slice(&last);
                real += 1;
            }
            if real == 0 {
                bail!("row {row} has no legal move to look ahead from");
            }
            for _ in real..candidates {
                planes.extend_from_slice(&last);
            }
            for slot in 0..candidates {
                mask.push(if slot < real { 1.0 } else { 0.0 });
            }
        }
        Ok((planes, mask))
    }

    /// Each node's score for its own side to move, `plies` deep: zero plies is
    /// the trunk's value, one ply the best of the node's children by the negamax
    /// rule.
    fn node_scores(
        &self,
        planes: &Tensor<3>,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        plies: usize,
        candidates: usize,
    ) -> Result<Tensor<1>> {
        if plies == 0 {
            return self.value_from(&self.encode(planes)?);
        }
        if plies > 1 {
            bail!(
                "lookahead is implemented one or two plies deep, not {}",
                plies + 1
            );
        }
        let x = self.encode(planes)?;
        let policy = self.policy_from(&x, legal)?;
        let (grand_planes, mask) = self.children_of(&policy, legal, positions, candidates)?;
        let rows = positions.len();
        let total = rows * candidates;
        let grand = Tensor::<3>::from_data(
            TensorData::new(grand_planes, [total, self.encoding.planes(), BOARD_SQUARES]),
            &self.device,
        );
        let values = self.value_from(&self.encode(&grand)?)?;
        let keep: Vec<f32> = mask.iter().map(|m| 1.0 - m).collect();
        let big: Vec<f32> = mask.iter().map(|_| 1.0e9).collect();
        let padded = values
            .mul(scalars(&mask, &self.device))
            .add(scalars(&big, &self.device).mul(scalars(&keep, &self.device)));
        Ok(padded
            .reshape([rows, candidates])
            .min_dim(1)
            .reshape([rows])
            .neg())
    }
    /// One forward for a batch: plain, or one ply of lookahead when the model's
    /// shape asks for it.
    pub fn forward_batch(
        &self,
        planes: &Tensor<3>,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
    ) -> Result<(LegalLogits, Tensor<1>)> {
        match self.config.lookahead {
            Some(candidates) => self.forward_with_lookahead(planes, legal, positions, candidates),
            None => Ok((
                self.forward_legal(planes, legal)?,
                self.forward_value(planes)?,
            )),
        }
    }

    /// The model's own one-ply search as a training target.
    ///
    /// Each row's prior logits gain `LOOKAHEAD_SCALE * -v(child)` at the slots
    /// the search would pick, and the row is softened over all its legal moves.
    /// The children are valued in one forward and read as numbers, so the target
    /// is a constant of the step rather than a second loss surface: the plain
    /// pass learns the search without needing it at inference.
    pub fn searched_target(
        &self,
        planes: &Tensor<3>,
        legal: &[Vec<MoveIndex>],
        positions: &[Position],
        candidates: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if candidates == 0 {
            bail!("distillation needs at least one candidate, not zero");
        }
        let batch = planes.dims()[0];
        if positions.len() != batch || legal.len() != batch {
            bail!(
                "distillation needs one position and one move list per row: {batch} rows, \
                 {} positions, {} move lists",
                positions.len(),
                legal.len()
            );
        }
        let x = self.encode(planes)?;
        let policy = self.policy_from(&x, legal)?;
        let (picks, child_planes, children) =
            self.candidates(&policy, legal, positions, candidates)?;
        let count = children.len();
        let child_x = Tensor::<3>::from_data(
            TensorData::new(
                child_planes,
                [count, self.encoding().planes(), BOARD_SQUARES],
            ),
            &self.device,
        );
        let values = self
            .forward_value(&child_x)?
            .to_data()
            .try_to_vec::<f32>()?;

        let mut targets = Vec::with_capacity(batch);
        let mut next = 0usize;
        for (row, moves) in legal.iter().enumerate() {
            let offset = policy.offsets[row] as i32;
            let mut logits = policy.position(row).to_data().try_to_vec::<f32>()?;
            for _ in 0..candidates.min(moves.len()) {
                let slot = (picks[next] - offset) as usize;
                // The child is scored for the opponent, so its value is negated.
                logits[slot] += LOOKAHEAD_SCALE * -values[next];
                next += 1;
            }
            targets.push(softmax_host(&logits));
        }
        Ok(targets)
    }

    /// The policy head on already-encoded tokens.
    fn policy_from(&self, x: &Tensor<3>, legal: &[Vec<MoveIndex>]) -> Result<LegalLogits> {
        let batch = x.dims()[0];
        let d = self.config.d_model;
        let tokens = batch * BOARD_SQUARES;

        let flat = x.clone().reshape([tokens, d]);
        let destinations = dense(flat.clone(), &self.destination_w, &self.destination_b, d)
            .reshape([batch, BOARD_SQUARES, d]);
        let pairs = x
            .clone()
            .matmul(destinations.swap_dims(1, 2))
            .div_scalar((d as f64).sqrt());
        let promotions = dense(flat, &self.promotion_w, &self.promotion_b, PROMOTION_ROLES)
            .reshape([batch, BOARD_SQUARES, PROMOTION_ROLES]);

        let (mut pair_index, mut promotion_index, mut promotion_keep) =
            (Vec::new(), Vec::new(), Vec::new());
        let mut offsets = Vec::with_capacity(batch + 1);
        offsets.push(0usize);
        let mut running = 0usize;
        for (position, moves) in legal.iter().enumerate() {
            if moves.is_empty() {
                bail!("position {position} has no legal move");
            }
            for index in moves {
                let (from, to, promotion) = unpack(*index)?;
                pair_index.push(
                    (position * BOARD_SQUARES * BOARD_SQUARES + from * BOARD_SQUARES + to) as i32,
                );
                let (column, keep) = match promotion {
                    0 => (0, 0.0f32),
                    role => (role - 1, 1.0f32),
                };
                promotion_index.push(
                    (position * BOARD_SQUARES * PROMOTION_ROLES + from * PROMOTION_ROLES + column)
                        as i32,
                );
                promotion_keep.push(keep);
            }
            running += moves.len();
            offsets.push(running);
        }
        let _ = running;

        let pairs = pairs.reshape([batch * BOARD_SQUARES * BOARD_SQUARES]);
        let promotions = promotions.reshape([batch * BOARD_SQUARES * PROMOTION_ROLES]);
        let base = pairs.select(0, indices(&pair_index, &self.device));
        let extra = promotions
            .select(0, indices(&promotion_index, &self.device))
            .mul(scalars(&promotion_keep, &self.device));
        Ok(LegalLogits {
            values: base.add(extra),
            offsets,
        })
    }

    /// One value per position, in `[-1, 1]`.
    pub fn forward_value(&self, planes: &Tensor<3>) -> Result<Tensor<1>> {
        let x = self.encode(planes)?;
        self.value_from(&x)
    }

    /// The value head on already-encoded tokens.
    fn value_from(&self, x: &Tensor<3>) -> Result<Tensor<1>> {
        let batch = x.dims()[0];
        let pooled = x.clone().mean_dim(1).reshape([batch, self.config.d_model]);
        let out = dense(pooled, &self.value_w, &self.value_b, 1);
        Ok(out.squeeze::<1>().tanh())
    }
}

impl Net {
    /// Fresh parameters with the candle model's initialisers: weights from
    /// `N(0, 1/sqrt(in))`, biases zero, norms one, position `N(0, 0.02)`.
    pub fn init(config: ModelConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        let encoding = config.buildable_encoding();
        let mut config = config;
        config.encoding = Some(encoding);
        let d = config.d_model;
        let dense = |in_dim: usize, out_dim: usize| {
            let std = (1.0 / in_dim as f64).sqrt();
            (
                Tensor::<2>::random([out_dim, in_dim], Distribution::Normal(0.0, std), device)
                    .require_grad(),
                Tensor::<1>::zeros([out_dim], device).require_grad(),
            )
        };
        let layer = || {
            let (qkv_w, qkv_b) = dense(d, 3 * d);
            let (out_w, out_b) = dense(d, d);
            let (ff_in_w, ff_in_b) = dense(d, config.d_ff);
            let (ff_out_w, ff_out_b) = dense(config.d_ff, d);
            Layer {
                norm_attention: Tensor::<1>::ones([d], device).require_grad(),
                qkv_w,
                qkv_b,
                out_w,
                out_b,
                norm_ff: Tensor::<1>::ones([d], device).require_grad(),
                ff_in_w,
                ff_in_b,
                ff_out_w,
                ff_out_b,
            }
        };
        let (embedding_w, embedding_b) = dense(encoding.planes(), d);
        let (destination_w, destination_b) = dense(d, d);
        let (promotion_w, promotion_b) = dense(d, PROMOTION_ROLES);
        let (value_w, value_b) = dense(d, 1);
        let pair_bias = config
            .variant
            .has_pair_bias()
            .then(|| Tensor::<1>::zeros([pair_bias::ENTRIES], device).require_grad());
        let pair_bias_slots = config
            .variant
            .has_pair_bias()
            .then(|| pair_bias_slots(device));
        Ok(Self {
            encoding,
            position: encoded(device, d)?,
            plane_mask: plane_mask(&config, encoding, device)?,
            layers: (0..config.n_layers).map(|_| layer()).collect(),
            pair_bias,
            pair_bias_slots,
            norm_out: Tensor::<1>::ones([d], device).require_grad(),
            embedding_w,
            embedding_b,
            destination_w,
            destination_b,
            promotion_w,
            promotion_b,
            value_w,
            value_b,
            device: device.clone(),
            config,
        })
    }

    /// Marks every parameter as a tracked leaf.
    ///
    /// A checkpoint is read as plain tensors, so a continuation has to arm them
    /// before the first backward pass; the fixed square encoding is not a
    /// parameter and is left alone. The device must already be an autodiff
    /// device.
    pub fn track(mut self) -> Self {
        self.embedding_w = self.embedding_w.require_grad();
        self.embedding_b = self.embedding_b.require_grad();
        self.norm_out = self.norm_out.require_grad();
        if let Some(table) = self.pair_bias {
            self.pair_bias = Some(table.require_grad());
        }
        self.destination_w = self.destination_w.require_grad();
        self.destination_b = self.destination_b.require_grad();
        self.promotion_w = self.promotion_w.require_grad();
        self.promotion_b = self.promotion_b.require_grad();
        self.value_w = self.value_w.require_grad();
        self.value_b = self.value_b.require_grad();
        for layer in &mut self.layers {
            layer.norm_attention = layer.norm_attention.clone().require_grad();
            layer.qkv_w = layer.qkv_w.clone().require_grad();
            layer.qkv_b = layer.qkv_b.clone().require_grad();
            layer.out_w = layer.out_w.clone().require_grad();
            layer.out_b = layer.out_b.clone().require_grad();
            layer.norm_ff = layer.norm_ff.clone().require_grad();
            layer.ff_in_w = layer.ff_in_w.clone().require_grad();
            layer.ff_in_b = layer.ff_in_b.clone().require_grad();
            layer.ff_out_w = layer.ff_out_w.clone().require_grad();
            layer.ff_out_b = layer.ff_out_b.clone().require_grad();
        }
        self
    }

    /// Writes the parameters as a candle checkpoint, so the candle path can
    /// score what this one trained.
    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        self.config.save(&dir.join(CONFIG_FILE))?;
        let mut map: HashMap<String, CandleTensor> = HashMap::new();
        put(&mut map, "embedding.projection.weight", &self.embedding_w)?;
        put(&mut map, "embedding.projection.bias", &self.embedding_b)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let prefix = format!("encoder.layers.{index}");
            put(
                &mut map,
                &format!("{prefix}.norm_attention.weight"),
                &layer.norm_attention,
            )?;
            put(
                &mut map,
                &format!("{prefix}.attention.qkv.weight"),
                &layer.qkv_w,
            )?;
            put(
                &mut map,
                &format!("{prefix}.attention.qkv.bias"),
                &layer.qkv_b,
            )?;
            put(
                &mut map,
                &format!("{prefix}.attention.output.weight"),
                &layer.out_w,
            )?;
            put(
                &mut map,
                &format!("{prefix}.attention.output.bias"),
                &layer.out_b,
            )?;
            put(
                &mut map,
                &format!("{prefix}.norm_ff.weight"),
                &layer.norm_ff,
            )?;
            put(&mut map, &format!("{prefix}.ff_in.weight"), &layer.ff_in_w)?;
            put(&mut map, &format!("{prefix}.ff_in.bias"), &layer.ff_in_b)?;
            put(
                &mut map,
                &format!("{prefix}.ff_out.weight"),
                &layer.ff_out_w,
            )?;
            put(&mut map, &format!("{prefix}.ff_out.bias"), &layer.ff_out_b)?;
        }
        put(&mut map, "encoder.norm_out.weight", &self.norm_out)?;
        if let Some(table) = &self.pair_bias {
            put(&mut map, "encoder.pair_bias", table)?;
        }
        put(&mut map, "head.destination.weight", &self.destination_w)?;
        put(&mut map, "head.destination.bias", &self.destination_b)?;
        put(&mut map, "head.promotion.weight", &self.promotion_w)?;
        put(&mut map, "head.promotion.bias", &self.promotion_b)?;
        put(&mut map, "value.weight", &self.value_w)?;
        put(&mut map, "value.bias", &self.value_b)?;
        candle_core::safetensors::save(&map, dir.join(WEIGHTS_FILE))?;
        Ok(())
    }
}

/// One parameter, as a candle tensor on the CPU.
fn put<const D: usize>(
    map: &mut HashMap<String, CandleTensor>,
    name: &str,
    tensor: &Tensor<D>,
) -> Result<()> {
    let data = tensor.clone().to_data().try_to_vec::<f32>()?;
    let shape = tensor.dims();
    map.insert(
        name.to_string(),
        CandleTensor::from_vec(data, CandleShape::from_dims(&shape), &CandleDevice::Cpu)?,
    );
    Ok(())
}

impl Layer {
    fn forward(
        &self,
        x: Tensor<3>,
        config: &ModelConfig,
        pair_bias: Option<&Tensor<4>>,
    ) -> Tensor<3> {
        let dims = x.dims();
        let (batch, tokens, d) = (dims[0], dims[1], dims[2]);
        let rows = batch * tokens;

        let attended = self.attention(
            rms_norm(x.clone(), &self.norm_attention, d),
            config,
            pair_bias,
        );
        let x = x.add(attended);

        let hidden = rms_norm(x.clone(), &self.norm_ff, d).reshape([rows, d]);
        let width = self.ff_in_w.dims()[0];
        let hidden = activation::gelu(dense(hidden, &self.ff_in_w, &self.ff_in_b, width));
        let hidden = dense(hidden, &self.ff_out_w, &self.ff_out_b, d).reshape([batch, tokens, d]);
        x.add(hidden)
    }

    fn attention(
        &self,
        x: Tensor<3>,
        config: &ModelConfig,
        pair_bias: Option<&Tensor<4>>,
    ) -> Tensor<3> {
        let dims = x.dims();
        let (batch, tokens, d) = (dims[0], dims[1], dims[2]);
        let (heads, head_dim) = (config.n_heads, config.head_dim());
        let rows = batch * tokens;

        let qkv = dense(x.reshape([rows, d]), &self.qkv_w, &self.qkv_b, 3 * d)
            .reshape([batch, tokens, 3, heads, head_dim]);
        let split = |which: usize| {
            qkv.clone()
                .narrow(2, which, 1)
                .squeeze::<4>()
                .swap_dims(1, 2)
        };
        let query = split(0);
        let key = split(1);
        let value = split(2);

        let scores = query
            .matmul(key.swap_dims(2, 3))
            .div_scalar((head_dim as f64).sqrt());
        let scores = match pair_bias {
            Some(bias) => {
                scores.add(
                    bias.clone()
                        .expand([batch, heads, BOARD_SQUARES, BOARD_SQUARES]),
                )
            }
            None => scores,
        };
        let weights = activation::softmax(scores, 3);
        let context = weights.matmul(value).swap_dims(1, 2).reshape([rows, d]);
        dense(context, &self.out_w, &self.out_b, d).reshape([batch, tokens, d])
    }
}

/// Root-mean-square normalisation over the last dimension.
fn rms_norm(x: Tensor<3>, weight: &Tensor<1>, d: usize) -> Tensor<3> {
    let dims = x.dims();
    let mean_square = x.clone().powf_scalar(2.0).mean_dim(2);
    let inverse = mean_square.add_scalar(1e-5).sqrt().recip();
    let normalized = x.mul(inverse.expand(dims));
    let gain = weight.clone().reshape([1, 1, d]).expand(dims);
    normalized.mul(gain)
}

/// `x Wᵀ + b`, with `x` `[rows, in]`.
fn dense(x: Tensor<2>, weight: &Tensor<2>, bias: &Tensor<1>, out: usize) -> Tensor<2> {
    let rows = x.dims()[0];
    x.matmul(weight.clone().transpose())
        .add(bias.clone().unsqueeze_dim::<2>(0).expand([rows, out]))
}

/// The planes a config keeps, as a burn tensor of one and zero; absent means all.
///
/// A bit above the encoding's plane count is refused here, where the encoding is
/// known: `ModelConfig::validate` can only bound the mask by the widest encoding.
fn plane_mask(
    config: &ModelConfig,
    encoding: Encoding,
    device: &Device,
) -> Result<Option<Tensor<3>>> {
    let Some(mask) = config.planes else {
        return Ok(None);
    };
    let planes = encoding.planes();
    if mask & !(1u64 << planes).wrapping_sub(1) != 0 {
        bail!("planes mask {mask:#x} names a plane above the {planes} that `{encoding}` writes");
    }
    Ok(Some(Tensor::<3>::from_data(
        TensorData::new(
            (0..planes)
                .map(|plane| {
                    if (mask >> plane) & 1 == 1 {
                        1.0f32
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<f32>>(),
            [1, planes, 1],
        ),
        device,
    )))
}

/// The fixed 2-D square encoding, as a burn tensor.
fn encoded(device: &Device, d_model: usize) -> Result<Tensor<2>> {
    Ok(Tensor::from_data(
        TensorData::new(square_encoding(d_model), [BOARD_SQUARES, d_model]),
        device,
    ))
}

/// The pair-table slots as burn indices.
fn pair_bias_slots(device: &Device) -> Tensor<1, Int> {
    let slots: Vec<i64> = pair_bias::slots().into_iter().map(i64::from).collect();
    let length = slots.len();
    Tensor::<1, Int>::from_data(TensorData::new(slots, [length]), device)
}

fn load<const D: usize>(
    map: &HashMap<String, CandleTensor>,
    name: &str,
    device: &Device,
) -> Result<Tensor<D>> {
    let tensor = map
        .get(name)
        .with_context(|| format!("checkpoint has no `{name}`"))?;
    let shape = tensor.dims().to_vec();
    let data = tensor.flatten_all()?.to_vec1::<f32>()?;
    Ok(Tensor::from_data(TensorData::new(data, shape), device))
}

fn indices(values: &[i32], device: &Device) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(values.to_vec(), [values.len()]), device)
}

fn scalars(values: &[f32], device: &Device) -> Tensor<1> {
    Tensor::from_data(TensorData::new(values.to_vec(), [values.len()]), device)
}

/// `(origin, destination, promotion)` of a policy index.
fn unpack(index: MoveIndex) -> Result<(usize, usize, usize)> {
    let index = index as usize;
    if index >= crate::board::POLICY_SIZE {
        bail!("index {index} is outside the policy");
    }
    let promotion = index % PROMOTION_COUNT;
    let pair = index / PROMOTION_COUNT;
    Ok((pair / BOARD_SQUARES, pair % BOARD_SQUARES, promotion))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelVariant;

    #[test]
    fn unpack_inverts_the_index_layout() {
        for index in [0u16, 4, 5, 3980, 20_479] {
            let (from, to, promotion) = unpack(index).unwrap();
            let rebuilt = ((from * BOARD_SQUARES + to) * PROMOTION_COUNT + promotion) as u16;
            assert_eq!(rebuilt, index);
        }
    }

    /// A network with zero weights forwards finite logits on the GPU.
    #[test]
    fn a_zero_network_forwards_on_the_device() {
        let device = Device::vulkan(burn::tensor::DeviceKind::IntegratedGpu(0));
        let config = ModelConfig {
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            d_ff: 32,
            lookahead: None,
            plies: 1,
            variant: ModelVariant::Plain,
            encoding: None,
            planes: None,
        };
        let zeros = |shape: [usize; 1]| Tensor::<1>::zeros(shape, &device);
        let zeros2 = |shape: [usize; 2]| Tensor::<2>::zeros(shape, &device);
        let layer = Layer {
            norm_attention: Tensor::<1>::ones([16], &device),
            qkv_w: zeros2([48, 16]),
            qkv_b: zeros([48]),
            out_w: zeros2([16, 16]),
            out_b: zeros([16]),
            norm_ff: Tensor::<1>::ones([16], &device),
            ff_in_w: zeros2([32, 16]),
            ff_in_b: zeros([32]),
            ff_out_w: zeros2([16, 32]),
            ff_out_b: zeros([16]),
        };
        let net = Net {
            embedding_w: zeros2([16, Encoding::Facts.planes()]),
            embedding_b: zeros([16]),
            position: encoded(&device, 16).unwrap(),
            plane_mask: None,
            layers: vec![layer],
            encoding: Encoding::Facts,
            pair_bias: None,
            pair_bias_slots: None,
            norm_out: Tensor::<1>::ones([16], &device),
            destination_w: zeros2([16, 16]),
            destination_b: zeros([16]),
            promotion_w: zeros2([PROMOTION_ROLES, 16]),
            promotion_b: zeros([PROMOTION_ROLES]),
            value_w: zeros2([1, 16]),
            value_b: zeros([1]),
            device: device.clone(),
            config,
        };

        let planes = Tensor::<3>::ones([2, Encoding::Facts.planes(), BOARD_SQUARES], &device);
        let legal = vec![vec![3980u16, 0], vec![1u16, 2, 3]];
        let logits = net.forward_legal(&planes, &legal).unwrap();
        assert_eq!(logits.offsets, vec![0, 2, 5]);
        let values = logits.values.to_data().try_to_vec::<f32>().unwrap();
        assert!(values.iter().all(|value| value.is_finite()), "{values:?}");
        let values = net
            .forward_value(&planes)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(values.len(), 2);
        assert!(values.iter().all(|value| value.is_finite()));
    }
}
