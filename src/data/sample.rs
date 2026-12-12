//! A position and its teacher target.

use anyhow::{Context, Result, bail};
use candle_core::{Device, Tensor};

use crate::board::MoveIndex;
use crate::board::Position;
use crate::board::mv::{index as move_index, mirror_index};
use crate::board::position::{from_fen, legal_moves, mirror180};
use crate::encode::encode;
use crate::encode::planes::{BOARD_SQUARES, Encoding};
use crate::teacher::{TeacherParams, distribution, value_target};

use super::shard::ShardRecord;

/// One training example: the planes, the legal move mask (as indices) and the
/// sparse teacher distribution.
#[derive(Debug, Clone)]
pub struct Sample {
    /// Position planes, flattened as `planes × 64`.
    pub planes: Vec<f32>,
    /// The position itself, kept so one ply of lookahead can play the moves the
    /// policy favours and score the children.
    pub position: Position,
    /// Indices of the legal moves.
    pub legal: Vec<MoveIndex>,
    /// Teacher probability per move index; sums to 1.
    pub target: Vec<(MoveIndex, f32)>,
    /// The teacher's value for the position, in `[-1, 1]`, signed for the side
    /// to move.
    pub value: f32,
}

impl Sample {
    /// Builds a sample from a shard record.
    ///
    /// Returns `None` for a position with no legal move: a finished game has no
    /// move to distil.
    pub fn from_record(
        record: &ShardRecord,
        params: &TeacherParams,
        encoding: Encoding,
    ) -> Result<Option<Self>> {
        let position = from_fen(&record.fen)?;
        let legals = legal_moves(&position);
        if legals.is_empty() {
            return Ok(None);
        }
        let legal: Vec<MoveIndex> = legals.iter().map(|mv| move_index(*mv)).collect();
        for (index, _) in &record.moves {
            if !legal.contains(index) {
                bail!(
                    "record `{}` scores move index {index}, which is not legal in the position",
                    record.fen
                );
            }
        }
        let target = distribution(&record.moves, params)
            .into_iter()
            .map(|(index, probability)| (index, probability as f32))
            .collect();
        // The generator writes the MultiPV lines best first, so the first score
        // is the teacher's judgement of the position itself.
        let best = record
            .moves
            .first()
            .map(|(_, score)| *score)
            .context("record has no scored move")?;
        Ok(Some(Self {
            planes: encode(&position, encoding),
            position,
            legal,
            target,
            value: value_target(best, params),
        }))
    }
}

/// A batch of samples: planes, and one dense row per position over the moves
/// that position allows.
#[derive(Debug)]
pub struct Batch {
    /// Position planes, `[batch, NUM_PLANES, 64]`.
    pub planes: Tensor,
    /// The legal move indices of each position, in the order its logits and its
    /// target row are laid out.
    pub legal: Vec<Vec<MoveIndex>>,
    /// Teacher probability per legal move of that position; each row sums to 1.
    pub target: Vec<Vec<f32>>,
    /// The teacher's value for each position, in `[-1, 1]`.
    pub value: Vec<f32>,
    /// The positions themselves, one per sample, in the same order.
    pub positions: Vec<Position>,
}

impl Batch {
    /// Number of samples.
    pub fn len(&self) -> usize {
        self.legal.len()
    }

    /// Whether the batch holds no sample.
    pub fn is_empty(&self) -> bool {
        self.legal.is_empty()
    }

    /// The same batch with a different target per position.
    pub fn with_target(&self, target: Vec<Vec<f32>>) -> Result<Batch> {
        if target.len() != self.len() {
            bail!("{} target rows for {} positions", target.len(), self.len());
        }
        for (row, row_target) in target.iter().enumerate() {
            if row_target.len() != self.legal[row].len() {
                bail!(
                    "row {row} has {} target values and {} legal moves",
                    row_target.len(),
                    self.legal[row].len()
                );
            }
        }
        Ok(Batch {
            planes: self.planes.clone(),
            legal: self.legal.clone(),
            target,
            value: self.value.clone(),
            positions: self.positions.clone(),
        })
    }

    /// The batch with every odd sample rotated 180° and colour-swapped.
    ///
    /// Chess is symmetric under that transform, so a target row is unchanged
    /// once its indices are mirrored, and the value changes sign with the side
    /// to move. Even samples keep the orientation the teacher saw, so a batch
    /// carries both.
    pub fn mirrored(&self, encoding: Encoding) -> Result<Batch> {
        let mut planes = Vec::with_capacity(self.len() * encoding.encoded_size());
        let mut legal = Vec::with_capacity(self.len());
        let mut target = Vec::with_capacity(self.len());
        let mut value = Vec::with_capacity(self.len());
        let mut positions = Vec::with_capacity(self.len());
        for (sample, position) in self.positions.iter().enumerate() {
            let mirrored = if sample % 2 == 1 {
                mirror180(position)
            } else {
                None
            };
            match mirrored {
                Some(mirrored) => {
                    planes.extend_from_slice(&encode(&mirrored, encoding));
                    legal.push(
                        self.legal[sample]
                            .iter()
                            .copied()
                            .map(mirror_index)
                            .collect(),
                    );
                    target.push(self.target[sample].clone());
                    value.push(-self.value[sample]);
                    positions.push(mirrored);
                }
                None => {
                    // Even samples, and positions holding a castling right that
                    // the rotation cannot preserve, stay as the teacher saw them.
                    planes.extend_from_slice(&encode(position, encoding));
                    legal.push(self.legal[sample].clone());
                    target.push(self.target[sample].clone());
                    value.push(self.value[sample]);
                    positions.push(position.clone());
                }
            }
        }
        Ok(Batch {
            planes: Tensor::from_vec(
                planes,
                (self.len(), encoding.planes(), BOARD_SQUARES),
                self.planes.device(),
            )?,
            legal,
            target,
            value,
            positions,
        })
    }
}

/// Stacks samples into one planes tensor plus per-position rows.
pub fn collate(samples: &[Sample], encoding: Encoding, device: &Device) -> Result<Batch> {
    if samples.is_empty() {
        bail!("cannot collate an empty batch");
    }
    let size = encoding.encoded_size();
    let mut planes = Vec::with_capacity(samples.len() * size);
    let mut legal = Vec::with_capacity(samples.len());
    let mut target = Vec::with_capacity(samples.len());
    let mut value = Vec::with_capacity(samples.len());
    let mut positions = Vec::with_capacity(samples.len());

    for sample in samples {
        if sample.planes.len() != size {
            bail!(
                "sample has {} plane values, expected {size}",
                sample.planes.len()
            );
        }
        planes.extend_from_slice(&sample.planes);
        let mut row = vec![0f32; sample.legal.len()];
        for (index, probability) in &sample.target {
            let slot = sample
                .legal
                .iter()
                .position(|legal| legal == index)
                .with_context(|| format!("teacher index {index} is not in the legal list"))?;
            row[slot] = *probability;
        }
        legal.push(sample.legal.clone());
        target.push(row);
        value.push(sample.value);
        positions.push(sample.position.clone());
    }

    Ok(Batch {
        planes: Tensor::from_vec(
            planes,
            (samples.len(), encoding.planes(), BOARD_SQUARES),
            device,
        )
        .context("planes tensor")?,
        legal,
        target,
        value,
        positions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position::{from_fen, legal_moves};
    use crate::teacher::Score;

    #[test]
    fn a_record_becomes_planes_and_a_normalized_target() {
        let position = from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let legals = legal_moves(&position);
        let moves = vec![
            (move_index(legals[0]), Score::Cp(0)),
            (move_index(legals[1]), Score::Cp(0)),
        ];
        let record = ShardRecord {
            fen: "4k3/8/8/8/8/8/8/4K3 w - - 0 1".to_string(),
            moves,
        };
        let sample = Sample::from_record(&record, &TeacherParams::default(), Encoding::Facts)
            .unwrap()
            .unwrap();
        assert_eq!(sample.planes.len(), Encoding::Facts.encoded_size());
        assert_eq!(sample.legal.len(), legals.len());
        let total: f32 = sample.target.iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-6);
    }

    #[test]
    fn an_illegal_scored_move_is_an_error() {
        let record = ShardRecord {
            fen: "4k3/8/8/8/8/8/8/4K3 w - - 0 1".to_string(),
            moves: vec![(0, Score::Cp(10))],
        };
        assert!(Sample::from_record(&record, &TeacherParams::default(), Encoding::Facts).is_err());
    }

    #[test]
    fn collate_lays_each_position_out_over_its_legal_moves() {
        let record = ShardRecord {
            fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".to_string(),
            moves: vec![(
                move_index(legal_moves(&crate::board::position::startpos())[0]),
                Score::Cp(20),
            )],
        };
        let sample = Sample::from_record(&record, &TeacherParams::default(), Encoding::Facts)
            .unwrap()
            .unwrap();
        let batch = collate(&[sample], Encoding::Facts, &Device::Cpu).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(
            batch.planes.dims(),
            &[1, Encoding::Facts.planes(), BOARD_SQUARES]
        );
        assert_eq!(batch.legal[0].len(), 20);
        assert_eq!(batch.target[0].len(), 20);
        assert_eq!(batch.target[0].iter().filter(|p| **p > 0.0).count(), 1);
        assert!((batch.target[0].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod mirror_tests {
    use super::*;

    #[test]
    fn the_mirror_keeps_even_samples_and_rotates_the_odd_ones() {
        let device = Device::Cpu;
        let position = from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let legal: Vec<MoveIndex> = legal_moves(&position)
            .iter()
            .map(|mv| move_index(*mv))
            .collect();
        let planes = Tensor::from_vec(
            [
                encode(&position, Encoding::Facts),
                encode(&position, Encoding::Facts),
            ]
            .concat(),
            (2, Encoding::Facts.planes(), BOARD_SQUARES),
            &device,
        )
        .unwrap();
        let batch = Batch {
            planes,
            legal: vec![legal.clone(), legal.clone()],
            target: vec![vec![0.5; legal.len()], vec![0.5; legal.len()]],
            value: vec![0.25, 0.25],
            positions: vec![position.clone(), position.clone()],
        };

        let mirrored = batch.mirrored(Encoding::Facts).unwrap();
        assert_eq!(mirrored.positions[0], position, "even sample untouched");
        assert_eq!(mirrored.value[0], 0.25);
        assert_eq!(
            mirrored.positions[1],
            mirror180(&position).unwrap(),
            "odd sample rotated"
        );
        assert_eq!(mirrored.value[1], -0.25, "the side to move changed");
        assert_eq!(
            mirrored.legal[1],
            legal.iter().copied().map(mirror_index).collect::<Vec<_>>()
        );
        assert_eq!(mirrored.target[1], vec![0.5; legal.len()]);
    }
}
