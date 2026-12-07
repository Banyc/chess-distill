//! A position and its teacher target.

use anyhow::{Context, Result, bail};
use candle_core::{Device, Tensor};

use crate::board::mv::index as move_index;
use crate::board::position::{from_fen, legal_moves};
use crate::board::{MoveIndex, POLICY_SIZE};
use crate::encode::encode;
use crate::encode::planes::{BOARD_SQUARES, ENCODED_SIZE, NUM_PLANES};
use crate::teacher::{TeacherParams, distribution};

use super::shard::ShardRecord;

/// One training example: the planes, the legal move mask (as indices) and the
/// sparse teacher distribution.
#[derive(Debug, Clone)]
pub struct Sample {
    /// Position planes, flattened as `NUM_PLANES × 64`.
    pub planes: Vec<f32>,
    /// Indices of the legal moves.
    pub legal: Vec<MoveIndex>,
    /// Teacher probability per move index; sums to 1.
    pub target: Vec<(MoveIndex, f32)>,
}

impl Sample {
    /// Builds a sample from a shard record.
    ///
    /// Returns `None` for a position with no legal move: a finished game has no
    /// move to distil.
    pub fn from_record(record: &ShardRecord, params: &TeacherParams) -> Result<Option<Self>> {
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
        Ok(Some(Self {
            planes: encode(&position),
            legal,
            target,
        }))
    }
}

/// A batch of samples as tensors.
#[derive(Debug)]
pub struct Batch {
    /// Position planes, `[batch, NUM_PLANES, 64]`.
    pub planes: Tensor,
    /// Legal move mask, `[batch, POLICY_SIZE]`, 1 for legal indices.
    pub mask: Tensor,
    /// Teacher distribution, `[batch, POLICY_SIZE]`, zero outside the target.
    pub target: Tensor,
}

impl Batch {
    /// Number of samples.
    pub fn len(&self) -> usize {
        self.mask.dims()[0]
    }

    /// Whether the batch holds no sample.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Stacks samples into tensors on `device`.
pub fn collate(samples: &[Sample], device: &Device) -> Result<Batch> {
    if samples.is_empty() {
        bail!("cannot collate an empty batch");
    }
    let batch = samples.len();
    let mut planes = Vec::with_capacity(batch * ENCODED_SIZE);
    let mut mask = vec![0f32; batch * POLICY_SIZE];
    let mut target = vec![0f32; batch * POLICY_SIZE];

    for (row, sample) in samples.iter().enumerate() {
        if sample.planes.len() != ENCODED_SIZE {
            bail!(
                "sample has {} plane values, expected {ENCODED_SIZE}",
                sample.planes.len()
            );
        }
        planes.extend_from_slice(&sample.planes);
        for index in &sample.legal {
            mask[row * POLICY_SIZE + *index as usize] = 1.0;
        }
        for (index, probability) in &sample.target {
            target[row * POLICY_SIZE + *index as usize] = *probability;
        }
    }

    Ok(Batch {
        planes: Tensor::from_vec(planes, (batch, NUM_PLANES, BOARD_SQUARES), device)
            .context("planes tensor")?,
        mask: Tensor::from_vec(mask, (batch, POLICY_SIZE), device).context("mask tensor")?,
        target: Tensor::from_vec(target, (batch, POLICY_SIZE), device).context("target tensor")?,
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
        let sample = Sample::from_record(&record, &TeacherParams::default())
            .unwrap()
            .unwrap();
        assert_eq!(sample.planes.len(), ENCODED_SIZE);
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
        assert!(Sample::from_record(&record, &TeacherParams::default()).is_err());
    }

    #[test]
    fn collate_masks_match_the_legal_moves() {
        let record = ShardRecord {
            fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".to_string(),
            moves: vec![(
                move_index(legal_moves(&crate::board::position::startpos())[0]),
                Score::Cp(20),
            )],
        };
        let sample = Sample::from_record(&record, &TeacherParams::default())
            .unwrap()
            .unwrap();
        let batch = collate(&[sample], &Device::Cpu).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.planes.dims(), &[1, NUM_PLANES, BOARD_SQUARES]);
        assert_eq!(batch.mask.dims(), &[1, POLICY_SIZE]);
        let mask = batch.mask.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(mask.iter().filter(|v| **v == 1.0).count(), 20);
        let target = batch
            .target
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(target.iter().filter(|v| **v > 0.0).count(), 1);
        assert!((target.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
