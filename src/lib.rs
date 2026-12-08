//! A chess move policy trained by distillation from Stockfish.
//!
//! The pipeline has four stages, each in its own module:
//!
//! - [`board`] — positions (Shakmaty) and the integer index that names a move.
//! - [`encode`] — a position as a `NUM_PLANES × 64` tensor.
//! - [`teacher`] — Stockfish over UCI, and its MultiPV scores turned into a
//!   probability distribution over moves.
//! - [`model`] — a transformer encoder that maps planes to one logit per move
//!   index; [`train`] minimizes the cross entropy between the teacher
//!   distribution and the softmax over legal moves; [`data`] produces and
//!   reads the training shards; [`play`] serves the trained net over UCI.
//!
//! [`docs/design.md`](https://github.com/Banyc/chess-distill/blob/main/docs/design.md)
//! holds the tensor shapes and the on-disk format.

pub mod board;
pub mod data;
pub mod encode;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod model;
pub mod play;
pub mod plot;
pub mod rng;
pub mod teacher;
pub mod train;

use anyhow::{Result, bail};
use candle_core::Device;

/// Resolves a `--device` argument.
///
/// `cuda` and `metal` need the matching Candle backend compiled in; without it
/// the constructor reports that the backend is unavailable.
pub fn parse_device(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "cuda:0" => Ok(Device::new_cuda(0)?),
        "metal" => Ok(Device::new_metal(0)?),
        other => bail!("unknown device `{other}` (expected cpu, cuda or metal)"),
    }
}
