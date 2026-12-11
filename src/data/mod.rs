//! Training data: shards of positions with the teacher's scores.
//!
//! A shard is written by [`generate`], read by [`loader`], and carries the
//! teacher parameters in its header so the target distribution can be
//! recomputed (and re-tempered) at training time.

pub mod gap;
pub mod generate;
pub mod loader;
pub mod sample;
pub mod shard;

pub use gap::{GapSummary, teacher_gap};
pub use generate::{GenerateConfig, generate};
pub use loader::Batcher;
pub use sample::{Batch, Sample};
pub use shard::{ShardHeader, ShardReader, ShardRecord, ShardWriter};
