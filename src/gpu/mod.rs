//! The network on burn's Vulkan backend.
//!
//! Enabled by the `gpu` feature. The candle path stays the default build; this
//! one exists to run the same checkpoint and the same shards on the GPU, so the
//! two can be compared number for number.

pub mod eval;
pub mod model;
pub mod train;

pub use eval::score;
pub use model::{LegalLogits, Net};
