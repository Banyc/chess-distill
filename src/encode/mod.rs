//! A position as a dense tensor.
//!
//! The encoder is a fixed, hand-written feature map: 26 planes of 64 values,
//! one per square. Nothing is learned here; the first layer of the model is a
//! linear projection of the 26 values at each square.

pub mod planes;

pub use planes::{NUM_PLANES, encode};
