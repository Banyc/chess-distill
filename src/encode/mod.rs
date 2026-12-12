//! A position as a dense tensor.
//!
//! The encoder is a hand-written feature map: one plane of 64 values per square.
//! Two encodings are written. `placement` carries where the pieces are and the
//! rules state that goes with them — 26 planes. `facts` adds one ply of what is
//! already true of those pieces — attacks, pawn attacks, mobility, threats,
//! material — for 34. Nothing is learned here; the first layer of the model is a
//! linear projection of the plane values at each square.

pub mod groups;
pub mod planes;

pub use planes::{ALL_PLANES, Encoding, PLACEMENT_PLANES, encode, encode_into};
