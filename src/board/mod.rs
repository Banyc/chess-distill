//! Positions and moves.
//!
//! [`position`] wraps the standard-chess type of Shakmaty, which owns rule
//! legality (castling rights, en passant, checks, promotions). [`mv`] assigns
//! each legal move the index that the policy head predicts.

pub mod mv;
pub mod position;

pub use mv::{MoveIndex, POLICY_SIZE};
pub use position::Position;
