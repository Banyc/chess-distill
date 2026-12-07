//! The teacher: Stockfish, and the distribution it induces over moves.

pub mod distribution;
pub mod uci;

pub use distribution::{Score, TeacherParams, centipawns, distribution};
pub use uci::Stockfish;
