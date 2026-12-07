//! The teacher: Stockfish, and the distribution it induces over moves.

pub mod distribution;
pub mod uci;

pub use distribution::{
    Score, TeacherParams, VALUE_SCALE_CP, centipawns, distribution, value_target,
};
pub use uci::Stockfish;
