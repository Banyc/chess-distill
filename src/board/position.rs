//! Standard-chess positions.
//!
//! Every rule decision (legal move generation, castling rights, en passant,
//! checkmate, stalemate) is delegated to Shakmaty so that the network never
//! sees an illegal move and the teacher is asked about a legal position.

use anyhow::{Context, Result};
use shakmaty::{CastlingMode, Chess, EnPassantMode, Move, Outcome, Position as _};

/// A standard-chess position with side to move, castling rights and counters.
pub type Position = Chess;

/// The initial position.
pub fn startpos() -> Position {
    Chess::default()
}

/// Parses a FEN string.
pub fn from_fen(fen: &str) -> Result<Position> {
    let fen = shakmaty::fen::Fen::from_ascii(fen.as_bytes())
        .with_context(|| format!("invalid FEN `{fen}`"))?;
    fen.into_position(CastlingMode::Standard)
        .context("FEN does not describe a legal position")
}

/// Renders a position as FEN, with the en passant square only when a capture is
/// available.
pub fn to_fen(pos: &Position) -> String {
    shakmaty::fen::Fen::from_position(pos, EnPassantMode::Legal).to_string()
}

/// Every legal move in the position.
pub fn legal_moves(pos: &Position) -> Vec<Move> {
    pos.legal_moves().iter().copied().collect()
}

/// Applies a move that is legal in `pos`.
pub fn play(pos: &Position, mv: Move) -> Result<Position> {
    Ok(pos.clone().play(mv)?)
}

/// Whether the game has ended (checkmate, stalemate, repetition or material).
pub fn is_over(pos: &Position) -> bool {
    !matches!(pos.outcome(), Outcome::Unknown)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perft(pos: &Position, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut nodes = 0;
        for mv in legal_moves(pos) {
            nodes += perft(&play(pos, mv).unwrap(), depth - 1);
        }
        nodes
    }

    #[test]
    fn startpos_perft() {
        let pos = startpos();
        assert_eq!(perft(&pos, 1), 20);
        assert_eq!(perft(&pos, 2), 400);
        assert_eq!(perft(&pos, 3), 8_902);
    }

    #[test]
    fn fen_roundtrip() {
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        assert_eq!(to_fen(&from_fen(fen).unwrap()), fen);
        assert_eq!(
            to_fen(&startpos()),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        );
    }

    #[test]
    fn terminal_positions_are_detected() {
        let mate =
            from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3").unwrap();
        assert!(is_over(&mate));
        assert!(legal_moves(&mate).is_empty());
        assert!(!is_over(&startpos()));
    }
}
