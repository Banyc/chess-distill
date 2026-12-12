//! Standard-chess positions.
//!
//! Every rule decision (legal move generation, castling rights, en passant,
//! checkmate, stalemate) is delegated to Shakmaty so that the network never
//! sees an illegal move and the teacher is asked about a legal position.

use anyhow::{Context, Result};
use shakmaty::{
    Bitboard, Board, CastlingMode, Chess, EnPassantMode, FromSetup, Move, Outcome, Piece,
    Position as _, Setup, Square,
};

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

/// The position rotated 180° with the colours swapped, when that is exact.
///
/// The transform leaves the teacher's scores unchanged, sends a move
/// `(from, to, promotion)` to `(63 - from, 63 - to, promotion)`, and negates the
/// value because the side to move changes; the en passant square rotates with
/// the board and the halfmove clock is untouched.
///
/// It returns `None` when the position holds a castling right. Standard chess
/// only castles from the e-file and the rotation moves the king off it — e1
/// lands on d8 — so no right survives the transform, and those positions are
/// left unmirrored rather than mirrored into a position the rules do not allow.
pub fn mirror180(pos: &Position) -> Option<Position> {
    if !pos.castles().castling_rights().is_empty() {
        return None;
    }
    let setup = pos.to_setup(EnPassantMode::Always);

    let mut rotated = setup.board.clone();
    rotated.flip_horizontal();
    rotated.flip_vertical();
    let mut board = Board::empty();
    for square in Square::ALL {
        if let Some(piece) = rotated.piece_at(square) {
            board.set_piece_at(
                square,
                Piece {
                    color: !piece.color,
                    role: piece.role,
                },
            );
        }
    }

    let mirrored = Setup {
        board,
        promoted: Bitboard::EMPTY,
        pockets: None,
        turn: !setup.turn,
        castling_rights: Bitboard::EMPTY,
        ep_square: setup.ep_square.map(rotate_square),
        remaining_checks: None,
        halfmoves: setup.halfmoves,
        fullmoves: setup.fullmoves,
    };
    Chess::from_setup(mirrored, CastlingMode::Standard).ok()
}

fn rotate_square(square: Square) -> Square {
    Square::new(63 - u32::from(square))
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

#[cfg(test)]
mod mirror_tests {
    use super::*;

    #[test]
    fn a_position_with_a_castling_right_is_not_mirrored() {
        // The rotation sends e1 to d8, so no castling right can survive it and
        // those positions are reported as unmirrorable instead.
        assert_eq!(mirror180(&startpos()), None);
        assert_eq!(
            mirror180(&from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap()),
            None
        );
    }

    #[test]
    fn every_piece_lands_on_the_far_square() {
        // White king e1 (4) goes to d8 as a black king; black king e8 (60) goes
        // to d1 as a white king; the side to move flips.
        let position = from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mirrored = mirror180(&position).unwrap();
        assert_eq!(to_fen(&mirrored), "3k4/8/8/8/8/8/8/3K4 b - - 0 1");
    }

    #[test]
    fn the_mirror_maps_the_legal_moves_onto_the_mirrored_boards_moves() {
        // Exactness for the target indices: the image of a position's legal
        // moves under the index mirror is exactly the mirrored position's own
        // legal moves, so a mirrored sample's target rows stay attached to the
        // moves they score.
        use crate::board::mv::{MoveIndex, index, mirror_index};
        for fen in [
            // A hand-checked one: white king e1, white pawn e2, black king e8.
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - - 0 2",
        ] {
            let position = from_fen(fen).unwrap();
            let mirrored = mirror180(&position).unwrap();
            let mut image: Vec<MoveIndex> = legal_moves(&position)
                .iter()
                .map(|mv| mirror_index(index(*mv)))
                .collect();
            let mut theirs: Vec<MoveIndex> = legal_moves(&mirrored)
                .iter()
                .map(|mv| index(*mv))
                .collect();
            image.sort_unstable();
            theirs.sort_unstable();
            assert_eq!(image, theirs, "{fen}");
        }
    }

    #[test]
    fn the_mirror_is_its_own_inverse() {
        for fen in [
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - - 0 2",
        ] {
            let position = from_fen(fen).unwrap();
            let back = mirror180(&mirror180(&position).unwrap()).unwrap();
            assert_eq!(to_fen(&position), to_fen(&back), "{fen}");
        }
    }
}
