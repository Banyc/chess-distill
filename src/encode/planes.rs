//! Position planes.
//!
//! Planes are indexed `plane * 64 + square`, with `square = file + 8 * rank`
//! (`a1` = 0, `h1` = 7, `a2` = 8, `h8` = 63).
//!
//! | planes | content |
//! |--------|---------|
//! | 0–5    | white pawn, knight, bishop, rook, queen, king |
//! | 6–11   | black pawn, knight, bishop, rook, queen, king |
//! | 12     | side to move: 1 for white, 0 for black |
//! | 13–16  | castling rights: white kingside, white queenside, black kingside, black queenside |
//! | 17–24  | en passant file, one-hot; all zero when the position has no en passant square |
//! | 25     | halfmove clock / 100, capped at 1 |
//!
//! Piece planes are one-hot, so piece placement is recovered exactly. The en
//! passant square is stored as its file; its rank follows from the side to move.
//! The halfmove clock is the one lossy field: everything past 100 is capped.

use shakmaty::{CastlingSide, Color, Position as _, Role, Square};

use crate::board::Position;

/// Total number of planes.
pub const NUM_PLANES: usize = 26;
/// Squares on the board.
pub const BOARD_SQUARES: usize = 64;
/// Plane of the side-to-move bit.
pub const PLANE_TURN: usize = 12;
/// First castling-rights plane.
pub const PLANE_CASTLING: usize = 13;
/// First en passant file plane.
pub const PLANE_EP: usize = 17;
/// Plane of the halfmove clock.
pub const PLANE_HALFMOVE: usize = 25;
/// Values in an encoded position.
pub const ENCODED_SIZE: usize = NUM_PLANES * BOARD_SQUARES;

/// Encodes `pos` into a fresh `NUM_PLANES × 64` buffer.
pub fn encode(pos: &Position) -> Vec<f32> {
    let mut out = vec![0.0; ENCODED_SIZE];
    encode_into(pos, &mut out);
    out
}

/// Encodes `pos` into `out`, which must hold [`ENCODED_SIZE`] values.
pub fn encode_into(pos: &Position, out: &mut [f32]) {
    assert_eq!(
        out.len(),
        ENCODED_SIZE,
        "planes buffer has the wrong length"
    );
    out.fill(0.0);

    let board = pos.board();
    for square in Square::ALL {
        let Some(piece) = board.piece_at(square) else {
            continue;
        };
        let plane = piece_plane(piece.color, piece.role);
        out[plane * BOARD_SQUARES + u32::from(square) as usize] = 1.0;
    }

    if pos.turn() == Color::White {
        out[PLANE_TURN * BOARD_SQUARES..(PLANE_TURN + 1) * BOARD_SQUARES].fill(1.0);
    }

    let castles = pos.castles();
    for (offset, (color, side)) in [
        (Color::White, CastlingSide::KingSide),
        (Color::White, CastlingSide::QueenSide),
        (Color::Black, CastlingSide::KingSide),
        (Color::Black, CastlingSide::QueenSide),
    ]
    .into_iter()
    .enumerate()
    {
        if castles.has(color, side) {
            let plane = PLANE_CASTLING + offset;
            out[plane * BOARD_SQUARES..(plane + 1) * BOARD_SQUARES].fill(1.0);
        }
    }

    if let Some(ep) = pos.maybe_ep_square() {
        let file = u32::from(ep) as usize % 8;
        out[(PLANE_EP + file) * BOARD_SQUARES..(PLANE_EP + file + 1) * BOARD_SQUARES].fill(1.0);
    }

    let halfmove = (pos.halfmoves() as f32 / 100.0).min(1.0);
    out[PLANE_HALFMOVE * BOARD_SQUARES..(PLANE_HALFMOVE + 1) * BOARD_SQUARES].fill(halfmove);
}

/// Plane of a piece: white pieces first, then black, each ordered
/// pawn, knight, bishop, rook, queen, king.
pub fn piece_plane(color: Color, role: Role) -> usize {
    let color = match color {
        Color::White => 0,
        Color::Black => 1,
    };
    color * 6 + role_offset(role)
}

fn role_offset(role: Role) -> usize {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position::{from_fen, startpos};

    #[test]
    fn startpos_planes_are_piece_planes_only() {
        let planes = encode(&startpos());

        // h1 rook.
        assert_eq!(planes[3 * 64 + 7], 1.0, "h1 is a white rook");
        assert_eq!(planes[5 * 64 + 4], 1.0, "e1 is the white king");
        assert_eq!(planes[5 * 64], 0.0, "a1 is not the white king");
        // Black king on e8.
        assert_eq!(planes[11 * 64 + 60], 1.0, "e8 is a black king");
        // Side to move and castling.
        assert!(
            planes[PLANE_TURN * 64..(PLANE_TURN + 1) * 64]
                .iter()
                .all(|v| *v == 1.0)
        );
        assert!(
            planes[PLANE_CASTLING * 64..(PLANE_CASTLING + 4) * 64]
                .iter()
                .all(|v| *v == 1.0)
        );
        // No en passant, no halfmove progress.
        assert!(
            planes[PLANE_EP * 64..(PLANE_EP + 8) * 64]
                .iter()
                .all(|v| *v == 0.0)
        );
        assert!(planes[PLANE_HALFMOVE * 64..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn en_passant_marks_exactly_its_file() {
        for (fen, file) in [
            ("4k3/8/8/pP6/8/8/8/4K3 w - a6 0 2", 0),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", 3),
            ("4k3/8/8/6Pp/8/8/8/4K3 w - h6 0 2", 7),
        ] {
            let planes = encode(&from_fen(fen).unwrap());
            for f in 0..8 {
                let plane = PLANE_EP + f;
                let value = planes[plane * 64];
                assert_eq!(value, if f == file { 1.0 } else { 0.0 }, "{fen}: file {f}");
            }
        }
    }

    #[test]
    fn black_to_move_clears_the_turn_plane() {
        let pos = from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert!(
            encode(&pos)[PLANE_TURN * 64..(PLANE_TURN + 1) * 64]
                .iter()
                .all(|v| *v == 0.0)
        );
    }

    #[test]
    fn halfmove_clock_is_normalized() {
        let pos = from_fen("8/8/8/8/8/8/8/K6k b - - 55 100").unwrap();
        let planes = encode(&pos);
        let value = planes[PLANE_HALFMOVE * 64];
        assert!((value - 0.55).abs() < 1e-6, "halfmove plane is {value}");
    }
}
