//! The integer index that names a move.
//!
//! A chess move is fully identified by its origin square, its destination
//! square and, for the four pawn moves onto the last rank, the piece it
//! promotes to. The index packs those three facts into one `u16`:
//!
//! ```text
//! index = ((origin * 64) + destination) * 5 + promotion
//! ```
//!
//! so the policy head has `64 * 64 * 5 = 20480` outputs. Most combinations are
//! not legal in a given position; the training and playing code keeps a mask
//! of the legal indices and ignores the rest.
//!
//! Castling is indexed by the king's origin and the king's destination
//! (`e1g1`, `e1c1`, `e8g8`, `e8c8`), the same squares UCI names for the move.
//! That keeps the index identical to the UCI move text and cannot collide with
//! a normal king move, which only reaches an adjacent square.

use shakmaty::{File, Move, Role, Square};

use super::position::{Position, legal_moves};

/// Promotion is the fastest varying part of the index.
pub const PROMOTION_COUNT: usize = 5;
/// Number of policy outputs.
pub const POLICY_SIZE: usize = 64 * 64 * PROMOTION_COUNT;
/// Index of a move into the policy output.
pub type MoveIndex = u16;

const PROMOTION_ROLES: [Option<Role>; PROMOTION_COUNT] = [
    None,
    Some(Role::Knight),
    Some(Role::Bishop),
    Some(Role::Rook),
    Some(Role::Queen),
];

/// The square the moving piece leaves.
pub fn origin(mv: Move) -> Square {
    mv.from().expect("every standard-chess move has an origin")
}

/// The square the moving piece arrives on.
///
/// For castling this is the king's destination, not the rook square that
/// [`Move::to`] reports.
pub fn destination(mv: Move) -> Square {
    match mv {
        Move::Castle { king, rook } => {
            let file = if rook.file() > king.file() {
                File::G
            } else {
                File::C
            };
            Square::from_coords(file, king.rank())
        }
        _ => mv.to(),
    }
}

/// The index of `mv`, independent of the position it is played in.
pub fn index(mv: Move) -> MoveIndex {
    let origin = u32::from(origin(mv));
    let destination = u32::from(destination(mv));
    let promotion = promotion_index(mv.promotion()) as u32;
    ((origin * 64 + destination) * PROMOTION_COUNT as u32 + promotion) as MoveIndex
}

/// The same move under the 180° rotation: both squares mirrored, the promotion
/// role unchanged. It is its own inverse.
pub fn mirror_index(index: MoveIndex) -> MoveIndex {
    const SQUARES: u16 = 64;
    let promotion = index % PROMOTION_COUNT as u16;
    let pair = index / PROMOTION_COUNT as u16;
    let from = pair / SQUARES;
    let to = pair % SQUARES;
    ((SQUARES - 1 - from) * SQUARES + (SQUARES - 1 - to)) * PROMOTION_COUNT as u16 + promotion
}

/// Position of a promotion role in the index's fastest varying axis.
pub fn promotion_index(role: Option<Role>) -> usize {
    match role {
        None => 0,
        Some(Role::Knight) => 1,
        Some(Role::Bishop) => 2,
        Some(Role::Rook) => 3,
        Some(Role::Queen) => 4,
        Some(other) => unreachable!("{other:?} cannot be a promotion role"),
    }
}

/// The role a promotion index stands for, `None` for a non-promotion move.
pub fn promotion_role(index: usize) -> Option<Role> {
    PROMOTION_ROLES[index]
}

/// The legal moves of `pos` with their indices.
pub fn legal_table(pos: &Position) -> Vec<(MoveIndex, Move)> {
    legal_moves(pos)
        .into_iter()
        .map(|mv| (index(mv), mv))
        .collect()
}

/// The legal move `index` names, if any.
pub fn lookup(index: MoveIndex, legals: &[Move]) -> Option<Move> {
    legals.iter().copied().find(|mv| self::index(*mv) == index)
}

/// The UCI text of `mv`, e.g. `e2e4`, `e7e8q`, `e1g1`.
pub fn to_uci(mv: Move) -> String {
    let mut uci = format!("{}{}", origin(mv), destination(mv));
    if let Some(role) = mv.promotion() {
        uci.push(promotion_char(role));
    }
    uci
}

/// The legal move named by a UCI move string, if the position allows it.
pub fn lookup_uci(legals: &[Move], uci: &str) -> Option<Move> {
    let (origin, destination, promotion) = parse_uci(uci)?;
    legals.iter().copied().find(|mv| {
        self::origin(*mv) == origin
            && self::destination(*mv) == destination
            && mv.promotion() == promotion
    })
}

/// Splits a UCI move into origin, destination and promotion role.
pub fn parse_uci(uci: &str) -> Option<(Square, Square, Option<Role>)> {
    let bytes = uci.as_bytes();
    if !(bytes.len() == 4 || bytes.len() == 5) {
        return None;
    }
    let origin = Square::from_ascii(&bytes[0..2]).ok()?;
    let destination = Square::from_ascii(&bytes[2..4]).ok()?;
    let promotion = match bytes.get(4) {
        None => None,
        Some(b'n') => Some(Role::Knight),
        Some(b'b') => Some(Role::Bishop),
        Some(b'r') => Some(Role::Rook),
        Some(b'q') => Some(Role::Queen),
        Some(_) => return None,
    };
    Some((origin, destination, promotion))
}

fn promotion_char(role: Role) -> char {
    match role {
        Role::Knight => 'n',
        Role::Bishop => 'b',
        Role::Rook => 'r',
        Role::Queen => 'q',
        _ => unreachable!("{role:?} cannot be a promotion role"),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::board::position::{from_fen, startpos};

    #[test]
    fn policy_size_fits_the_index_type() {
        assert!(POLICY_SIZE <= MoveIndex::MAX as usize);
    }

    #[test]
    fn startpos_has_twenty_distinct_indices() {
        let table = legal_table(&startpos());
        assert_eq!(table.len(), 20);
        let unique: HashSet<MoveIndex> = table.iter().map(|(i, _)| *i).collect();
        assert_eq!(unique.len(), 20);
        assert!(unique.iter().all(|i| (*i as usize) < POLICY_SIZE));
    }

    #[test]
    fn indices_roundtrip_through_the_table() {
        let pos = from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
        let legals = legal_moves(&pos);
        for mv in &legals {
            let found = lookup(index(*mv), &legals).expect("index must resolve");
            assert_eq!(index(found), index(*mv));
            assert_eq!(to_uci(found), to_uci(*mv));
        }
    }

    #[test]
    fn castling_uses_the_king_destination() {
        let pos = from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let legals = legal_moves(&pos);
        let castle = lookup_uci(&legals, "e1g1").expect("kingside castle");
        assert!(matches!(castle, Move::Castle { .. }));
        // Shakmaty names the rook square; the index names the king's.
        assert_eq!(castle.to(), Square::H1);
        assert_eq!(destination(castle), Square::G1);
        assert_eq!(to_uci(castle), "e1g1");
        assert_eq!(lookup(index(castle), &legals), Some(castle));
        assert_eq!(
            lookup_uci(&legals, "e1c1").map(to_uci).as_deref(),
            Some("e1c1")
        );
    }

    #[test]
    fn promotion_lands_on_the_last_rank() {
        let pos = from_fen("8/P7/8/8/8/8/8/K6k w - - 0 1").unwrap();
        let legals = legal_moves(&pos);
        let promos: HashSet<char> = legals
            .iter()
            .filter(|mv| mv.promotion().is_some())
            .map(|mv| to_uci(*mv).pop().unwrap())
            .collect();
        assert_eq!(promos, HashSet::from(['n', 'b', 'r', 'q']));
        let queen = lookup_uci(&legals, "a7a8q").expect("queen promotion");
        assert_eq!(queen.promotion(), Some(Role::Queen));
        assert_eq!(promotion_index(Some(Role::Queen)), 4);
        assert_eq!(promotion_role(4), Some(Role::Queen));
        assert_eq!(promotion_role(0), None);
    }

    #[test]
    fn rejects_malformed_uci() {
        assert!(parse_uci("e2e").is_none());
        assert!(parse_uci("e2e4x").is_none());
        assert!(parse_uci("z2e4").is_none());
        assert!(parse_uci("e2e4k").is_none());
        assert_eq!(
            parse_uci("a7a8q"),
            Some((Square::A7, Square::A8, Some(Role::Queen)))
        );
    }
}

#[cfg(test)]
mod mirror_tests {
    use super::*;

    #[test]
    fn the_mirror_index_rotates_both_squares_and_is_its_own_inverse() {
        // e2e4 is 3980; the same move for the other side is e7e5, 16495.
        assert_eq!(mirror_index(3980), 16495);
        for index in [0u16, 1, 4, 5, 3980, 16495, 20_479] {
            assert_eq!(mirror_index(mirror_index(index)), index, "index {index}");
        }
    }
}
