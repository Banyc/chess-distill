//! The optional plane groups: what one ply of facts does not already say.
//!
//! Each group is appended after the base planes and selected by the encoding,
//! so an arm tests one group at a time against the same 34. Everything here is
//! computed from the position: no search, no model.

use shakmaty::{Bitboard, Color, Position as _, Role, Square, attacks};

use crate::board::Position;

use super::planes::BOARD_SQUARES;

/// Pawn values for the exchange evaluation, in pawns.
fn piece_value(role: Role) -> f32 {
    match role {
        Role::Pawn => 1.0,
        Role::Knight | Role::Bishop => 3.0,
        Role::Rook => 5.0,
        Role::Queen => 9.0,
        Role::King => 100.0,
    }
}

/// The side-to-move's pieces that cannot leave their own king's line: the
/// pieces pinned to it by an enemy slider, with nothing of either colour between.
pub fn pins(pos: &Position) -> Bitboard {
    let board = pos.board();
    let turn = pos.turn();
    let Some(king) = board.king_of(turn) else {
        return Bitboard::EMPTY;
    };
    let own = board.by_color(turn);
    let sliders = board.by_color(!turn) & (board.rooks_and_queens() | board.bishops_and_queens());
    let mut pinned = Bitboard::EMPTY;
    for slider in sliders {
        let Some(piece) = board.piece_at(slider) else {
            continue;
        };
        // Aligned, and nothing else on the line except the blocker.
        if !attacks::ray(king, slider).contains(slider) {
            continue;
        }
        let between = attacks::between(king, slider) & board.occupied();
        if between.count() != 1 {
            continue;
        }
        let Some(blocker) = between.first() else {
            continue;
        };
        if !own.contains(blocker) {
            continue;
        }
        let orthogonal = king.file() == slider.file() || king.rank() == slider.rank();
        let allowed = if orthogonal { Role::Rook } else { Role::Bishop };
        if piece.role == allowed || piece.role == Role::Queen {
            pinned |= Bitboard::from_square(blocker);
        }
    }
    pinned
}

/// Whether the side to move is in check.
pub fn in_check(pos: &Position) -> bool {
    !pos.checkers().is_empty()
}

/// The side-to-move pieces whose departure would uncover a check: each one is
/// the only piece between one of its own sliders and the opposing king.
///
/// Moving such a piece without moving the king to safety gives check, so the
/// plane is the discovered-check half of the check geometry: `checking_squares`
/// says where a check comes from, this says which move opens one.
pub fn discovered_checkers(pos: &Position) -> Bitboard {
    let board = pos.board();
    let turn = pos.turn();
    let Some(king) = board.king_of(!turn) else {
        return Bitboard::EMPTY;
    };
    let own = board.by_color(turn);
    let sliders = own & (board.rooks_and_queens() | board.bishops_and_queens());
    let mut uncover = Bitboard::EMPTY;
    for slider in sliders {
        let Some(piece) = board.piece_at(slider) else {
            continue;
        };
        if !attacks::ray(king, slider).contains(slider) {
            continue;
        }
        let between = attacks::between(king, slider) & board.occupied();
        if between.count() != 1 {
            continue;
        }
        let Some(blocker) = between.first() else {
            continue;
        };
        if !own.contains(blocker) {
            continue;
        }
        // The slider has to be able to reach the king along that line: a rook
        // on a diagonal does not discover anything.
        let orthogonal = king.file() == slider.file() || king.rank() == slider.rank();
        let allowed = if orthogonal { Role::Rook } else { Role::Bishop };
        if piece.role == allowed || piece.role == Role::Queen {
            uncover |= Bitboard::from_square(blocker);
        }
    }
    uncover
}

/// The squares from which the opposing king is attacked: the rook, bishop,
/// knight, pawn and king geometry around it, cut by the current blockers.
///
/// This is the zone a check has to come from, not the set of moves that would
/// give one: a move can only give check from a square in this zone, and the
/// plane says where those squares are without playing every move.
pub fn checking_squares(pos: &Position) -> Bitboard {
    let board = pos.board();
    let Some(king) = board.king_of(!pos.turn()) else {
        return Bitboard::EMPTY;
    };
    let occupied = board.occupied();
    attacks::rook_attacks(king, occupied)
        | attacks::bishop_attacks(king, occupied)
        | attacks::knight_attacks(king)
        | attacks::king_attacks(king)
        | attacks::pawn_attacks(!pos.turn(), king)
}

/// `color`'s king zone pressure: the squares from which the opponent attacks
/// the king's 3x3 box, minus the squares from which `color` defends it, over 8.
pub fn king_pressure(pos: &Position, color: Color) -> f32 {
    let board = pos.board();
    let Some(king) = board.king_of(color) else {
        return 0.0;
    };
    let zone = attacks::king_attacks(king) | Bitboard::from_square(king);
    let occupied = board.occupied();
    let mut enemy = Bitboard::EMPTY;
    let mut defenders = Bitboard::EMPTY;
    for square in zone {
        enemy |= board.attacks_to(square, !color, occupied);
        defenders |= board.attacks_to(square, color, occupied);
    }
    ((enemy.count() as f32 - defenders.count() as f32) / 8.0).clamp(-1.0, 1.0)
}

/// The swap-list value, in tenths, of the exchange that starts when the side to
/// move captures on a square, per square; zero where there is no capture.
///
/// The loop takes the least valuable attacker each time, up to eight plies, so
/// it is a bounded static exchange and not a search.
pub fn see_swing(pos: &Position) -> [f32; BOARD_SQUARES] {
    see_swing_side(pos.board(), pos.turn())
}

fn exchange(board: &shakmaty::Board, square: Square, side: Color) -> f32 {
    // The swap list needs the pieces to move, not just the occupancy: a pawn
    // removed only from `occupied` would still attack the square next ply.
    let mut board = board.clone();
    let mut occupied = board.occupied();
    let mut side = side;
    let mut gain = 0.0f32;
    let mut sign = 1.0f32;
    let mut on_square = board
        .piece_at(square)
        .map_or(0.0, |piece| piece_value(piece.role));
    for _ in 0..8 {
        let attackers = board.attacks_to(square, side, occupied);
        if attackers.is_empty() {
            break;
        }
        let Some((from, role)) = cheapest(&board, attackers, side) else {
            break;
        };
        gain += sign * on_square;
        sign = -sign;
        on_square = piece_value(role);
        let Some(captured) = board.remove_piece_at(from) else {
            break;
        };
        board.set_piece_at(square, captured);
        occupied = board.occupied();
        side = !side;
    }
    gain
}

fn cheapest(board: &shakmaty::Board, attackers: Bitboard, side: Color) -> Option<(Square, Role)> {
    let mut best: Option<(Square, Role)> = None;
    for square in attackers {
        let Some(piece) = board.piece_at(square) else {
            continue;
        };
        if piece.color != side {
            continue;
        }
        if best.is_none_or(|(_, role)| piece_value(piece.role) < piece_value(role)) {
            best = Some((square, piece.role));
        }
    }
    best
}

/// The eight directions a blocker can sit in, as `(file, rank)` steps.
pub const DIRECTIONS: [(i32, i32); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

/// Writes, per direction, the distance from each square to the first occupied
/// square on that line, over seven; zero when the line leaves the board at once.
pub fn write_rays(pos: &Position, out: &mut [f32], base: usize) {
    let occupied = pos.board().occupied();
    for square in Square::ALL {
        let index = square.to_usize();
        let file = (index % 8) as i32;
        let rank = (index / 8) as i32;
        for (direction, (step_file, step_rank)) in DIRECTIONS.iter().enumerate() {
            let (mut file, mut rank) = (file, rank);
            let mut steps = 0u32;
            loop {
                file += step_file;
                rank += step_rank;
                if !(0..8).contains(&file) || !(0..8).contains(&rank) {
                    break;
                }
                steps += 1;
                let at = Square::new((rank * 8 + file) as u32);
                if occupied.contains(at) {
                    break;
                }
            }
            out[(base + direction) * BOARD_SQUARES + square.to_usize()] =
                (steps.min(7) as f32) / 7.0;
        }
    }
}

/// The swap-list value of the exchange a given side starts on a square, per
/// square; zero where that side has no capture there.
fn see_swing_side(board: &shakmaty::Board, side: Color) -> [f32; BOARD_SQUARES] {
    let mut swings = [0.0f32; BOARD_SQUARES];
    for square in Square::ALL {
        let Some(victim) = board.piece_at(square) else {
            continue;
        };
        if victim.color == side || board.attacks_to(square, side, board.occupied()).is_empty() {
            continue;
        }
        swings[square.to_usize()] = (exchange(board, square, side) / 10.0).clamp(-1.0, 1.0);
    }
    swings
}

/// The side-to-move pieces the opponent wins material by taking: the swap list
/// says the exchange is positive for them, so the piece is loose rather than
/// merely attacked.
pub fn hanging(pos: &Position) -> Bitboard {
    let swings = see_swing_side(pos.board(), !pos.turn());
    let mut loose = Bitboard::EMPTY;
    for square in pos.board().by_color(pos.turn()) {
        if swings[square.to_usize()] > 0.0 {
            loose |= Bitboard::from_square(square);
        }
    }
    loose
}

/// Per square, the share of its moves that land on a square the opponent does
/// not attack: mobility a move can actually use, over 27.
pub fn safe_mobility(pos: &Position) -> [f32; BOARD_SQUARES] {
    const MOBILITY_MAX: f32 = 27.0;
    let board = pos.board();
    let occupied = board.occupied();
    let them = !pos.turn();
    let mut safe = [0.0f32; BOARD_SQUARES];
    for mv in crate::board::position::legal_moves(pos) {
        let Some(from) = mv.from() else {
            continue;
        };
        let to = mv.to();
        let landing = Bitboard::from_square(to);
        let attacked = board.attacks_to(to, them, occupied) & !landing;
        let captured = board
            .piece_at(to)
            .map_or(0.0, |piece| piece_value(piece.role));
        if attacked.is_empty() || captured > 0.0 {
            safe[u32::from(from) as usize] =
                (safe[u32::from(from) as usize] + 1.0 / MOBILITY_MAX).min(1.0);
        }
    }
    safe
}

/// Rooks on a file with no pawn of their own: an open file for either side, or a
/// semi-open one.
pub fn rook_files(pos: &Position) -> Bitboard {
    let board = pos.board();
    let mut files = Bitboard::EMPTY;
    for square in board.rooks_and_queens() & board.by_color(pos.turn()) {
        let Some(piece) = board.piece_at(square) else {
            continue;
        };
        if piece.role != Role::Rook {
            continue;
        }
        let file = square.file();
        let own_pawns = board.by_role(Role::Pawn) & board.by_color(pos.turn());
        let clear = own_pawns.into_iter().all(|pawn| pawn.file() != file);
        if clear {
            files |= Bitboard::from_square(square);
        }
    }
    files
}

/// Passed pawns, signed for the side they belong to and scaled by advancement:
/// white positive, black negative, a seventh per rank from home.
pub fn passed_pawns(pos: &Position) -> [f32; BOARD_SQUARES] {
    let board = pos.board();
    let pawns = board.by_role(Role::Pawn);
    let mut out = [0.0f32; BOARD_SQUARES];
    for square in pawns {
        let Some(piece) = board.piece_at(square) else {
            continue;
        };
        let file = i32::try_from(u32::from(square.file())).expect("a file fits");
        let rank = i32::try_from(u32::from(square.rank())).expect("a rank fits");
        let ahead = if piece.color == Color::White {
            rank + 1..8
        } else {
            0..rank
        };
        let mut blocked = false;
        for enemy in board.by_role(Role::Pawn) & board.by_color(!piece.color) {
            let enemy_file = i32::try_from(u32::from(enemy.file())).expect("a file fits");
            let enemy_rank = i32::try_from(u32::from(enemy.rank())).expect("a rank fits");
            if (enemy_file - file).abs() <= 1 && ahead.contains(&enemy_rank) {
                blocked = true;
                break;
            }
        }
        if blocked {
            continue;
        }
        let advancement = if piece.color == Color::White {
            rank
        } else {
            7 - rank
        } as f32
            / 7.0;
        let sign = if piece.color == Color::White {
            1.0
        } else {
            -1.0
        };
        out[square.to_usize()] = sign * advancement;
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position::from_fen;
    use crate::board::position::startpos;

    #[test]
    fn a_piece_with_only_its_king_behind_it_is_pinned() {
        // The white rook on e2 is pinned to the king on e1 by the rook on e8.
        let pos = from_fen("k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1").unwrap();
        let pinned = pins(&pos);
        assert!(pinned.contains(Square::E2), "{pinned:?}");
        assert_eq!(pinned.count(), 1);

        // Without the enemy slider there is no pin.
        let free = from_fen("7k/8/8/8/8/8/4R3/4K3 w - - 0 1").unwrap();
        assert!(pins(&free).is_empty());
    }

    #[test]
    fn a_blocker_of_the_other_colour_is_not_a_pin() {
        // A black knight between the king and the rook breaks the line.
        let pos = from_fen("k3r3/8/8/8/8/8/4n3/4K3 w - - 0 1").unwrap();
        assert!(pins(&pos).is_empty());
    }

    #[test]
    fn check_and_the_squares_that_would_give_it() {
        let quiet = from_fen("3k4/8/8/8/8/8/4R3/4K3 w - - 0 1").unwrap();
        assert!(!in_check(&quiet));
        // The rook on e2 attacks e8 up the open file.
        assert!(checking_squares(&quiet).contains(Square::E8));

        let checked = from_fen("4k3/4R3/8/8/8/8/8/4K3 b - - 0 1").unwrap();
        assert!(in_check(&checked));
    }

    #[test]
    fn a_piece_owning_the_line_to_the_enemy_king_uncoveres_a_check() {
        // A knight on e5 blocks its own rook on e2 from the enemy king on e8:
        // moving it anywhere that keeps the file open discovers check.
        let blocked = from_fen("4k3/8/8/4N3/8/8/4R3/4K3 w - - 0 1").unwrap();
        let uncover = discovered_checkers(&blocked);
        assert!(uncover.contains(Square::E5), "{uncover:?}");
        assert_eq!(uncover.count(), 1);

        // With the slider off the king's line there is nothing to uncover.
        let apart = from_fen("4k3/8/8/8/8/8/R7/4K3 w - - 0 1").unwrap();
        assert!(discovered_checkers(&apart).is_empty());

        // An enemy piece on the line is not ours to move, so it discovers nothing.
        let theirs = from_fen("4k3/8/8/4n3/8/8/4R3/4K3 w - - 0 1").unwrap();
        assert!(discovered_checkers(&theirs).is_empty());

        // A rook that cannot reach the king along that line discovers nothing:
        // here the bishop on f1 shares only a diagonal with the enemy king.
        let diagonal = from_fen("3k4/8/8/8/8/8/3B4/3K4 w - - 0 1").unwrap();
        assert!(discovered_checkers(&diagonal).is_empty());
    }

    #[test]
    fn the_king_zone_pressure_is_signed_for_the_king_it_names() {
        // A lone enemy queen beside the white king presses more than bare kings.
        let quiet = from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let pressed = from_fen("4k3/8/8/8/8/8/3q4/4K3 w - - 0 1").unwrap();
        assert!(
            king_pressure(&pressed, Color::White) > king_pressure(&quiet, Color::White),
            "{} against {}",
            king_pressure(&pressed, Color::White),
            king_pressure(&quiet, Color::White)
        );
        // The black side is the one attacking, so its own box is not pressed.
        assert!(king_pressure(&quiet, Color::Black) <= 0.0);
    }

    #[test]
    fn a_free_capture_is_worth_its_piece_and_a_defended_one_is_not() {
        // The pawn on e6 is undefended: d5 takes it and nothing recaptures.
        let undefended = from_fen("4k3/8/4p3/3P4/8/8/8/4K3 w - - 0 1").unwrap();
        let free = see_swing(&undefended)[Square::E6.to_usize()];

        // The same pawn defended by its king: the exchange comes back roughly even.
        let defended = from_fen("8/4k3/4p3/3P4/8/8/8/4K3 w - - 0 1").unwrap();
        let held = see_swing(&defended)[Square::E6.to_usize()];

        assert!(free > 0.0, "a free capture is worth taking: {free}");
        assert!(
            free > held,
            "a defended capture is worth less: free {free}, held {held}"
        );
    }

    #[test]
    fn the_ray_distance_stops_at_the_first_piece() {
        let pos = startpos();
        let mut out = vec![0.0f32; 8 * BOARD_SQUARES];
        write_rays(&pos, &mut out, 0);
        let north = |square: Square| out[square.to_usize()];
        // e2 north: e3, e4, e5, e6 empty, then the e7 pawn at distance five.
        assert!((north(Square::E2) - 5.0 / 7.0).abs() < 1e-6);
        // a1 west leaves the board at once (direction 4 is -file).
        let west = |square: Square| out[4 * BOARD_SQUARES + square.to_usize()];
        assert_eq!(west(Square::A1), 0.0);
        // h8 north leaves the board at once.
        assert_eq!(north(Square::H8), 0.0);
    }
}

#[cfg(test)]
mod leverage_tests {
    use super::*;
    use crate::board::position::from_fen;

    #[test]
    fn a_piece_the_opponent_wins_material_on_is_hanging() {
        // The white knight on c3 is attacked by the black pawn on b4 and nothing
        // defends it, so the swap list is positive for black.
        let loose = from_fen("4k3/8/8/8/1p6/2N5/8/4K3 w - - 0 1").unwrap();
        assert_eq!(
            hanging(&loose).into_iter().count(),
            1,
            "loose: {:?}",
            hanging(&loose)
        );
        assert!(hanging(&loose).contains(Square::C3));

        // A queen attacking it and the king defending it makes the exchange a loss
        // for the attacker, so the knight is not loose - and nothing else is loose
        // either, which the count assertion checks.
        let held = from_fen("4k3/8/8/8/1q6/2NK4/8/8 w - - 0 1").unwrap();
        assert_eq!(
            hanging(&held).into_iter().count(),
            0,
            "held: {:?}",
            hanging(&held)
        );
    }

    #[test]
    fn safe_mobility_counts_only_landings_the_opponent_does_not_attack() {
        // A bare corner king has three moves and nothing attacks them.
        let alone = from_fen("4k3/8/8/8/8/8/8/K7 w - - 0 1").unwrap();
        let value = safe_mobility(&alone)[Square::A1.to_usize()];
        assert!((value - 3.0 / 27.0).abs() < 1e-6, "{value}");

        // A black rook on b8 covers the b-file, so b1 and b2 are unsafe and only
        // a2 remains.
        let covered = from_fen("1r2k3/8/8/8/8/8/8/K7 w - - 0 1").unwrap();
        let value = safe_mobility(&covered)[Square::A1.to_usize()];
        assert!((value - 1.0 / 27.0).abs() < 1e-6, "{value}");
    }

    #[test]
    fn a_rook_leaves_a_file_only_when_no_pawn_of_its_own_stands_on_it() {
        let open = from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
        assert!(rook_files(&open).contains(Square::A1));

        let blocked = from_fen("4k3/8/8/8/8/8/P7/R3K3 w - - 0 1").unwrap();
        assert!(!rook_files(&blocked).contains(Square::A1));
    }

    #[test]
    fn a_pawn_with_no_enemy_pawn_ahead_is_passed() {
        let passed = from_fen("4k3/8/8/8/8/8/P7/4K3 w - - 0 1").unwrap();
        let value = passed_pawns(&passed)[Square::A2.to_usize()];
        assert!(value > 0.0, "{value}");

        let blocked = from_fen("4k3/8/8/p7/8/8/P7/4K3 w - - 0 1").unwrap();
        assert_eq!(passed_pawns(&blocked)[Square::A2.to_usize()], 0.0);

        // Black pawns carry the sign of their own side.
        let black = from_fen("4k3/4p3/8/8/8/8/8/4K3 b - - 0 1").unwrap();
        assert!(passed_pawns(&black)[Square::E7.to_usize()] < 0.0);
    }
}

/// Per square, how many of that square's moves belong to a knight, bishop, rook
/// or queen of the side to move, over 27: four planes in that order.
///
/// The one-ply mobility plane already says how much a square can do; these say
/// with what, which is the distinction a ranking needs - a rook's two moves
/// along a file are not a knight's two jumps.
pub fn mobility_by_role(pos: &Position) -> [f32; 4 * BOARD_SQUARES] {
    const MOBILITY_MAX: f32 = 27.0;
    let board = pos.board();
    let turn = pos.turn();
    let mut out = [0.0f32; 4 * BOARD_SQUARES];
    for mv in crate::board::position::legal_moves(pos) {
        let Some(from) = mv.from() else {
            continue;
        };
        let Some(piece) = board.piece_at(from) else {
            continue;
        };
        if piece.color != turn {
            continue;
        }
        let plane = match piece.role {
            Role::Knight => 0,
            Role::Bishop => 1,
            Role::Rook => 2,
            Role::Queen => 3,
            Role::Pawn | Role::King => continue,
        };
        let slot = plane * BOARD_SQUARES + u32::from(from) as usize;
        out[slot] = (out[slot] + 1.0 / MOBILITY_MAX).min(1.0);
    }
    out
}

#[cfg(test)]
mod role_mobility_tests {
    use super::*;
    use crate::board::position::from_fen;

    #[test]
    fn each_role_gets_its_own_plane_and_pawns_none() {
        // One knight, one rook: their moves land in planes 0 and 2, and the
        // kings' moves are not counted at all.
        let pos = from_fen("4k3/8/8/8/8/8/8/N3K2R w - - 0 1").unwrap();
        let planes = mobility_by_role(&pos);
        let knight = planes[Square::A1.to_usize()];
        let rook = planes[2 * BOARD_SQUARES + Square::H1.to_usize()];
        assert!(knight > 0.0, "the a1 knight has moves");
        assert!(rook > 0.0, "the h1 rook has moves");
        // Bishop and queen planes are empty in this position.
        for plane in [1, 3] {
            assert!(
                planes[plane * BOARD_SQUARES..(plane + 1) * BOARD_SQUARES]
                    .iter()
                    .all(|value| *value == 0.0),
                "plane {plane} is empty"
            );
        }
        // The king on e1 moves and is not counted: all four planes are zero there.
        for plane in 0..4 {
            assert_eq!(planes[plane * BOARD_SQUARES + Square::E1.to_usize()], 0.0);
        }
    }
}
