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
//! | 26–27  | squares attacked by a white / black piece |
//! | 28–29  | squares attacked by a white / black pawn |
//! | 30     | legal moves the side to move has from that square, over 27 |
//! | 31     | a side-to-move piece there, attacked by the opponent |
//! | 32     | an opponent piece there, attacked by the side to move |
//! | 33     | material balance, white minus black, in pawns over 10, clamped |
//!
//! Piece planes are one-hot, so piece placement is recovered exactly. The en
//! passant square is stored as its file; its rank follows from the side to move.
//! The halfmove clock is the one lossy field: everything past 100 is capped.
//!
//! Planes 26–33 are one-ply facts computed from the same position: what attacks
//! what, where the side to move can go, which of its pieces are attacked, and
//! the material count. They add no information a search could not recover, and
//! that is the point — a four-layer net reading placement alone has to
//! recompute them in its first attention layer, and the runs say it does not
//! fully.
//!
//! The two are separate encodings, [`Encoding::Placement`] and
//! [`Encoding::Facts`], and they are nested: the first 26 planes of a facts
//! encoding are the placement encoding exactly, and five group encodings append
//! one more block after the 34: pins, checks, see, king and rays.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use shakmaty::{Bitboard, CastlingSide, Color, Position as _, Role, Square};

use crate::board::Position;

use super::groups;

/// Squares on the board.
pub const BOARD_SQUARES: usize = 64;
/// Planes the placement encoding writes.
pub const PLACEMENT_PLANES: usize = 26;
/// Planes the facts encoding writes.
pub const ALL_PLANES: usize = 34;
/// Most planes any encoding writes.
pub const MAX_PLANES: usize = ALL_PLANES + groups::DIRECTIONS.len();
/// First plane of a group's own block, after the base planes.
pub const PLANE_GROUP_FIRST: usize = ALL_PLANES;

/// Which planes the encoder writes.
///
/// The encodings are nested: a facts encoding's first [`PLACEMENT_PLANES`]
/// planes are the placement encoding exactly, which is what makes a checkpoint
/// readable for the planes its weights were built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Encoding {
    /// Where the pieces are, and the state the rules read with them: side to
    /// move, castling rights, en passant file, halfmove clock.
    Placement,
    /// Placement plus one ply of what is already true of those pieces: attacks
    /// by each side and by each side's pawns, mobility, threats, material.
    Facts,
    /// Facts plus the pieces pinned to their own king.
    Pins,
    /// Facts plus whether the side to move is in check and the squares from
    /// which its moves attack the opposing king.
    Checks,
    /// `Checks` plus the side-to-move pieces whose departure uncovers a check,
    /// which is the discovered-check half of the same geometry.
    Discovered,
    /// Facts plus the signed swap-list value of every capture the side to move
    /// can make.
    See,
    /// Facts plus the attack and defence pressure around each king's box.
    King,
    /// Facts plus, per direction, the distance to the first occupied square.
    Rays,
    /// Every group at once, in the order the gate measured them: the check
    /// planes (in check, the squares that attack the opposing king, the pieces
    /// whose departure uncovers a check), the capture-value plane, and the two
    /// king-pressure planes. 40 planes, which is the composition no single-group
    /// arm could test.
    Composed,
    /// Facts plus the side-to-move pieces the opponent wins material on: the swap
    /// list is positive for them, so the piece is loose rather than merely attacked.
    Hanging,
    /// Facts plus per square the share of its moves that land where the opponent
    /// does not attack - mobility a move can use.
    Safe,
    /// Facts plus rooks on a file with no pawn of their own.
    RookFile,
    /// Facts plus passed pawns, signed for their side and scaled by advancement.
    Passed,
    /// Composed plus per-role mobility: how much of a square's movement is a
    /// knight, bishop, rook or queen, four planes in that order.
    ComposedMob,
}

impl Encoding {
    /// Every encoding, so the names and the parser cannot drift.
    pub const ALL: [Self; 14] = [
        Self::Placement,
        Self::Facts,
        Self::Pins,
        Self::Checks,
        Self::Discovered,
        Self::See,
        Self::King,
        Self::Rays,
        Self::Composed,
        Self::Hanging,
        Self::Safe,
        Self::RookFile,
        Self::Passed,
        Self::ComposedMob,
    ];

    /// The name `--encoding` spells, and the name `model.toml` stores.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Placement => "placement",
            Self::Facts => "facts",
            Self::Pins => "pins",
            Self::Checks => "checks",
            Self::Discovered => "discovered",
            Self::See => "see",
            Self::King => "king",
            Self::Rays => "rays",
            Self::Composed => "composed",
            Self::Hanging => "hanging",
            Self::Safe => "safe",
            Self::RookFile => "rookfile",
            Self::Passed => "passed",
            Self::ComposedMob => "composedmob",
        }
    }

    /// Reads the name `--encoding` spells.
    pub fn named(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|encoding| encoding.name() == name)
            .with_context(|| {
                format!(
                    "unknown encoding `{name}`: expected one of {:?}",
                    Self::ALL.map(Self::name)
                )
            })
    }

    /// Planes written, which is the width of the embedding.
    pub const fn planes(self) -> usize {
        match self {
            Self::Placement => PLACEMENT_PLANES,
            Self::Facts => ALL_PLANES,
            Self::Pins | Self::See => ALL_PLANES + 1,
            Self::Checks | Self::King => ALL_PLANES + 2,
            Self::Discovered => ALL_PLANES + 3,
            // in check, the checking squares, the discovered checkers, the
            // capture values, and the two king pressures.
            Self::Composed => ALL_PLANES + 6,
            Self::Hanging | Self::Safe | Self::RookFile | Self::Passed => ALL_PLANES + 1,
            Self::ComposedMob => ALL_PLANES + 10,
            Self::Rays => ALL_PLANES + groups::DIRECTIONS.len(),
        }
    }

    /// Whether the one-ply facts are written.
    pub const fn has_facts(self) -> bool {
        !matches!(self, Self::Placement)
    }

    /// Values in an encoded position.
    pub const fn encoded_size(self) -> usize {
        self.planes() * BOARD_SQUARES
    }

    /// The encoding that writes exactly `planes` planes.
    ///
    /// Only the base encodings can be told apart by width: `pins` and `see`
    /// both write 35 planes, `checks` and `king` both 36. A `model.toml` that
    /// predates the key resolves to one of those two; the rest name themselves.
    pub fn from_planes(planes: usize) -> Result<Self> {
        let matches: Vec<Self> = Self::ALL
            .into_iter()
            .filter(|encoding| encoding.planes() == planes)
            .collect();
        match matches.as_slice() {
            [only] => Ok(*only),
            [] => bail!(
                "no encoding writes {planes} planes; the encodings write {:?}",
                Self::ALL.map(Self::planes)
            ),
            _ => bail!(
                "{planes} planes fits {:?}; the `model.toml` has to name the encoding",
                matches
                    .iter()
                    .map(|encoding| encoding.name())
                    .collect::<Vec<_>>()
            ),
        }
    }
}

impl std::fmt::Display for Encoding {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Plane of the side-to-move bit.
pub const PLANE_TURN: usize = 12;
/// First castling-rights plane.
pub const PLANE_CASTLING: usize = 13;
/// First en passant file plane.
pub const PLANE_EP: usize = 17;
/// Plane of the halfmove clock.
pub const PLANE_HALFMOVE: usize = 25;
/// Plane of the squares white attacks.
pub const PLANE_ATTACKS_WHITE: usize = 26;
/// Plane of the squares black attacks.
pub const PLANE_ATTACKS_BLACK: usize = 27;
/// Plane of the squares a white pawn attacks.
pub const PLANE_PAWN_ATTACKS_WHITE: usize = 28;
/// Plane of the squares a black pawn attacks.
pub const PLANE_PAWN_ATTACKS_BLACK: usize = 29;
/// Plane of the side-to-move's mobility per square.
pub const PLANE_MOBILITY: usize = 30;
/// Plane of the side-to-move's attacked pieces.
pub const PLANE_DANGER: usize = 31;
/// Plane of the opponent's attacked pieces.
pub const PLANE_OPPORTUNITY: usize = 32;
/// Plane of the material balance.
pub const PLANE_MATERIAL: usize = 33;

/// Most legal moves one square can offer: a queen in the open.
const MOBILITY_MAX: f32 = 27.0;

/// Encodes `pos` into a fresh buffer sized for `encoding`.
pub fn encode(pos: &Position, encoding: Encoding) -> Vec<f32> {
    let mut out = vec![0.0; encoding.encoded_size()];
    encode_into(pos, &mut out, encoding);
    out
}

/// Encodes `pos` into `out`, which must hold [`Encoding::encoded_size`] values.
pub fn encode_into(pos: &Position, out: &mut [f32], encoding: Encoding) {
    assert_eq!(
        out.len(),
        encoding.encoded_size(),
        "a `{encoding}` position holds {} values",
        encoding.encoded_size()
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

    // ---- one-ply facts, 26–33: what attacks what, and where one can go ----
    if encoding.has_facts() {
        let white_attacks = attacked_by(board, Color::White, None);
        let black_attacks = attacked_by(board, Color::Black, None);
        mark(out, PLANE_ATTACKS_WHITE, white_attacks);
        mark(out, PLANE_ATTACKS_BLACK, black_attacks);
        mark(
            out,
            PLANE_PAWN_ATTACKS_WHITE,
            attacked_by(board, Color::White, Some(Role::Pawn)),
        );
        mark(
            out,
            PLANE_PAWN_ATTACKS_BLACK,
            attacked_by(board, Color::Black, Some(Role::Pawn)),
        );

        let mut mobility = [0u16; BOARD_SQUARES];
        for mv in crate::board::position::legal_moves(pos) {
            if let Some(from) = mv.from() {
                mobility[u32::from(from) as usize] += 1;
            }
        }
        for (square, count) in mobility.iter().enumerate() {
            out[PLANE_MOBILITY * BOARD_SQUARES + square] = (*count as f32 / MOBILITY_MAX).min(1.0);
        }

        let turn = pos.turn();
        let (mine, theirs) = (board.by_color(turn), board.by_color(!turn));
        let (attacked_by_me, attacked_by_them) = if turn == Color::White {
            (white_attacks, black_attacks)
        } else {
            (black_attacks, white_attacks)
        };
        mark(out, PLANE_DANGER, mine & attacked_by_them);
        mark(out, PLANE_OPPORTUNITY, theirs & attacked_by_me);

        let balance = ((material(board, Color::White) - material(board, Color::Black)) as f32
            / 10.0)
            .clamp(-1.0, 1.0);
        out[PLANE_MATERIAL * BOARD_SQUARES..(PLANE_MATERIAL + 1) * BOARD_SQUARES].fill(balance);
    }

    // A group encoding appends its own block after the base planes; the mask is
    // over the encoding's width, so a group's planes are selectable the same way.
    match encoding {
        Encoding::Pins => mark(out, PLANE_GROUP_FIRST, groups::pins(pos)),
        Encoding::Checks | Encoding::Discovered => {
            write_check_planes(
                pos,
                out,
                PLANE_GROUP_FIRST,
                encoding == Encoding::Discovered,
            );
        }
        Encoding::See => write_see_plane(pos, out, PLANE_GROUP_FIRST),
        Encoding::King => write_king_planes(pos, out, PLANE_GROUP_FIRST),
        Encoding::Rays => groups::write_rays(pos, out, PLANE_GROUP_FIRST),
        Encoding::Composed => {
            write_check_planes(pos, out, PLANE_GROUP_FIRST, true);
            write_see_plane(pos, out, PLANE_GROUP_FIRST + 3);
            write_king_planes(pos, out, PLANE_GROUP_FIRST + 4);
        }
        Encoding::ComposedMob => {
            write_check_planes(pos, out, PLANE_GROUP_FIRST, true);
            write_see_plane(pos, out, PLANE_GROUP_FIRST + 3);
            write_king_planes(pos, out, PLANE_GROUP_FIRST + 4);
            let base = (PLANE_GROUP_FIRST + 6) * BOARD_SQUARES;
            out[base..base + 4 * BOARD_SQUARES].copy_from_slice(&groups::mobility_by_role(pos));
        }
        Encoding::Hanging => mark(out, PLANE_GROUP_FIRST, groups::hanging(pos)),
        Encoding::Safe => out
            [PLANE_GROUP_FIRST * BOARD_SQUARES..(PLANE_GROUP_FIRST + 1) * BOARD_SQUARES]
            .copy_from_slice(&groups::safe_mobility(pos)),
        Encoding::RookFile => mark(out, PLANE_GROUP_FIRST, groups::rook_files(pos)),
        Encoding::Passed => out
            [PLANE_GROUP_FIRST * BOARD_SQUARES..(PLANE_GROUP_FIRST + 1) * BOARD_SQUARES]
            .copy_from_slice(&groups::passed_pawns(pos)),
        Encoding::Placement | Encoding::Facts => {}
    }
}

/// The check planes at `first`: the in-check bit, the squares that attack the
/// opposing king, and (when `discovered`) the pieces whose departure uncovers
/// one.
fn write_check_planes(pos: &Position, out: &mut [f32], first: usize, discovered: bool) {
    if groups::in_check(pos) {
        let base = first * BOARD_SQUARES;
        out[base..base + BOARD_SQUARES].fill(1.0);
    }
    mark(out, first + 1, groups::checking_squares(pos));
    if discovered {
        mark(out, first + 2, groups::discovered_checkers(pos));
    }
}

/// The signed swap-list value of every capture, per target square.
fn write_see_plane(pos: &Position, out: &mut [f32], plane: usize) {
    let swings = groups::see_swing(pos);
    let base = plane * BOARD_SQUARES;
    out[base..base + BOARD_SQUARES].copy_from_slice(&swings);
}

/// The attack-and-defence pressure around each king's box, white then black.
fn write_king_planes(pos: &Position, out: &mut [f32], first: usize) {
    let white = first * BOARD_SQUARES;
    out[white..white + BOARD_SQUARES].fill(groups::king_pressure(pos, Color::White));
    let black = (first + 1) * BOARD_SQUARES;
    out[black..black + BOARD_SQUARES].fill(groups::king_pressure(pos, Color::Black));
}

/// Squares attacked by the pieces of `color`, optionally restricted to one role.
fn attacked_by(board: &shakmaty::Board, color: Color, role: Option<Role>) -> Bitboard {
    let mut pieces = board.by_color(color);
    if let Some(role) = role {
        pieces &= board.by_role(role);
    }
    let mut attacked = Bitboard::EMPTY;
    for square in pieces {
        attacked |= board.attacks_from(square);
    }
    attacked
}

/// Sets every square of `squares` to 1.0 in `plane`.
fn mark(out: &mut [f32], plane: usize, squares: Bitboard) {
    for square in squares {
        out[plane * BOARD_SQUARES + u32::from(square) as usize] = 1.0;
    }
}

/// Material of one side, in pawns, kings excluded.
fn material(board: &shakmaty::Board, color: Color) -> i32 {
    let mut total = 0;
    for square in board.by_color(color) {
        if let Some(piece) = board.piece_at(square) {
            total += piece_value(piece.role);
        }
    }
    total
}

fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 0,
    }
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
        let planes = encode(&startpos(), Encoding::Facts);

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
        assert!(
            planes[PLANE_HALFMOVE * 64..(PLANE_HALFMOVE + 1) * 64]
                .iter()
                .all(|v| *v == 0.0)
        );
    }

    #[test]
    fn en_passant_marks_exactly_its_file() {
        for (fen, file) in [
            ("4k3/8/8/pP6/8/8/8/4K3 w - a6 0 2", 0),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", 3),
            ("4k3/8/8/6Pp/8/8/8/4K3 w - h6 0 2", 7),
        ] {
            let planes = encode(&from_fen(fen).unwrap(), Encoding::Facts);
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
            encode(&pos, Encoding::Facts)[PLANE_TURN * 64..(PLANE_TURN + 1) * 64]
                .iter()
                .all(|v| *v == 0.0)
        );
    }

    #[test]
    fn halfmove_clock_is_normalized() {
        let pos = from_fen("8/8/8/8/8/8/8/K6k b - - 55 100").unwrap();
        let planes = encode(&pos, Encoding::Facts);
        let value = planes[PLANE_HALFMOVE * 64];
        assert!((value - 0.55).abs() < 1e-6, "halfmove plane is {value}");
    }

    #[test]
    fn startpos_attacks_and_material() {
        let planes = encode(&startpos(), Encoding::Facts);
        // a2 (8) attacks b3 (17); b2 (9) attacks a3 (16) and c3 (18).
        for square in [16, 17, 18] {
            assert_eq!(
                planes[PLANE_PAWN_ATTACKS_WHITE * 64 + square],
                1.0,
                "{square}"
            );
        }
        // a pawn does not attack straight ahead.
        assert_eq!(planes[PLANE_PAWN_ATTACKS_WHITE * 64 + 8], 0.0);
        // a7 (48) attacks b6 (41).
        assert_eq!(planes[PLANE_PAWN_ATTACKS_BLACK * 64 + 41], 1.0);
        // every square a pawn attacks is also attacked in the general plane.
        for square in 0..64 {
            if planes[PLANE_PAWN_ATTACKS_WHITE * 64 + square] == 1.0 {
                assert_eq!(planes[PLANE_ATTACKS_WHITE * 64 + square], 1.0, "{square}");
            }
        }
        // equal material, and no piece is attacked yet.
        assert_eq!(planes[PLANE_MATERIAL * 64], 0.0);
        assert!(
            planes[PLANE_OPPORTUNITY * 64..(PLANE_OPPORTUNITY + 1) * 64]
                .iter()
                .all(|v| *v == 0.0)
        );
    }

    #[test]
    fn opportunity_marks_the_enemy_piece_i_attack() {
        // White queen e4 (28) attacks the black knight on d5 (35); the knight
        // does not attack e4.
        let planes = encode(
            &from_fen("7k/8/8/3n4/4Q3/8/8/K7 w - - 0 1").unwrap(),
            Encoding::Facts,
        );
        assert_eq!(planes[PLANE_OPPORTUNITY * 64 + 35], 1.0, "d5 is attacked");
        assert!(
            planes[PLANE_DANGER * 64..(PLANE_DANGER + 1) * 64]
                .iter()
                .all(|v| *v == 0.0)
        );
        // 9 pawns against 3, over 10, clamped short of 1.
        let balance = planes[PLANE_MATERIAL * 64];
        assert!((balance - 0.6).abs() < 1e-6, "material {balance}");
    }

    #[test]
    fn mobility_counts_only_the_side_to_move() {
        let planes = encode(
            &from_fen("8/8/8/8/8/8/8/K6k w - - 0 1").unwrap(),
            Encoding::Facts,
        );
        // The a1 king has a2, b1, b2.
        let value = planes[PLANE_MOBILITY * 64];
        assert!((value - 3.0 / 27.0).abs() < 1e-6, "mobility {value}");
        // h1 is the opponent's king, so it contributes nothing.
        assert_eq!(planes[PLANE_MOBILITY * 64 + 7], 0.0);
    }

    #[test]
    fn the_placement_encoding_is_the_facts_encoding_without_the_facts() {
        let pos = from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
        let placement = encode(&pos, Encoding::Placement);
        let facts = encode(&pos, Encoding::Facts);
        assert_eq!(placement.len(), PLACEMENT_PLANES * BOARD_SQUARES);
        assert_eq!(facts.len(), ALL_PLANES * BOARD_SQUARES);
        assert_eq!(&facts[..placement.len()], placement.as_slice());
    }

    #[test]
    fn every_encoding_names_parses_and_sizes_itself() {
        let pos = from_fen("8/8/8/8/8/8/8/K6k w - - 0 1").unwrap();
        for encoding in Encoding::ALL {
            assert_eq!(Encoding::named(encoding.name()).unwrap(), encoding);
            assert_eq!(encoding.encoded_size(), encoding.planes() * BOARD_SQUARES);
            assert_eq!(encode(&pos, encoding).len(), encoding.encoded_size());
        }
        // Only the base encodings resolve by width alone: pins and see both
        // write 35 planes, checks and king both 36.
        assert_eq!(Encoding::from_planes(26).unwrap(), Encoding::Placement);
        assert_eq!(Encoding::from_planes(34).unwrap(), Encoding::Facts);
        assert_eq!(Encoding::from_planes(42).unwrap(), Encoding::Rays);
        assert!(
            Encoding::from_planes(35).is_err(),
            "pins and see share a width"
        );
        assert!(Encoding::from_planes(30).is_err());
    }

    #[test]
    fn a_group_encoding_extends_the_facts_encoding() {
        let pos = from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
        let facts = encode(&pos, Encoding::Facts);
        for encoding in [
            Encoding::Pins,
            Encoding::Checks,
            Encoding::Discovered,
            Encoding::See,
            Encoding::King,
            Encoding::Rays,
            Encoding::Composed,
        ] {
            let group = encode(&pos, encoding);
            assert_eq!(&group[..facts.len()], facts.as_slice(), "{encoding}");
            assert_eq!(group.len(), encoding.encoded_size());
        }
    }
}

#[cfg(test)]
mod composed_tests {
    use super::*;
    use crate::board::position::from_fen;

    fn fact_planes(encoding: Encoding) -> Vec<f32> {
        let pos = from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
        encode(&pos, encoding).split_off(ALL_PLANES * BOARD_SQUARES)
    }

    #[test]
    fn the_composed_encoding_is_the_four_groups_end_to_end() {
        // The blocks a composed position appends are exactly the blocks its own
        // group encodings write, in the documented order: check (3), see (1),
        // king (2).
        let composed = fact_planes(Encoding::Composed);
        assert_eq!(composed.len(), 6 * BOARD_SQUARES);

        let checks = fact_planes(Encoding::Discovered);
        let see = fact_planes(Encoding::See);
        let king = fact_planes(Encoding::King);

        assert_eq!(&composed[..3 * BOARD_SQUARES], checks.as_slice());
        assert_eq!(
            &composed[3 * BOARD_SQUARES..4 * BOARD_SQUARES],
            see.as_slice()
        );
        assert_eq!(&composed[4 * BOARD_SQUARES..], king.as_slice());
    }

    #[test]
    fn the_composed_encoding_is_forty_planes_and_resolves_by_width() {
        assert_eq!(Encoding::Composed.planes(), 40);
        assert_eq!(Encoding::from_planes(40).unwrap(), Encoding::Composed);
        assert_eq!(Encoding::Composed.encoded_size(), 40 * BOARD_SQUARES);
        assert!(Encoding::Composed.has_facts());
    }
}
