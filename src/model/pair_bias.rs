//! The direction-by-distance term on the attention pair score.
//!
//! A pair of squares is one entry in a `15 x 15` window of `(rank, file)`
//! offsets, so the term is a lookup rather than a function the layers have to
//! learn from examples: the same offset carries the same weight wherever it
//! occurs on the board. The slot table is geometry — fixed at construction,
//! never a parameter.

use candle_core::{DType, Device, Result, Tensor, Var};

use crate::encode::planes::BOARD_SQUARES;

/// Ranks and files in an offset window each run `-7..=7`.
pub const WINDOW: usize = 15;

/// Entries in one table.
pub const ENTRIES: usize = WINDOW * WINDOW;

/// The slot of every ordered square pair, row-major by the `from` square.
///
/// `square = file + 8 * rank`, so a slot is the rank and file offset of `to`
/// from `from`, shifted into the window. Every slot is reachable: a corner
/// square yields all four extreme offsets.
pub fn slots() -> Vec<u32> {
    let mut slots = Vec::with_capacity(BOARD_SQUARES * BOARD_SQUARES);
    for from in 0..BOARD_SQUARES {
        for to in 0..BOARD_SQUARES {
            let rank = to / 8 + WINDOW / 2 - from / 8;
            let file = to % 8 + WINDOW / 2 - from % 8;
            slots.push((rank * WINDOW + file) as u32);
        }
    }
    slots
}

/// [`slots`] as an index tensor on `device`.
pub fn slot_tensor(device: &Device) -> Result<Tensor> {
    Tensor::from_vec(slots(), BOARD_SQUARES * BOARD_SQUARES, device)
}

/// A zeroed table on `device`.
pub fn zeros(device: &Device) -> Result<Var> {
    Var::zeros((ENTRIES,), DType::F32, device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_slot_lands_in_the_table() {
        let slots = slots();
        assert_eq!(slots.len(), BOARD_SQUARES * BOARD_SQUARES);
        assert_eq!(slots.iter().copied().max(), Some((ENTRIES - 1) as u32));
    }

    #[test]
    fn every_entry_is_reachable() {
        let mut reachable = vec![false; ENTRIES];
        for slot in slots() {
            reachable[slot as usize] = true;
        }
        let dead: Vec<usize> = (0..ENTRIES).filter(|slot| !reachable[*slot]).collect();
        assert!(dead.is_empty(), "slots no pair can reach: {dead:?}");
    }

    #[test]
    fn the_offset_is_the_pair_it_should_be() {
        // a1 is square 0 and h8 is square 63: seven ranks and seven files up.
        let corner = slots()[63];
        assert_eq!(corner, ((WINDOW - 1) * WINDOW + WINDOW - 1) as u32);
        // The pair with itself is the centre of the window.
        assert_eq!(
            slots()[8 * BOARD_SQUARES + 8],
            ((WINDOW / 2) * WINDOW + WINDOW / 2) as u32
        );
    }
}
