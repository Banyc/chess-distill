//! The square's identity, as geometry rather than parameters.
//!
//! A square is two numbers: its file and its rank. Both are fixed, so the
//! encoding of a square is fixed too and there is nothing to learn: the table
//! is built from the transformer's sine/cosine schedule, applied to each axis
//! separately.
//!
//! The file takes half of `d_model` and the rank the other half. Within a half,
//! dimension `2k` holds `sin(c / 10000^(2k/n))` and dimension `2k+1` holds the
//! cosine, with `c` the coordinate in radians over one period (`2π · file / 7`,
//! `2π · rank / 7`) and `n` the half's width. The fastest dimension completes
//! one period across the board and each further pair of dimensions halves its
//! frequency, so the encoding spans the useful range before it aliases. The low dimensions vary slowly across
//! the board and the high ones quickly, so two nearby squares share most of
//! their encoding and two distant ones share almost nothing.
//!
//! Two axes instead of one index: a linear index would make `h1` and `a2`
//! neighbours and `a1` and `h8` maximally distant, which is not the board's
//! geometry.
//!
//! Each dimension is then centered on the board: the mean of its eight values is
//! subtracted, so a dimension contributes nothing in total across the 64
//! squares. Without that, a dimension whose wavelength does not divide the
//! board would carry a constant offset into every token, which is a bias no
//! square asked for; with it, the encoding adds information about *where* a
//! square is and nothing about *how many* squares there are.

use crate::encode::planes::BOARD_SQUARES;

/// The encoding of every square, row-major over square index: `64 * d_model`
/// values, square `s` at `s * d_model`.
///
/// Every dimension sums to zero over the 64 squares, and every row is distinct.
pub fn square_encoding(d_model: usize) -> Vec<f32> {
    let file_dims = d_model / 2;
    let rank_dims = d_model - file_dims;
    let mut values = vec![0.0f32; BOARD_SQUARES * d_model];

    // File block: dimension `j` depends on the file alone.
    for dimension in 0..file_dims {
        let wave: Vec<f32> = (0..8)
            .map(|file| {
                wave(
                    std::f64::consts::TAU * file as f64 / 7.0,
                    dimension,
                    file_dims,
                )
            })
            .collect();
        let mean = wave.iter().sum::<f32>() / 8.0;
        for rank in 0..8 {
            for file in 0..8 {
                values[(file + 8 * rank) * d_model + dimension] = wave[file] - mean;
            }
        }
    }

    // Rank block: dimension `j` depends on the rank alone.
    for dimension in 0..rank_dims {
        let wave: Vec<f32> = (0..8)
            .map(|rank| {
                wave(
                    std::f64::consts::TAU * rank as f64 / 7.0,
                    dimension,
                    rank_dims,
                )
            })
            .collect();
        let mean = wave.iter().sum::<f32>() / 8.0;
        for rank in 0..8 {
            for file in 0..8 {
                values[(file + 8 * rank) * d_model + file_dims + dimension] = wave[rank] - mean;
            }
        }
    }

    values
}

/// One dimension of one axis, before centering: a sine on the even dimensions,
/// its cosine on the odd ones, with a frequency that falls by a factor of
/// 10000 across the block.
fn wave(coordinate: f64, dimension: usize, dims: usize) -> f32 {
    let frequency = 1.0 / 10_000f64.powf(2.0 * (dimension / 2) as f64 / dims as f64);
    let angle = coordinate * frequency;
    if dimension.is_multiple_of(2) {
        angle.sin() as f32
    } else {
        angle.cos() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(encoding: &[f32], d_model: usize, square: usize) -> &[f32] {
        &encoding[square * d_model..(square + 1) * d_model]
    }

    #[test]
    fn every_square_has_its_own_row() {
        let d = 128;
        let encoding = square_encoding(d);
        assert_eq!(encoding.len(), BOARD_SQUARES * d);
        let mut rows: Vec<&[f32]> = (0..BOARD_SQUARES)
            .map(|square| row(&encoding, d, square))
            .collect();
        rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
        rows.dedup_by(|a, b| a == b);
        assert_eq!(rows.len(), BOARD_SQUARES, "two squares share an encoding");
    }

    #[test]
    fn every_dimension_sums_to_zero() {
        for d in [16usize, 32, 128, 192] {
            let encoding = square_encoding(d);
            for dimension in 0..d {
                let total: f32 = (0..BOARD_SQUARES)
                    .map(|square| encoding[square * d + dimension])
                    .sum();
                assert!(
                    total.abs() < 1e-5,
                    "d_model {d}, dimension {dimension} sums to {total}"
                );
            }
        }
    }

    #[test]
    fn the_encoding_is_bounded_and_not_constant() {
        let encoding = square_encoding(128);
        // A centered sinusoid lies in [-2, 2]: the wave in [-1, 1], its board
        // mean subtracted.
        assert!(encoding.iter().all(|value| (-2.0..=2.0).contains(value)));
        assert!(encoding.iter().any(|value| value.abs() > 0.5));
    }

    #[test]
    fn the_file_half_depends_only_on_the_file() {
        let d = 32;
        let encoding = square_encoding(d);
        let half = d / 2;
        // a1 (0) and a8 (56) share a file, so they share the first half.
        assert_eq!(&encoding[0..half], &encoding[56 * d..56 * d + half]);
        // ... and differ in the rank half.
        assert_ne!(&encoding[half..d], &encoding[56 * d + half..56 * d + d]);
    }

    #[test]
    fn the_rank_half_depends_only_on_the_rank() {
        let d = 32;
        let encoding = square_encoding(d);
        let half = d / 2;
        // a1 (0) and h1 (7) share a rank, so they share the second half.
        assert_eq!(&encoding[half..d], &encoding[7 * d + half..7 * d + d]);
    }

    #[test]
    fn neighbouring_squares_are_closer_than_distant_ones() {
        let d = 128;
        let encoding = square_encoding(d);
        let distance = |a: usize, b: usize| -> f32 {
            row(&encoding, d, a)
                .iter()
                .zip(row(&encoding, d, b))
                .map(|(x, y)| (x - y) * (x - y))
                .sum()
        };
        // a1 to b1 (adjacent) is closer than a1 to h1 (seven files away).
        assert!(distance(0, 1) < distance(0, 7));
        // a1 to a2 (adjacent) is closer than a1 to a8.
        assert!(distance(0, 8) < distance(0, 56));
    }
}
