//! Teacher-to-teacher divergence on the same positions.
//!
//! A student trained on one teacher and scored against another cannot beat the
//! divergence between them, so that divergence is the floor: `teacher_gap`
//! matches two shard directories by FEN and reports `D_KL(a || b)` both ways,
//! the two entropies, and how often the teachers' best moves agree. The support
//! of the two distributions is their intersection (each teacher reports only its
//! own MultiPV moves), so the mass each one puts outside the intersection is
//! averaged and reported beside the divergences rather than silently dropped.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use super::shard::ShardReader;
use crate::board::mv::MoveIndex;
use crate::teacher::{TeacherParams, distribution};

/// What two teacher label sets say about each other.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GapSummary {
    /// Positions found in both directories.
    pub matched: usize,
    /// Share of positions whose best move is the same.
    pub top1_agreement: f64,
    /// Mean entropy of the first teacher, in nats.
    pub entropy_a: f64,
    /// Mean entropy of the second teacher, in nats.
    pub entropy_b: f64,
    /// Mean `D_KL(a || b)` over the intersection support.
    pub kl_ab: f64,
    /// Mean `D_KL(b || a)` over the intersection support.
    pub kl_ba: f64,
    /// Mean mass the first teacher puts on moves the second does not report.
    pub mass_outside_a: f64,
    /// Mean mass the second teacher puts on moves the first does not report.
    pub mass_outside_b: f64,
}

impl GapSummary {
    /// One line, so a gap reading can be diffed as a file.
    pub fn line(&self) -> String {
        format!(
            "matched {} top1 {:.4} kl_ab {:.4} kl_ba {:.4} entropy_a {:.4} entropy_b {:.4} \
             mass_outside_a {:.4} mass_outside_b {:.4}",
            self.matched,
            self.top1_agreement,
            self.kl_ab,
            self.kl_ba,
            self.entropy_a,
            self.entropy_b,
            self.mass_outside_a,
            self.mass_outside_b
        )
    }
}

/// One position's teacher distribution.
struct Labelled {
    probabilities: Vec<(MoveIndex, f64)>,
    params: TeacherParams,
}

/// Reads every `.cdst` under `dir`, keyed by FEN.
fn read_dir(dir: &Path) -> Result<HashMap<String, Labelled>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading `{}`", dir.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "cdst")
        })
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("`{}` holds no `.cdst` shards", dir.display());
    }

    let mut labels = HashMap::new();
    for file in files {
        let mut reader = ShardReader::open(&file)?;
        let header = reader.header();
        let params = TeacherParams {
            temperature_cp: f64::from(header.temperature_cp),
            mate_cp: f64::from(header.mate_cp),
        };
        while let Some(record) = reader.next_record()? {
            let probabilities = distribution(&record.moves, &params);
            labels.insert(
                record.fen,
                Labelled {
                    probabilities,
                    params,
                },
            );
        }
    }
    Ok(labels)
}

fn entropy(probabilities: &[(MoveIndex, f64)]) -> f64 {
    probabilities
        .iter()
        .filter(|(_, probability)| *probability > 0.0)
        .map(|(_, probability)| -probability * probability.ln())
        .sum()
}

fn best_move(probabilities: &[(MoveIndex, f64)]) -> Option<MoveIndex> {
    probabilities
        .iter()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| *index)
}

/// Compares the labels of two shard directories position by position.
///
/// Both directories must describe the same positions; fewer than 95% shared
/// FENs is an error rather than a mean over a biased subset.
pub fn teacher_gap(dir_a: &Path, dir_b: &Path) -> Result<GapSummary> {
    let a = read_dir(dir_a)?;
    let b = read_dir(dir_b)?;
    let matched = a.keys().filter(|fen| b.contains_key(*fen)).count();
    if matched == 0 {
        bail!(
            "`{}` and `{}` share no FEN",
            dir_a.display(),
            dir_b.display()
        );
    }
    let share = matched as f64 / a.len().max(b.len()) as f64;
    if share < 0.95 {
        bail!(
            "only {:.1}% of the positions match ({matched} of {})",
            share * 100.0,
            a.len().max(b.len())
        );
    }

    let (mut top1, mut entropy_a, mut entropy_b) = (0usize, 0.0, 0.0);
    let (mut kl_ab, mut kl_ba, mut mass_outside_a, mut mass_outside_b) = (0.0, 0.0, 0.0, 0.0);
    let mut used = 0usize;
    for (fen, left) in &a {
        let Some(right) = b.get(fen) else { continue };
        // The seed is the same, so a position labelled twice should carry the
        // same teacher parameters; a mismatch would make the KL meaningless.
        if left.params != right.params {
            bail!("`{fen}` was labelled with two different teacher temperatures");
        }
        let left_map: HashMap<MoveIndex, f64> = left.probabilities.iter().copied().collect();
        let right_map: HashMap<MoveIndex, f64> = right.probabilities.iter().copied().collect();
        let shared: Vec<MoveIndex> = left_map
            .keys()
            .filter(|index| right_map.contains_key(index))
            .copied()
            .collect();
        if shared.is_empty() {
            continue;
        }
        used += 1;
        if best_move(&left.probabilities) == best_move(&right.probabilities) {
            top1 += 1;
        }
        entropy_a += entropy(&left.probabilities);
        entropy_b += entropy(&right.probabilities);

        let total_left: f64 = shared.iter().map(|index| left_map[index]).sum();
        let total_right: f64 = shared.iter().map(|index| right_map[index]).sum();
        mass_outside_a += 1.0 - total_left;
        mass_outside_b += 1.0 - total_right;
        if total_left > 0.0 && total_right > 0.0 {
            for index in &shared {
                let p = left_map[index] / total_left;
                let q = right_map[index] / total_right;
                if p > 0.0 {
                    kl_ab += p * (p / q).ln();
                }
                if q > 0.0 {
                    kl_ba += q * (q / p).ln();
                }
            }
        }
    }
    if used == 0 {
        bail!("no position shares a move between the two directories");
    }

    let mean = |total: f64| total / used as f64;
    Ok(GapSummary {
        matched: used,
        top1_agreement: top1 as f64 / used as f64,
        entropy_a: mean(entropy_a),
        entropy_b: mean(entropy_b),
        kl_ab: mean(kl_ab),
        kl_ba: mean(kl_ba),
        mass_outside_a: mean(mass_outside_a),
        mass_outside_b: mean(mass_outside_b),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::shard::{ShardHeader, ShardRecord, ShardWriter};

    fn write(name: &str, rows: &[(&str, Vec<(MoveIndex, i32)>)]) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("chess-distill-gap-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        let mut writer = ShardWriter::create(
            &dir.join("shard-0000.cdst"),
            ShardHeader::from(TeacherParams::default()),
        )
        .unwrap();
        for (fen, moves) in rows {
            let moves = moves
                .iter()
                .map(|(index, cp)| (*index, crate::teacher::Score::Cp(*cp)))
                .collect();
            writer
                .push(&ShardRecord {
                    fen: (*fen).to_string(),
                    moves,
                })
                .unwrap();
        }
        writer.finish().unwrap();
        dir
    }

    #[test]
    fn identical_teachers_have_no_gap() {
        let rows = [
            (
                "8/8/8/8/8/8/8/K6k w - - 0 1",
                vec![(3u16, 30), (11, 10), (17, -20)],
            ),
            (
                "8/8/8/8/8/8/8/K5k1 w - - 0 1",
                vec![(5u16, 50), (9, 0), (13, -40)],
            ),
        ];
        let a = write("same-a", &rows);
        let b = write("same-b", &rows);
        let gap = teacher_gap(&a, &b).unwrap();
        assert_eq!(gap.matched, 2);
        assert!((gap.top1_agreement - 1.0).abs() < 1e-9);
        assert!(gap.kl_ab.abs() < 1e-9 && gap.kl_ba.abs() < 1e-9);
        assert!(gap.mass_outside_a.abs() < 1e-9 && gap.mass_outside_b.abs() < 1e-9);
        assert!((gap.entropy_a - gap.entropy_b).abs() < 1e-9);
    }

    #[test]
    fn a_different_teacher_shows_a_positive_gap() {
        let a = write(
            "diff-a",
            &[(
                "8/8/8/8/8/8/8/K6k w - - 0 1",
                vec![(3u16, 90), (11, 0), (17, -90)],
            )],
        );
        let b = write(
            "diff-b",
            &[(
                "8/8/8/8/8/8/8/K6k w - - 0 1",
                vec![(3u16, 10), (11, 0), (17, -10)],
            )],
        );
        let gap = teacher_gap(&a, &b).unwrap();
        assert_eq!(gap.matched, 1);
        assert!(gap.kl_ab > 0.05, "kl_ab {}", gap.kl_ab);
        // KL is not symmetric, and the flat side pays more: the near-uniform
        // teacher must reach a peak to match the sharp one.
        assert!(gap.kl_ba > gap.kl_ab, "{} vs {}", gap.kl_ba, gap.kl_ab);
        assert!(gap.entropy_a < gap.entropy_b, "a is sharper than b");
    }

    #[test]
    fn mismatched_directories_are_refused() {
        let a = write(
            "mismatch-a",
            &[("8/8/8/8/8/8/8/K6k w - - 0 1", vec![(3u16, 30), (11, 10)])],
        );
        let b = write(
            "mismatch-b",
            &[
                ("8/8/8/8/8/8/8/K6k w - - 0 1", vec![(3u16, 30), (11, 10)]),
                ("8/8/8/8/8/8/8/K5k1 w - - 0 1", vec![(5u16, 30), (9, 10)]),
                ("8/8/8/8/8/8/8/1K4k1 w - - 0 1", vec![(5u16, 30), (9, 10)]),
            ],
        );
        let error = teacher_gap(&a, &b).unwrap_err().to_string();
        assert!(error.contains("match"), "{error}");
    }
}
