//! Position sampling and teacher labelling.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::board::position::{is_over, legal_moves, play, startpos, to_fen};
use crate::rng::Rng;
use crate::teacher::{Stockfish, TeacherParams};

use super::shard::{ShardHeader, ShardRecord, ShardWriter};

/// What to generate and with which teacher settings.
#[derive(Debug, Clone)]
pub struct GenerateConfig {
    /// Path to the Stockfish executable.
    pub stockfish: PathBuf,
    /// Directory the shards are written to; created if missing.
    pub out_dir: PathBuf,
    /// Number of positions to label and record.
    pub positions: usize,
    /// Stockfish search depth per position.
    pub depth: u8,
    /// Number of moves Stockfish ranks per position.
    pub multipv: usize,
    /// Stockfish search threads.
    pub threads: usize,
    /// Stockfish transposition table size in MiB.
    pub hash_mb: usize,
    /// Teacher temperature and mate value recorded in the shard header.
    pub teacher: TeacherParams,
    /// Seed of the random move selection; fixes the sampled positions.
    pub seed: u64,
    /// Length of each random game in plies.
    pub max_plies: u32,
    /// Plies played but not recorded at the start of each game.
    ///
    /// A held-out set uses a non-zero value so its opening positions are not
    /// the training corpus's.
    pub skip_plies: u32,
    /// Records per shard file.
    pub records_per_shard: usize,
}

/// Plays random games from the initial position, asks Stockfish about every
/// position on the way and writes the result to `out_dir`.
///
/// Positions come from random play, so early plies dominate and every position
/// is legal; a stronger source (the model itself, or a PGN corpus) only changes
/// what is fed to [`Stockfish::analyse`].
pub fn generate(config: &GenerateConfig) -> Result<()> {
    if config.positions == 0 {
        bail!("nothing to generate: positions is zero");
    }
    if config.max_plies == 0 {
        bail!("max_plies must be positive");
    }
    if config.records_per_shard == 0 {
        bail!("records_per_shard must be positive");
    }
    if config.skip_plies >= config.max_plies {
        bail!(
            "skip_plies ({}) must be smaller than max_plies ({})",
            config.skip_plies,
            config.max_plies
        );
    }
    std::fs::create_dir_all(&config.out_dir)
        .with_context(|| format!("creating `{}`", config.out_dir.display()))?;

    let header: ShardHeader = config.teacher.into();
    let mut teacher = Stockfish::spawn(
        &config.stockfish,
        config.multipv,
        config.threads,
        config.hash_mb,
    )?;
    let mut rng = Rng::new(config.seed);
    let mut shard_index = 0;
    let mut writer = ShardWriter::create(&shard_path(&config.out_dir, shard_index), header)?;
    let mut collected = 0;

    'games: while collected < config.positions {
        let mut position = startpos();
        for ply in 0..config.max_plies {
            if is_over(&position) {
                break;
            }
            let legals = legal_moves(&position);
            if ply >= config.skip_plies {
                if writer.written() == config.records_per_shard {
                    writer.finish()?;
                    shard_index += 1;
                    writer =
                        ShardWriter::create(&shard_path(&config.out_dir, shard_index), header)?;
                }

                let fen = to_fen(&position);
                let scored = teacher.analyse(&fen, config.depth)?;
                writer.push(&ShardRecord { fen, moves: scored })?;
                collected += 1;
                if collected.is_multiple_of(100) {
                    eprintln!(
                        "labelled {collected}/{} positions (shard {shard_index})",
                        config.positions
                    );
                }
                if collected == config.positions {
                    break 'games;
                }
            }

            let mv = legals[rng.below(legals.len())];
            position = play(&position, mv)?;
        }
    }
    writer.finish()?;
    eprintln!(
        "wrote {collected} positions to {}",
        config.out_dir.display()
    );
    Ok(())
}

fn shard_path(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("shard-{index:04}.cdst"))
}
