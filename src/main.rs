//! `chess-distill`: generate teacher-labelled positions, train the policy
//! network, serve it over UCI.

use std::path::PathBuf;

use anyhow::Result;
use chess_distill::data::GenerateConfig;
use chess_distill::model::ModelConfig;
use chess_distill::play;
use chess_distill::teacher::TeacherParams;
use chess_distill::train::{self, TrainConfig};
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "chess-distill", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Label positions with Stockfish and write training shards.
    Generate(GenerateArgs),
    /// Train the policy network on generated shards.
    Train(TrainArgs),
    /// Serve a checkpoint over UCI.
    Play(PlayArgs),
}

#[derive(Debug, clap::Args)]
struct GenerateArgs {
    /// Stockfish executable.
    #[arg(long, default_value = "stockfish")]
    stockfish: PathBuf,
    /// Directory the shards are written to.
    #[arg(long, default_value = "data")]
    out: PathBuf,
    /// Number of positions to label.
    #[arg(long, default_value_t = 10_000)]
    positions: usize,
    /// Search depth per position.
    #[arg(long, default_value_t = 12)]
    depth: u8,
    /// Moves ranked per position.
    #[arg(long, default_value_t = 4)]
    multipv: usize,
    /// Stockfish search threads.
    #[arg(long, default_value_t = 2)]
    threads: usize,
    /// Stockfish transposition table in MiB.
    #[arg(long, default_value_t = 256)]
    hash_mb: usize,
    /// Teacher temperature in centipawns.
    #[arg(long, default_value_t = 100.0)]
    temperature_cp: f64,
    /// Centipawn value of a mate.
    #[arg(long, default_value_t = 10_000.0)]
    mate_cp: f64,
    /// Seed of the random games.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Plies per random game.
    #[arg(long, default_value_t = 40)]
    max_plies: u32,
    /// Records per shard file.
    #[arg(long, default_value_t = 20_000)]
    records_per_shard: usize,
}

#[derive(Debug, clap::Args)]
struct TrainArgs {
    /// Directory of `.cdst` shards.
    #[arg(long, default_value = "data")]
    data: PathBuf,
    /// Model shape.
    #[arg(long, default_value = "configs/model/default.toml")]
    model_config: PathBuf,
    /// Training hyperparameters.
    #[arg(long, default_value = "configs/train/default.toml")]
    train_config: PathBuf,
    /// Directory the checkpoints are written to.
    #[arg(long, default_value = "checkpoints/run")]
    out: PathBuf,
}

#[derive(Debug, clap::Args)]
struct PlayArgs {
    /// Checkpoint directory written by `train`.
    #[arg(long)]
    checkpoint: PathBuf,
    /// `cpu`, `cuda` or `metal`.
    #[arg(long, default_value = "cpu")]
    device: String,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Generate(args) => chess_distill::data::generate(&GenerateConfig {
            stockfish: args.stockfish,
            out_dir: args.out,
            positions: args.positions,
            depth: args.depth,
            multipv: args.multipv,
            threads: args.threads,
            hash_mb: args.hash_mb,
            teacher: TeacherParams {
                temperature_cp: args.temperature_cp,
                mate_cp: args.mate_cp,
            },
            seed: args.seed,
            max_plies: args.max_plies,
            records_per_shard: args.records_per_shard,
        }),
        Command::Train(args) => {
            let model_config = ModelConfig::load(&args.model_config)?;
            let train_config = TrainConfig::load(&args.train_config)?;
            train::train(&args.data, &model_config, &train_config, &args.out)
        }
        Command::Play(args) => play::run_uci(&args.checkpoint, &args.device),
    }
}
