//! `chess-distill`: generate teacher-labelled positions, train the policy
//! network, serve it over UCI.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use chess_distill::data::GenerateConfig;
use chess_distill::encode::planes::Encoding;
use chess_distill::model::{CONFIG_FILE, ModelConfig, ModelVariant};
use chess_distill::teacher::TeacherParams;
use chess_distill::train::{self, TrainConfig, metrics};
use chess_distill::{play, plot};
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
    /// Score a checkpoint on a directory of shards.
    Eval(EvalArgs),
    /// Compare two teacher label sets on the same positions.
    TeacherGap(TeacherGapArgs),
    /// Score a checkpoint on the GPU, through burn and Vulkan.
    #[cfg(feature = "gpu")]
    EvalGpu(EvalGpuArgs),
    /// Train on the GPU, through burn and Vulkan.
    #[cfg(feature = "gpu")]
    TrainGpu(TrainGpuArgs),
    /// Interpolate checkpoints that share a shape.
    Merge(MergeArgs),
    /// Serve a checkpoint over UCI.
    Play(PlayArgs),
    /// Play a match against Stockfish and report the score.
    Match(MatchArgs),
    /// Draw a run's loss curve from its metrics.csv.
    Plot(PlotArgs),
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
    /// Plies played but not recorded, so a held-out set does not share the
    /// training corpus's opening positions.
    #[arg(long, default_value_t = 0)]
    skip_plies: u32,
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
    /// Checkpoint to continue from instead of a fresh initialisation.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Architecture variant; the model config may not name a different one.
    #[arg(long)]
    model: Option<String>,
    /// Input planes: `placement` or `facts`; the model config may not name a
    /// different one.
    #[arg(long)]
    encoding: Option<String>,
}

#[derive(Debug, clap::Args)]
struct TeacherGapArgs {
    /// First shard directory; its labels are the `a` side of the divergence.
    #[arg(long)]
    a: PathBuf,
    /// Second shard directory; must describe the same positions.
    #[arg(long)]
    b: PathBuf,
}

#[derive(Debug, clap::Args)]
struct EvalArgs {
    /// Directory of `.cdst` shards to score.
    #[arg(long)]
    data: PathBuf,
    /// Checkpoint directory written by `train`.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Samples per batch.
    #[arg(long, default_value_t = 64)]
    batch_size: usize,
    /// `cpu`, `cuda` or `metal`.
    #[arg(long, default_value = "cpu")]
    device: String,
    /// Also print the per-position decomposition of the overlap column.
    #[arg(long)]
    detail: bool,
    /// Divides every logit before the loss; 1.0 is the model's own scale.
    #[arg(long, default_value_t = 1.0)]
    logit_scale: f32,
    /// Report the means per teacher-entropy quantile; 0 reports none.
    #[arg(long, default_value_t = 0)]
    buckets: usize,
    /// Architecture variant; must agree with the checkpoint's recorded one.
    #[arg(long)]
    model: Option<String>,
    /// Input planes; must agree with the checkpoint's weights.
    #[arg(long)]
    encoding: Option<String>,
}

#[derive(Debug, clap::Args)]
struct MergeArgs {
    /// Checkpoint directories, in the order the weights are given.
    #[arg(long, required = true, num_args = 1..)]
    checkpoint: Vec<PathBuf>,
    /// Coefficient per checkpoint; equal when omitted.
    #[arg(long, num_args = 1..)]
    weights: Vec<f64>,
    /// Rescale each tensor to this checkpoint's length, an index into --checkpoint.
    #[arg(long)]
    scale_to: Option<usize>,
    /// Output checkpoint directory.
    #[arg(long)]
    out: PathBuf,
}

#[cfg(feature = "gpu")]
#[derive(Debug, clap::Args)]
struct TrainGpuArgs {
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
    #[arg(long, default_value = "checkpoints/gpu")]
    out: PathBuf,
    /// Checkpoint to continue from instead of a fresh initialisation.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Architecture variant; the model config may not name a different one.
    #[arg(long)]
    model: Option<String>,
    /// Input planes: `placement` or `facts`; the model config may not name a
    /// different one.
    #[arg(long)]
    encoding: Option<String>,
}

#[cfg(feature = "gpu")]
#[derive(Debug, clap::Args)]
struct EvalGpuArgs {
    /// Directory of `.cdst` shards to score.
    #[arg(long)]
    data: PathBuf,
    /// Checkpoint directory written by `train`.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Samples per batch.
    #[arg(long, default_value_t = 64)]
    batch_size: usize,
    /// Architecture variant; must agree with the checkpoint's recorded one.
    #[arg(long)]
    model: Option<String>,
    /// Input planes; must agree with the checkpoint's weights.
    #[arg(long)]
    encoding: Option<String>,
}

#[derive(Debug, clap::Args)]
struct PlayArgs {
    /// Checkpoint directory written by `train`.
    #[arg(long)]
    checkpoint: PathBuf,
    /// `cpu`, `cuda` or `metal`.
    #[arg(long, default_value = "cpu")]
    device: String,
    /// Decoding temperature: 0 plays the highest legal logit, above 0 draws
    /// one move from the policy's softmax.
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,
    /// Architecture variant; must agree with the checkpoint's recorded one.
    #[arg(long)]
    model: Option<String>,
    /// Input planes; must agree with the checkpoint's weights.
    #[arg(long)]
    encoding: Option<String>,
}

#[derive(Debug, clap::Args)]
struct MatchArgs {
    /// Checkpoint directory written by `train`.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Stockfish binary to play against.
    #[arg(long, default_value = "/usr/bin/stockfish")]
    stockfish: PathBuf,
    /// Stockfish skill level, 0..=20.
    #[arg(long, default_value_t = 0)]
    skill: u8,
    /// Milliseconds the opponent may spend per move.
    #[arg(long, default_value_t = 20)]
    movetime: u64,
    /// Games to play; the model is white in even ones.
    #[arg(long, default_value_t = 200)]
    games: usize,
    /// Random opening plies before the engines take over.
    #[arg(long, default_value_t = 8)]
    opening_plies: usize,
    /// Adjudicate a draw after this many plies.
    #[arg(long, default_value_t = 200)]
    max_plies: usize,
    /// Seed for the random openings.
    #[arg(long, default_value_t = 7)]
    seed: u64,
    /// `cpu`, `cuda` or `metal`.
    #[arg(long, default_value = "cpu")]
    device: String,
    /// Architecture variant; must agree with the checkpoint's recorded one.
    #[arg(long)]
    model: Option<String>,
    /// Input planes; must agree with the checkpoint's weights.
    #[arg(long)]
    encoding: Option<String>,
}

#[derive(Debug, clap::Args)]
struct PlotArgs {
    /// Run directory: the `--out` passed to `train`. Repeat to compare runs.
    #[arg(long, num_args = 1..)]
    run: Vec<PathBuf>,
    /// Scaling table (`run,corpus,samples,...`); draws holdout kl against
    /// samples instead of a run history.
    #[arg(long)]
    scaling: Option<PathBuf>,
    /// Claims table (`figure,label,value,reference`); draws dot plots.
    #[arg(long)]
    compare: Option<PathBuf>,
    /// Curve table (`series,x,y`); draws measured curves against a shared pair
    /// of axes.
    #[arg(long)]
    curve: Option<PathBuf>,
    /// X axis label of a curve figure.
    #[arg(long, default_value = "x")]
    xlabel: String,
    /// Y axis label of a curve figure.
    #[arg(long, default_value = "y")]
    ylabel: String,
    /// Which `figure` group of the claims table to draw.
    #[arg(long)]
    figure: Option<String>,
    /// X axis of a scaling figure: `samples` or `epochs`.
    #[arg(long, default_value = "samples")]
    x: String,
    /// Draw only this corpus size (positions) from the scaling table.
    #[arg(long)]
    corpus: Option<usize>,
    /// Leave a run out of a scaling figure; repeatable, and named by the table's
    /// `run` column. The table keeps every row; the figure states what it omits.
    #[arg(long)]
    exclude: Vec<String>,
    /// Figure title; defaults to a description of the mode.
    #[arg(long)]
    title: Option<String>,
    /// Output SVG; defaults to `<first run>/loss.svg` or the table's stem.
    #[arg(long)]
    out: Option<PathBuf>,
}

/// One row of the scaling table.
struct ScalingRow {
    name: String,
    corpus: usize,
    samples: f64,
    epochs: f64,
    kl: f64,
}

/// One row of the claims table.
struct ClaimRow {
    figure: String,
    label: String,
    value: f64,
    reference: f64,
}

/// One row of a curve table.
struct CurveRow {
    series: String,
    x: f64,
    y: f64,
}

/// Reads `series,x,y`, skipping the header and comments.
fn read_curve(path: &std::path::Path) -> Result<Vec<CurveRow>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading `{}`", path.display()))?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("series,") {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 3 {
            bail!(
                "`{}` line {}: expected series,x,y",
                path.display(),
                index + 1
            );
        }
        let number = |field: &str, what: &str| -> Result<f64> {
            field.parse::<f64>().with_context(|| {
                format!(
                    "`{}` line {}: `{what}` is not a number",
                    path.display(),
                    index + 1
                )
            })
        };
        rows.push(CurveRow {
            series: fields[0].to_string(),
            x: number(fields[1], "x")?,
            y: number(fields[2], "y")?,
        });
    }
    if rows.is_empty() {
        bail!("`{}` has no rows", path.display());
    }
    Ok(rows)
}

/// Reads `figure,label,value,reference`, skipping the header and comments.
fn read_claims(path: &std::path::Path) -> Result<Vec<ClaimRow>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading `{}`", path.display()))?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("figure,") {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 4 {
            bail!(
                "`{}` line {}: expected figure,label,value,reference",
                path.display(),
                index + 1
            );
        }
        let number = |field: &str, what: &str| -> Result<f64> {
            field.parse::<f64>().with_context(|| {
                format!(
                    "`{}` line {}: `{what}` is not a number",
                    path.display(),
                    index + 1
                )
            })
        };
        rows.push(ClaimRow {
            figure: fields[0].to_string(),
            label: fields[1].to_string(),
            value: number(fields[2], "value")?,
            reference: number(fields[3], "reference")?,
        });
    }
    if rows.is_empty() {
        bail!("`{}` has no rows", path.display());
    }
    Ok(rows)
}

/// Reads `run,corpus,samples,epochs,kl,...`, skipping the header and comments.
fn read_scaling(path: &std::path::Path) -> Result<Vec<ScalingRow>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading `{}`", path.display()))?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("run,") {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 5 {
            bail!(
                "`{}` line {}: expected run,corpus,samples,epochs,kl",
                path.display(),
                index + 1
            );
        }
        let number = |field: &str, what: &str| -> Result<f64> {
            field.parse::<f64>().with_context(|| {
                format!(
                    "`{}` line {}: `{what}` is not a number",
                    path.display(),
                    index + 1
                )
            })
        };
        rows.push(ScalingRow {
            name: fields[0].to_string(),
            corpus: number(fields[1], "corpus")? as usize,
            samples: number(fields[2], "samples")?,
            epochs: number(fields[3], "epochs")?,
            kl: number(fields[4], "kl")?,
        });
    }
    if rows.is_empty() {
        bail!("`{}` has no rows", path.display());
    }
    Ok(rows)
}

/// The architecture a training run builds: the model config's, unless
/// `--model` names one, and the two may not disagree.
fn select_variant(recorded: ModelVariant, requested: Option<&str>) -> Result<ModelVariant> {
    let Some(name) = requested else {
        return Ok(recorded);
    };
    let named = ModelVariant::named(name)?;
    if recorded != ModelVariant::Plain && recorded != named {
        bail!(
            "the model config records `{recorded}` but `--model {name}` asks for `{named}`; \
             name the variant in one place"
        );
    }
    Ok(named)
}

/// Refuses a `--model` that names an architecture the checkpoint was not
/// built for.
fn require_variant(checkpoint: &std::path::Path, requested: Option<&str>) -> Result<()> {
    let Some(name) = requested else {
        return Ok(());
    };
    let recorded = ModelConfig::load(&checkpoint.join(CONFIG_FILE))?.variant;
    let named = ModelVariant::named(name)?;
    if named != recorded {
        bail!(
            "`--model {name}` names `{named}`, but checkpoint `{}` records `{recorded}`",
            checkpoint.display()
        );
    }
    Ok(())
}

/// The planes a training run builds: the model config's, unless `--encoding`
/// names one, and the two may not disagree.
fn select_encoding(recorded: Option<Encoding>, requested: Option<&str>) -> Result<Encoding> {
    let Some(name) = requested else {
        return Ok(recorded.unwrap_or(Encoding::Facts));
    };
    let named = Encoding::named(name)?;
    if let Some(recorded) = recorded
        && recorded != named
    {
        bail!(
            "the model config records encoding `{recorded}` but `--encoding {name}` asks \
             for `{named}`; name the encoding in one place"
        );
    }
    Ok(named)
}

/// Refuses an `--encoding` whose planes the checkpoint's weights do not carry.
fn require_encoding(checkpoint: &std::path::Path, requested: Option<&str>) -> Result<()> {
    let Some(name) = requested else {
        return Ok(());
    };
    let named = Encoding::named(name)?;
    let recorded = chess_distill::model::weights_encoding(checkpoint)?;
    if recorded != named {
        bail!(
            "`--encoding {name}` names `{named}`, but checkpoint `{}` carries `{recorded}`",
            checkpoint.display()
        );
    }
    Ok(())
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
            skip_plies: args.skip_plies,
            records_per_shard: args.records_per_shard,
        }),
        Command::Train(args) => {
            let mut model_config = ModelConfig::load(&args.model_config)?;
            model_config.variant = select_variant(model_config.variant, args.model.as_deref())?;
            model_config.encoding = Some(select_encoding(
                model_config.encoding,
                args.encoding.as_deref(),
            )?);
            let train_config = TrainConfig::load(&args.train_config)?;
            train::train(
                &args.data,
                &model_config,
                &train_config,
                &args.out,
                args.resume.as_deref(),
            )
        }
        Command::TeacherGap(args) => {
            let gap = chess_distill::data::teacher_gap(&args.a, &args.b)?;
            println!("{}", gap.line());
            Ok(())
        }
        Command::Eval(args) => {
            require_variant(&args.checkpoint, args.model.as_deref())?;
            require_encoding(&args.checkpoint, args.encoding.as_deref())?;
            let options = train::EvalOptions {
                logit_scale: args.logit_scale,
                buckets: args.buckets,
            };
            if args.buckets > 0 {
                let (summary, buckets) = train::entropy_buckets(
                    &args.data,
                    &args.checkpoint,
                    args.batch_size,
                    &args.device,
                    options,
                )?;
                println!("{}", summary.line());
                for line in buckets.lines() {
                    println!("{line}");
                }
            } else {
                let summary = train::evaluate(
                    &args.data,
                    &args.checkpoint,
                    args.batch_size,
                    &args.device,
                    options,
                )?;
                println!("{}", summary.line());
            }
            if args.detail {
                let detail =
                    train::detail(&args.data, &args.checkpoint, args.batch_size, &args.device)?;
                println!("{}", detail.line());
            }
            Ok(())
        }
        Command::Merge(args) => {
            let weights = if args.weights.is_empty() {
                vec![1.0; args.checkpoint.len()]
            } else {
                args.weights.clone()
            };
            chess_distill::model::merge::merge(
                &args.checkpoint,
                &weights,
                args.scale_to,
                &args.out,
            )?;
            eprintln!("wrote {}", args.out.display());
            Ok(())
        }
        #[cfg(feature = "gpu")]
        Command::TrainGpu(args) => {
            let mut model_config = ModelConfig::load(&args.model_config)?;
            model_config.variant = select_variant(model_config.variant, args.model.as_deref())?;
            model_config.encoding = Some(select_encoding(
                model_config.encoding,
                args.encoding.as_deref(),
            )?);
            let train_config = TrainConfig::load(&args.train_config)?;
            chess_distill::gpu::train::train(
                &args.data,
                &model_config,
                &train_config,
                &args.out,
                args.resume.as_deref(),
            )
        }
        #[cfg(feature = "gpu")]
        Command::EvalGpu(args) => {
            require_variant(&args.checkpoint, args.model.as_deref())?;
            require_encoding(&args.checkpoint, args.encoding.as_deref())?;
            let device = burn::tensor::Device::vulkan(burn::tensor::DeviceKind::IntegratedGpu(0));
            eprintln!("device: {device:?}");
            let net = chess_distill::gpu::Net::load(&args.checkpoint, &device)?;
            let summary = chess_distill::gpu::score(&net, &args.data, args.batch_size)?;
            println!("{}", summary.line());
            Ok(())
        }
        Command::Play(args) => {
            require_variant(&args.checkpoint, args.model.as_deref())?;
            require_encoding(&args.checkpoint, args.encoding.as_deref())?;
            play::run_uci(&args.checkpoint, &args.device, args.temperature)
        }
        Command::Match(args) => {
            require_variant(&args.checkpoint, args.model.as_deref())?;
            require_encoding(&args.checkpoint, args.encoding.as_deref())?;
            let device = chess_distill::parse_device(&args.device)?;
            let net = chess_distill::model::PolicyNet::load(&args.checkpoint, &device)?;
            let mut engine = chess_distill::play::arena::Engine::spawn(
                &args.stockfish,
                args.skill,
                args.movetime,
            )?;
            eprintln!(
                "model {} against {} at skill {}, {} ms per move",
                args.checkpoint.display(),
                args.stockfish.display(),
                args.skill,
                args.movetime
            );
            let config = chess_distill::play::arena::MatchConfig {
                games: args.games,
                opening_plies: args.opening_plies,
                max_plies: args.max_plies,
                seed: args.seed,
            };
            let outcome =
                chess_distill::play::arena::play_match(&net, &device, &mut engine, &config)?;
            println!("{}", outcome.line());
            Ok(())
        }
        Command::Plot(args) => {
            if let Some(table) = &args.curve {
                let rows = read_curve(table)?;
                let mut names: Vec<String> = Vec::new();
                for row in &rows {
                    if !names.contains(&row.series) {
                        names.push(row.series.clone());
                    }
                }
                let grouped: Vec<Vec<plot::CurvePoint>> = names
                    .iter()
                    .map(|name| {
                        rows.iter()
                            .filter(|row| &row.series == name)
                            .map(|row| plot::CurvePoint { x: row.x, y: row.y })
                            .collect()
                    })
                    .collect();
                let series: Vec<plot::CurveSeries<'_>> = names
                    .iter()
                    .zip(grouped.iter())
                    .map(|(name, points)| plot::CurveSeries {
                        name: name.as_str(),
                        points,
                    })
                    .collect();
                let title = args
                    .title
                    .clone()
                    .unwrap_or_else(|| format!("{} against {}", args.ylabel, args.xlabel));
                let out = args
                    .out
                    .clone()
                    .unwrap_or_else(|| table.with_extension("svg"));
                std::fs::write(
                    &out,
                    plot::curve_svg(&series, &title, &args.xlabel, &args.ylabel),
                )
                .with_context(|| format!("writing `{}`", out.display()))?;
                eprintln!(
                    "wrote {} ({} series, {} points)",
                    out.display(),
                    series.len(),
                    rows.len()
                );
                return Ok(());
            }
            if let Some(table) = &args.compare {
                let rows: Vec<ClaimRow> = read_claims(table)?
                    .into_iter()
                    .filter(|row| {
                        args.figure
                            .as_deref()
                            .is_none_or(|figure| row.figure == figure)
                    })
                    .collect();
                if rows.is_empty() {
                    bail!(
                        "`{}` has no rows for --figure {:?}",
                        table.display(),
                        args.figure
                    );
                }
                let points: Vec<plot::ClaimPoint<'_>> = rows
                    .iter()
                    .map(|row| plot::ClaimPoint {
                        label: &row.label,
                        value: row.value,
                        reference: row.reference,
                    })
                    .collect();
                let title = args.title.clone().unwrap_or_else(|| {
                    format!("claim: {}", args.figure.as_deref().unwrap_or("all"))
                });
                let out = args
                    .out
                    .clone()
                    .unwrap_or_else(|| table.with_extension("svg"));
                std::fs::write(&out, plot::compare_svg(&points, &title))
                    .with_context(|| format!("writing `{}`", out.display()))?;
                eprintln!("wrote {} ({} rows)", out.display(), points.len());
                return Ok(());
            }
            if let Some(table) = &args.scaling {
                let axis = match args.x.as_str() {
                    "samples" => plot::XAxis::Samples,
                    "epochs" => plot::XAxis::Epochs,
                    other => bail!("--x must be `samples` or `epochs`, not `{other}`"),
                };
                let rows: Vec<ScalingRow> = read_scaling(table)?;
                let points: Vec<plot::ScalingPoint<'_>> = rows
                    .iter()
                    .map(|row| plot::ScalingPoint {
                        name: &row.name,
                        corpus: row.corpus,
                        samples: row.samples,
                        epochs: row.epochs,
                        kl: row.kl,
                    })
                    .collect();
                let (points, unmatched) = plot::without_runs(&points, &args.exclude);
                if !unmatched.is_empty() {
                    bail!(
                        "--exclude names no row of `{}`: {}",
                        table.display(),
                        unmatched.join(", ")
                    );
                }
                let points: Vec<plot::ScalingPoint<'_>> = points
                    .into_iter()
                    .filter(|point| args.corpus.is_none_or(|corpus| point.corpus == corpus))
                    .collect();
                let title = args
                    .title
                    .clone()
                    .unwrap_or_else(|| match (axis, args.corpus) {
                        (plot::XAxis::Epochs, _) => "holdout kl against epochs".to_string(),
                        (_, Some(corpus)) => {
                            format!("holdout kl against samples, {corpus} positions")
                        }
                        _ => "holdout kl against training samples".to_string(),
                    });
                let out = args
                    .out
                    .clone()
                    .unwrap_or_else(|| table.with_extension("svg"));
                std::fs::write(&out, plot::scaling_svg(&points, &title, axis))
                    .with_context(|| format!("writing `{}`", out.display()))?;
                eprintln!("wrote {} ({} points)", out.display(), points.len());
                return Ok(());
            }
            let mut histories = Vec::with_capacity(args.run.len());
            for dir in &args.run {
                let points = metrics::read(dir)?;
                let name = dir
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("run")
                    .to_string();
                eprintln!(
                    "{name}: {} steps, loss {:.4} → {:.4}, best {:.4}",
                    points.len(),
                    points.first().map(|p| p.loss).unwrap_or(f32::NAN),
                    points.last().map(|p| p.loss).unwrap_or(f32::NAN),
                    points.iter().map(|p| p.loss).fold(f32::INFINITY, f32::min),
                );
                histories.push((name, points));
            }
            let series: Vec<plot::Series<'_>> = histories
                .iter()
                .map(|(name, points)| plot::Series { name, points })
                .collect();
            let out = args.out.unwrap_or_else(|| args.run[0].join("loss.svg"));
            let title = if args.run.len() == 1 {
                format!("training loss — {}", args.run[0].display())
            } else {
                "training loss".to_string()
            };
            std::fs::write(&out, plot::loss_svg(&series, &title))
                .with_context(|| format!("writing `{}`", out.display()))?;
            eprintln!("wrote {}", out.display());
            Ok(())
        }
    }
}
