//! Serving the network as a UCI engine.
//!
//! There is no search: `go` answers with a decoding rule applied to the policy.
//! At temperature 0 the rule is the argmax over the legal logits; above 0 it is
//! one draw from their softmax. The rule is not the policy: the network returns
//! a probability for every legal move, and picking one of them is a choice made
//! after the fact.

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use candle_core::{Device, Tensor};

use crate::board::Position;
use crate::board::mv::{MoveIndex, legal_table, lookup_uci, to_uci};
use crate::board::position::{from_fen, legal_moves, play, startpos};
use crate::encode::encode;
use crate::encode::planes::BOARD_SQUARES;
use crate::model::PolicyNet;
use crate::parse_device;
use crate::rng::Rng;

/// Runs the UCI loop until `quit` or end of input.
///
/// Only the subset a GUI needs to play a game is implemented: `uci`,
/// `isready`, `ucinewgame`, `position`, `go`, `quit`. `go` answers at once.
pub fn run_uci(checkpoint: &Path, device_name: &str, temperature: f64) -> Result<()> {
    if temperature < 0.0 {
        bail!("temperature must not be negative, got {temperature}");
    }
    let device = parse_device(device_name)?;
    let net = PolicyNet::load(checkpoint, &device)?;
    let mut rng = Rng::new(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos() as u64)
            .unwrap_or(1),
    );
    eprintln!(
        "loaded {} (d_model {}, {} layers)",
        checkpoint.display(),
        net.config().d_model,
        net.config().n_layers
    );

    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut position = startpos();
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        match tokens.first().copied() {
            Some("uci") => {
                println!("id name chess-distill");
                println!("id author chess-distill");
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("ucinewgame") => position = startpos(),
            Some("position") => match parse_position(&tokens[1..]) {
                Ok(parsed) => position = parsed,
                Err(error) => println!("info string {error:#}"),
            },
            Some("go") => match choose_move(&net, &position, &device, temperature, &mut rng) {
                Ok(Some(mv)) => println!("bestmove {}", to_uci(mv)),
                Ok(None) => println!("bestmove 0000"),
                Err(error) => println!("info string {error:#}"),
            },
            Some("quit") => return Ok(()),
            _ => {}
        }
        std::io::stdout().flush()?;
    }
}

/// Parses the arguments of a `position` command.
fn parse_position(tokens: &[&str]) -> Result<Position> {
    let (mut position, mut index) = match tokens.first().copied() {
        Some("startpos") => (startpos(), 1),
        Some("fen") => {
            let end = tokens
                .iter()
                .position(|token| *token == "moves")
                .unwrap_or(tokens.len());
            if end <= 1 {
                bail!("`position fen` needs a FEN");
            }
            (from_fen(&tokens[1..end].join(" "))?, end)
        }
        other => bail!("position starts with {other:?}, expected `startpos` or `fen`"),
    };
    if tokens.get(index) == Some(&"moves") {
        index += 1;
        for uci in &tokens[index..] {
            let legals = legal_moves(&position);
            let mv = lookup_uci(&legals, uci)
                .with_context(|| format!("illegal move `{uci}` for the current position"))?;
            position = play(&position, mv)?;
        }
    } else if index != tokens.len() {
        bail!("unexpected token `{}` after the position", tokens[index]);
    }
    Ok(position)
}

/// The legal moves of a position and the network logit for each, in that order.
type LegalRow = (Vec<(MoveIndex, shakmaty::Move)>, Vec<f32>);

fn legal_logits(net: &PolicyNet, position: &Position, device: &Device) -> Result<LegalRow> {
    let table = legal_table(position);
    if table.is_empty() {
        return Ok((table, Vec::new()));
    }
    let moves: Vec<MoveIndex> = table.iter().map(|(index, _)| *index).collect();
    let input = Tensor::from_vec(
        encode(position, net.encoding()),
        (1, net.encoding().planes(), BOARD_SQUARES),
        device,
    )?;
    let logits = net.forward_legal(&input, std::slice::from_ref(&moves))?;
    Ok((table, logits.values.flatten_all()?.to_vec1::<f32>()?))
}

/// The move the engine plays: the decoding rule, applied to the policy.
pub fn choose_move(
    net: &PolicyNet,
    position: &Position,
    device: &Device,
    temperature: f64,
    rng: &mut Rng,
) -> Result<Option<shakmaty::Move>> {
    let (table, values) = legal_logits(net, position, device)?;
    if table.is_empty() {
        return Ok(None);
    }
    let mv = if temperature == 0.0 {
        pick_argmax(&table, &values)
    } else {
        pick_sample(&table, &values, temperature, rng)
    };
    Ok(Some(mv))
}

/// The legal move with the highest logit.
fn pick_argmax(table: &[(MoveIndex, shakmaty::Move)], values: &[f32]) -> shakmaty::Move {
    table
        .iter()
        .zip(values)
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(entry, _)| entry.1)
        .expect("the table is non-empty")
}

/// One draw from `softmax(logit / temperature)` over the legal moves.
fn pick_sample(
    table: &[(MoveIndex, shakmaty::Move)],
    values: &[f32],
    temperature: f64,
    rng: &mut Rng,
) -> shakmaty::Move {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = values
        .iter()
        .map(|value| (f64::from(value - max) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let mut draw = rng.unit() * total;
    for ((_, mv), weight) in table.iter().zip(&weights) {
        draw -= weight;
        if draw <= 0.0 {
            return *mv;
        }
    }
    // Rounding can leave a positive residue; the draw then fell on the last
    // move, whose weight carries the leftover.
    table.last().expect("the table is non-empty").1
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::board::mv::index as move_index;
    use crate::board::position::to_fen;
    use crate::model::{ModelConfig, ModelVariant};

    fn tiny_net() -> PolicyNet {
        PolicyNet::new(
            ModelConfig {
                d_model: 16,
                n_layers: 1,
                n_heads: 2,
                d_ff: 32,
                lookahead: None,
                plies: 1,
                variant: ModelVariant::Plain,
                encoding: None,
                planes: None,
            },
            &Device::Cpu,
        )
        .unwrap()
    }

    fn positions() -> Vec<Position> {
        [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        ]
        .into_iter()
        .map(|fen| from_fen(fen).unwrap())
        .collect()
    }

    #[test]
    fn temperature_zero_reproduces_the_argmax() {
        let net = tiny_net();
        let device = Device::Cpu;
        let mut rng = Rng::new(7);
        for position in positions() {
            let (table, values) = legal_logits(&net, &position, &device).unwrap();
            let expected = move_index(pick_argmax(&table, &values));
            let chosen = choose_move(&net, &position, &device, 0.0, &mut rng)
                .unwrap()
                .unwrap();
            assert_eq!(move_index(chosen), expected);
        }
    }

    #[test]
    fn sampling_never_leaves_the_legal_moves() {
        let net = tiny_net();
        let device = Device::Cpu;
        let mut rng = Rng::new(1);
        for position in positions() {
            let legal: HashSet<MoveIndex> = legal_table(&position)
                .iter()
                .map(|(index, _)| *index)
                .collect();
            for _ in 0..50 {
                let chosen = choose_move(&net, &position, &device, 5.0, &mut rng)
                    .unwrap()
                    .unwrap();
                assert!(legal.contains(&move_index(chosen)), "{}", to_uci(chosen));
            }
        }
    }

    #[test]
    fn a_hot_temperature_is_not_the_argmax() {
        let net = tiny_net();
        let device = Device::Cpu;
        let position = &positions()[0];
        let (table, values) = legal_logits(&net, position, &device).unwrap();
        let best = move_index(pick_argmax(&table, &values));
        let mut rng = Rng::new(3);
        let differs = (0..200).any(|_| {
            let chosen = choose_move(&net, position, &device, 5.0, &mut rng)
                .unwrap()
                .unwrap();
            move_index(chosen) != best
        });
        assert!(differs, "200 draws all returned the argmax");
    }

    #[test]
    fn parses_startpos_and_moves() {
        let position = parse_position(&["startpos", "moves", "e2e4", "e7e5"]).unwrap();
        assert_eq!(
            to_fen(&position),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        );
    }

    #[test]
    fn parses_a_fen_then_moves() {
        let fen = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";
        let position = parse_position(&["fen", fen, "moves", "e1e2"]).unwrap();
        assert_eq!(to_fen(&position), "4k3/8/8/8/8/8/4K3/8 b - - 1 1");
    }

    #[test]
    fn rejects_an_illegal_move() {
        assert!(parse_position(&["startpos", "moves", "e2e5"]).is_err());
        assert!(parse_position(&[]).is_err());
        assert!(parse_position(&["fen"]).is_err());
        assert!(parse_position(&["startpos", "nonsense"]).is_err());
    }
}
