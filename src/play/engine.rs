//! Serving the network as a UCI engine.

use std::io::{BufRead, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{Device, Tensor};

use crate::board::Position;
use crate::board::mv::{legal_table, lookup_uci, to_uci};
use crate::board::position::{from_fen, legal_moves, play, startpos};
use crate::encode::encode;
use crate::encode::planes::{BOARD_SQUARES, NUM_PLANES};
use crate::model::PolicyNet;
use crate::parse_device;

/// Runs the UCI loop until `quit` or end of input.
///
/// Only the subset a GUI needs to play a game is implemented: `uci`,
/// `isready`, `ucinewgame`, `position`, `go`, `quit`. There is no search, so
/// `go` answers immediately with the network's highest legal logit.
pub fn run_uci(checkpoint: &Path, device_name: &str) -> Result<()> {
    let device = parse_device(device_name)?;
    let net = PolicyNet::load(checkpoint, &device)?;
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
            Some("go") => match best_move(&net, &position, &device) {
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

/// The legal move with the highest logit.
fn best_move(
    net: &PolicyNet,
    position: &Position,
    device: &Device,
) -> Result<Option<shakmaty::Move>> {
    let table = legal_table(position);
    if table.is_empty() {
        return Ok(None);
    }
    let input = Tensor::from_vec(encode(position), (1, NUM_PLANES, BOARD_SQUARES), device)?;
    let logits = net.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
    Ok(table
        .into_iter()
        .max_by(|(a, _), (b, _)| logits[*a as usize].total_cmp(&logits[*b as usize]))
        .map(|(_, mv)| mv))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position::to_fen;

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
