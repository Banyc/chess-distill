//! The Stockfish process, spoken to over UCI.
//!
//! One long-lived process is reused for every position: `setoption` is sent
//! once at spawn, and each analysis sends `position fen` followed by
//! `go depth`. The reply is the set of `info ... multipv ... score ... pv ...`
//! lines that arrive before `bestmove`.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{Context, Result, bail};

use super::distribution::Score;
use crate::board::MoveIndex;
use crate::board::mv::lookup_uci;
use crate::board::position::{from_fen, legal_moves};

/// A running Stockfish process.
///
/// Dropping it sends `quit` and waits for the process to exit.
#[derive(Debug)]
pub struct Stockfish {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    multipv: usize,
}

impl Stockfish {
    /// Starts Stockfish at `path` and configures it for `multipv` lines per
    /// position.
    pub fn spawn(path: &Path, multipv: usize, threads: usize, hash_mb: usize) -> Result<Self> {
        if multipv == 0 {
            bail!("multipv must be at least 1");
        }
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("spawning Stockfish at `{}`", path.display()))?;
        let stdin = child.stdin.take().context("stockfish stdin")?;
        let stdout = child.stdout.take().context("stockfish stdout")?;

        let mut sf = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            multipv,
        };
        sf.send("uci")?;
        sf.wait_for("uciok")?;
        sf.send(&format!("setoption name Threads value {threads}"))?;
        sf.send(&format!("setoption name Hash value {hash_mb}"))?;
        if multipv > 1 {
            sf.send(&format!("setoption name MultiPV value {multipv}"))?;
        }
        sf.send("ucinewgame")?;
        sf.send("isready")?;
        sf.wait_for("readyok")?;
        Ok(sf)
    }

    /// Scores the best `multipv` moves of `fen` to `depth`, best first.
    ///
    /// A position with fewer than `multipv` legal moves returns one entry per
    /// legal move: Stockfish ranks what exists.
    pub fn analyse(&mut self, fen: &str, depth: u8) -> Result<Vec<(MoveIndex, Score)>> {
        self.send(&format!("position fen {fen}"))?;
        self.send(&format!("go depth {depth}"))?;

        let mut lines: Vec<Option<(Score, String)>> = vec![None; self.multipv + 1];
        loop {
            let line = self.read_line()?;
            if line.starts_with("bestmove") {
                break;
            }
            let Some((multipv, score, pv_move)) = parse_info(&line) else {
                continue;
            };
            if multipv < lines.len() {
                lines[multipv] = Some((score, pv_move));
            }
        }

        let position = from_fen(fen)?;
        let legals = legal_moves(&position);
        let mut scored = Vec::with_capacity(self.multipv);
        for (_, entry) in lines.into_iter().enumerate().skip(1) {
            let Some((score, pv_move)) = entry else {
                continue;
            };
            let mv = lookup_uci(&legals, &pv_move).with_context(|| {
                format!("stockfish returned illegal move `{pv_move}` in `{fen}`")
            })?;
            scored.push((crate::board::mv::index(mv), score));
        }
        if scored.is_empty() {
            bail!("stockfish reported no scored move for `{fen}`");
        }
        Ok(scored)
    }

    /// Fixes the playing strength, which is what a match opponent uses.
    pub fn set_skill(&mut self, level: u8) -> Result<()> {
        self.send(&format!("setoption name Skill Level value {level}"))?;
        self.send("isready")?;
        self.wait_for("readyok")
    }

    /// Plays one move at `movetime_ms` and returns it in UCI notation.
    pub fn play_move(&mut self, fen: &str, movetime_ms: u64) -> Result<String> {
        self.send(&format!("position fen {fen}"))?;
        self.send(&format!("go movetime {movetime_ms}"))?;
        loop {
            let line = self.read_line()?;
            if let Some(rest) = line.trim().strip_prefix("bestmove ") {
                let mv = rest.split_whitespace().next().unwrap_or("").to_string();
                if mv.is_empty() || mv == "0000" {
                    bail!("stockfish reported no move in `{fen}`");
                }
                return Ok(mv);
            }
        }
    }

    fn send(&mut self, command: &str) -> Result<()> {
        writeln!(self.stdin, "{command}").context("writing to Stockfish")?;
        self.stdin.flush().context("flushing Stockfish stdin")
    }

    fn read_line(&mut self) -> Result<String> {
        let mut line = String::new();
        if self.stdout.read_line(&mut line)? == 0 {
            bail!("Stockfish closed its output");
        }
        Ok(line)
    }

    fn wait_for(&mut self, marker: &str) -> Result<()> {
        loop {
            let line = self.read_line()?;
            if line.trim() == marker {
                return Ok(());
            }
        }
    }
}

impl Drop for Stockfish {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

/// Extracts `multipv`, score and the first move of `pv` from an `info` line.
fn parse_info(line: &str) -> Option<(usize, Score, String)> {
    let mut tokens = line.split_whitespace();
    if tokens.next()? != "info" {
        return None;
    }
    let mut multipv = None;
    let mut score = None;
    let mut pv_move = None;
    while let Some(token) = tokens.next() {
        match token {
            "multipv" => multipv = tokens.next()?.parse().ok(),
            "score" => {
                let kind = tokens.next()?;
                let value = tokens.next()?.parse::<i32>().ok()?;
                score = Some(match kind {
                    "cp" => Score::Cp(value),
                    "mate" => Score::Mate(value),
                    _ => return None,
                });
            }
            "pv" => {
                pv_move = tokens.next().map(str::to_owned);
                break;
            }
            _ => {}
        }
    }
    Some((multipv?, score?, pv_move?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_multipv_line() {
        let line = "info depth 18 seldepth 24 multipv 2 score cp -37 nodes 12345 nps 999 pv d2d4 d7d5 c2c4";
        assert_eq!(
            parse_info(line),
            Some((2, Score::Cp(-37), "d2d4".to_string()))
        );
    }

    #[test]
    fn parses_mate_scores_and_promotions() {
        let line = "info depth 9 multipv 1 score mate 3 nodes 100 pv a7a8q";
        assert_eq!(
            parse_info(line),
            Some((1, Score::Mate(3), "a7a8q".to_string()))
        );
    }

    #[test]
    fn ignores_lines_without_a_score() {
        assert_eq!(
            parse_info("info string NNUE evaluation using nn-abc.nnue"),
            None
        );
        assert_eq!(parse_info("bestmove e2e4 ponder e7e5"), None);
        assert_eq!(parse_info("info depth 18 multipv 1 nodes 5"), None);
    }

    #[test]
    fn bound_markers_do_not_hide_the_score() {
        let line = "info depth 1 multipv 1 score cp 0 lowerbound nodes 3 pv e2e4";
        assert_eq!(
            parse_info(line),
            Some((1, Score::Cp(0), "e2e4".to_string()))
        );
    }
}
