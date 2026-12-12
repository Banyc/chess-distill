//! Engine-vs-engine matches, so a checkpoint has a score and not just a KL.
//!
//! The model plays with no search: one decoding rule over its policy, the same
//! argmax the UCI loop uses at temperature 0. The opponent is anything that can
//! answer a FEN with a UCI move; Stockfish is the one this project scores
//! against, and the trait is what lets the test run without it.

use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::Device;

use shakmaty::Position as _;

use super::engine::choose_move;
use crate::board::mv::lookup_uci;
use crate::board::position::{legal_moves, play, startpos, to_fen};
use crate::model::PolicyNet;
use crate::rng::Rng;
use crate::teacher::Stockfish;

/// One opponent: given a FEN, its move in UCI notation.
pub trait Opponent {
    /// Returns the move this engine plays in `fen`.
    fn move_uci(&mut self, fen: &str) -> Result<String>;
}

/// Stockfish at a fixed skill level and a fixed time per move.
pub struct Engine {
    stockfish: Stockfish,
    movetime_ms: u64,
}

impl Engine {
    /// Starts Stockfish and fixes its skill level and time per move.
    pub fn spawn(path: &Path, skill: u8, movetime_ms: u64) -> Result<Self> {
        let mut stockfish = Stockfish::spawn(path, 1, 1, 16)?;
        stockfish.set_skill(skill)?;
        Ok(Self {
            stockfish,
            movetime_ms,
        })
    }
}

impl Opponent for Engine {
    fn move_uci(&mut self, fen: &str) -> Result<String> {
        self.stockfish.play_move(fen, self.movetime_ms)
    }
}

/// The shape of a match.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchConfig {
    /// Games to play; colours alternate, so the model is white in even ones.
    pub games: usize,
    /// Random opening plies, played from the start position before the engines
    /// are asked anything.
    pub opening_plies: usize,
    /// Adjudication: a game that reaches this many plies from the opening is a
    /// draw.
    pub max_plies: usize,
    /// Seed for the openings and for the model's (temperature-zero) decoding.
    pub seed: u64,
}

/// The tally.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MatchOutcome {
    /// Games the model won.
    pub wins: usize,
    /// Games drawn.
    pub draws: usize,
    /// Games the model lost.
    pub losses: usize,
}

impl MatchOutcome {
    /// Games counted.
    pub fn games(&self) -> usize {
        self.wins + self.draws + self.losses
    }

    /// Score from the model's side: a draw is half a win.
    pub fn score(&self) -> f64 {
        (self.wins as f64 + 0.5 * self.draws as f64) / self.games() as f64
    }

    /// One line, so a match can be diffed as a file.
    pub fn line(&self) -> String {
        format!(
            "games {} wins {} draws {} losses {} score {:.3}",
            self.games(),
            self.wins,
            self.draws,
            self.losses,
            self.score()
        )
    }
}

/// Plays `config.games` games between `net` and `opponent`.
///
/// The model is white in even games and black in odd ones, so colours are
/// balanced to within one game. A game ends on checkmate, stalemate,
/// insufficient material, the fifty-move rule, or `max_plies`, the last four of
/// which are draws.
pub fn play_match(
    net: &PolicyNet,
    device: &Device,
    opponent: &mut dyn Opponent,
    config: &MatchConfig,
) -> Result<MatchOutcome> {
    if config.games == 0 {
        bail!("a match needs at least one game");
    }
    let mut rng = Rng::new(config.seed);
    let mut outcome = MatchOutcome::default();

    for game in 0..config.games {
        let model_is_white = game % 2 == 0;
        let mut position = startpos();
        for _ in 0..config.opening_plies {
            let legals = legal_moves(&position);
            if legals.is_empty() {
                break;
            }
            position = play(&position, legals[rng.below(legals.len())])?;
        }

        let mut plies = 0usize;
        let result = loop {
            let model_to_move = (position.turn() == shakmaty::Color::White) == model_is_white;
            if position.is_checkmate() {
                break if model_to_move { -1 } else { 1 };
            }
            if position.is_stalemate()
                || position.is_insufficient_material()
                || position.halfmoves() >= 100
                || plies >= config.max_plies
            {
                break 0;
            }

            let mv = if model_to_move {
                choose_move(net, &position, device, 0.0, &mut rng)?
                    .context("the model had no legal move in a non-terminal position")?
            } else {
                let fen = to_fen(&position);
                let uci = opponent.move_uci(&fen)?;
                let legals = legal_moves(&position);
                lookup_uci(&legals, &uci)
                    .with_context(|| format!("opponent returned illegal move `{uci}` in `{fen}`"))?
            };
            position = play(&position, mv)?;
            plies += 1;
        };

        match result {
            1 => outcome.wins += 1,
            0 => outcome.draws += 1,
            _ => outcome.losses += 1,
        }
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ModelConfig, ModelVariant};

    /// An opponent that always plays the first legal move, so the test does not
    /// need a Stockfish binary and the games are still decided by chess rules.
    struct FirstLegal;

    impl Opponent for FirstLegal {
        fn move_uci(&mut self, fen: &str) -> Result<String> {
            let position = crate::board::position::from_fen(fen)?;
            let legals = legal_moves(&position);
            let mv = legals.first().context("no legal move")?;
            Ok(crate::board::mv::to_uci(*mv))
        }
    }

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

    #[test]
    fn every_game_reaches_a_result() {
        let outcome = play_match(
            &tiny_net(),
            &Device::Cpu,
            &mut FirstLegal,
            &MatchConfig {
                games: 3,
                opening_plies: 2,
                max_plies: 8,
                seed: 11,
            },
        )
        .unwrap();
        assert_eq!(outcome.games(), 3);
        assert_eq!(outcome.wins + outcome.draws + outcome.losses, 3);
        assert!((0.0..=1.0).contains(&outcome.score()));
        assert!(outcome.line().contains("games 3"));
    }

    #[test]
    fn a_zero_game_match_is_refused() {
        let error = play_match(
            &tiny_net(),
            &Device::Cpu,
            &mut FirstLegal,
            &MatchConfig {
                games: 0,
                opening_plies: 0,
                max_plies: 4,
                seed: 1,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("at least one game"), "{error}");
    }
}
