//! Fast NMBR 9 engine, ported from the original Python `num9` package.
//!
//! The move generator reproduces the Python `Board.find_valid_moves` exactly
//! (same moves, same order) and the strategies make the same decisions as the
//! Python ones; `tests/golden.rs` checks both against fixtures recorded from
//! the Python engine before it was removed.

pub mod board;
pub mod brain;
pub mod conv;
pub mod elo;
pub mod endgame;
pub mod exact;
pub mod freeorder;
pub mod game;
pub mod ideas;
pub mod learn;
pub mod luck;
pub mod matching;
pub mod nrpa;
pub mod piece;
pub mod ready;
pub mod rng;
pub mod rollout;
pub mod shapes;
pub mod sight;
pub mod solver;
pub mod strategies;
pub mod support;
pub mod teach;
pub mod tower;

#[cfg(feature = "python")]
mod python;

pub use board::{Board, Move, PlaceError, DEPTH, HEIGHT, WIDTH};
pub use rng::Rng;
pub use strategies::{Decision, SolidWeights, Strategy};
