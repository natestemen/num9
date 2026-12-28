//! Full games: shuffle the twenty tiles and let a strategy place them in turn.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::thread;

use crate::board::Board;
use crate::rng::Rng;
use crate::strategies::Strategy;

/// Tiles in a game: two of each value 0-9.
pub const TILES: usize = 20;

/// The twenty tiles (two of each value) in a random order.
pub fn shuffled_tiles(rng: &mut Rng) -> Vec<u8> {
    let mut tiles: Vec<u8> = (0..2).flat_map(|_| 0..10u8).collect();
    rng.shuffle(&mut tiles);
    tiles
}

/// Play `tiles` in order with `strategy`, returning the final board.
pub fn play_tiles(strategy: &Strategy, tiles: &[u8], rng: &mut Rng) -> Board {
    let mut board = Board::new();
    for &value in tiles {
        let mv = strategy.choose(&board, value, rng);
        board
            .place(value, mv)
            .expect("strategies only choose legal moves");
    }
    board
}

/// Play one game with a freshly shuffled tile order.
pub fn play_game(strategy: &Strategy, rng: &mut Rng) -> Board {
    let tiles = shuffled_tiles(rng);
    play_tiles(strategy, &tiles, rng)
}

/// Scores of `games` games, game `k` seeded with `seed + k` so results do not
/// depend on how the games are split across threads.
pub fn play_games(strategy: &Strategy, games: usize, seed: u64, threads: usize) -> Vec<i64> {
    let seeds: Vec<u64> = (0..games as u64).map(|k| seed.wrapping_add(k)).collect();
    play_and(strategy, &seeds, threads, |_, board| board.score())
}

/// What `judge` makes of the final board of the game with each seed.
pub fn play_and<T: Send>(
    strategy: &Strategy,
    seeds: &[u64],
    threads: usize,
    judge: impl Fn(u64, &Board) -> T + Sync,
) -> Vec<T> {
    let games = seeds.len();
    let run = |k: usize| judge(seeds[k], &play_game(strategy, &mut Rng::new(seeds[k])));
    let threads = threads.max(1).min(games.max(1));
    if threads == 1 {
        return (0..games).map(run).collect();
    }
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(games));
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let k = next.fetch_add(1, Relaxed);
                if k >= games {
                    break;
                }
                let t = run(k);
                done.lock().unwrap().push((k, t));
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_strategy_completes_a_game() {
        for name in Strategy::NAMES {
            let s = Strategy::from_name(name).unwrap();
            let board = play_game(&s, &mut Rng::new(3));
            assert_eq!(board.pieces().len(), 20, "{name}");
        }
    }

    #[test]
    fn threading_does_not_change_results() {
        let s = Strategy::EdgesThenUp;
        assert_eq!(play_games(&s, 12, 7, 1), play_games(&s, 12, 7, 4));
    }

    #[test]
    fn keep_support_beats_low_to_base_on_the_same_deals() {
        let games = 500;
        let base = play_games(&Strategy::from_name("low_to_base").unwrap(), games, 7, 4);
        let ours = play_games(&Strategy::from_name("keep_support").unwrap(), games, 7, 4);
        let gain = ours.iter().zip(&base).map(|(a, b)| a - b).sum::<i64>() as f64 / games as f64;
        assert!(gain > 1.0, "keep_support gained only {gain:.2} a game");
    }
}
