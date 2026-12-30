//! Tune the weights of [`num9_core::ideas`] by trial and selection:
//!
//!     cargo run --release --bin tune -- [--rounds N] [--games G]
//!         [--seed S] [--from SPEC] [--without IDEA]... [--only IDEA]...
//!
//! Each round tries a few dozen mixes near the current one, all on the same
//! deals (new ones every round), and moves the current mix to the average of
//! the best quarter. How far each weight is varied follows how far apart
//! those were, so it narrows as they come to agree. It starts --from a spec,
//! and leaves an idea out with --without, or all but some with --only.
//! Prints the mix after every round; the last is the result. Try it in
//! `arena`, on deals it hasn't been tuned on.

use std::thread;

use num9_core::game::play_games;
use num9_core::ideas::{Ideas, COUNT, NAMES};
use num9_core::learn::normal;
use num9_core::strategies::Strategy;
use num9_core::Rng;

/// Mixes tried a round, and how many of them are kept.
const TRIED: usize = 32;
const KEPT: usize = 8;
/// How far to vary each weight at first, about what a useful one is.
const REACH: [f64; COUNT] = [
    2.0, 0.4, 0.4, 0.4, 0.1, 0.5, 0.3, 0.3, 0.2, 0.3, 0.4, 0.3, 0.5, 0.5, 0.1, 0.3, 0.3, 0.5, 0.2,
    0.2, 0.2, 0.2, 0.3, 0.3, 0.05, 0.3,
];

fn usage() -> ! {
    eprintln!("usage: tune [--rounds N] [--games G] [--seed S] [--from SPEC] [--without IDEA]... [--only IDEA]...");
    std::process::exit(2)
}

fn main() {
    let (mut rounds, mut games, mut seed) = (40usize, 160usize, 1u64);
    let mut from = Ideas::default();
    let (mut without, mut only) = (Vec::new(), Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let value = args.next().unwrap_or_else(|| usage());
        let int = || value.parse::<usize>().unwrap_or_else(|_| usage());
        let idea = || {
            let k = NAMES.iter().position(|&n| n == value);
            k.unwrap_or_else(|| usage())
        };
        match a.as_str() {
            "--rounds" => rounds = int(),
            "--games" => games = int(),
            "--seed" => seed = int() as u64,
            "--without" => without.push(idea()),
            "--only" => only.push(idea()),
            "--from" => match Strategy::from_spec(&value) {
                Ok(Strategy::Ideas(ideas)) => from = ideas,
                _ => usage(),
            },
            _ => usage(),
        }
    }
    let wanted = |k: &usize| !without.contains(k) && (only.is_empty() || only.contains(k));
    let threads = thread::available_parallelism().map_or(1, |n| n.get());
    let mut rng = Rng::new(seed);
    let mut reach = REACH;
    for k in (0..COUNT).filter(|k| !wanted(k)) {
        (from.weights[k], reach[k]) = (0.0, 0.0);
    }
    for round in 0..rounds {
        let mut tried: Vec<(f64, Ideas)> = (0..TRIED)
            .map(|n| {
                let mut ideas = from.clone();
                for k in 0..COUNT {
                    // The current mix plays too.
                    let far = if n == 0 { 0.0 } else { normal(&mut rng) as f64 };
                    ideas.weights[k] += reach[k] * far;
                }
                // Far from the deals of `arena` and of the other rounds.
                let deals = (seed << 40) + (round * games) as u64;
                let scores = play_games(&Strategy::Ideas(ideas.clone()), games, deals, threads);
                (scores.iter().sum::<i64>() as f64 / games as f64, ideas)
            })
            .collect();
        let average = tried.iter().map(|t| t.0).sum::<f64>() / TRIED as f64;
        tried.sort_by(|a, b| b.0.total_cmp(&a.0));
        for k in 0..COUNT {
            let of = |t: &(f64, Ideas)| t.1.weights[k];
            let mean = tried[..KEPT].iter().map(of).sum::<f64>() / KEPT as f64;
            let var = tried[..KEPT].iter().map(|t| (of(t) - mean).powi(2));
            let apart = (var.sum::<f64>() / (KEPT - 1) as f64).sqrt();
            // Half the way, as a few games say little about which was best.
            from.weights[k] = mean;
            reach[k] = 0.5 * reach[k] + 0.5 * apart;
        }
        let mut shown = from.clone();
        shown.weights = shown.weights.map(|w| (w * 1e3).round() / 1e3);
        println!("{round:3} {average:6.2} {}", shown.spec());
    }
}
