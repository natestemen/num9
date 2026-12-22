//! How far below hindsight do we play? For each deal, the score of the best
//! play found knowing the order of the tiles (nested Monte Carlo search, as
//! `solve`), next to a strategy's score on the same deal:
//!
//!     cargo run --release --bin ceiling -- [--games N] [--seed S]
//!         [--level L] [--per-layer K] [--strategy SPEC] [--out FILE]
//!
//! Deals are seeded as in `arena` (deal k is game seed + k there), so the
//! strategy's scores match arena's. One tab-separated line per deal goes to
//! FILE (default `runs/ceiling/ceiling.tsv`): seed, tiles, the strategy's
//! score, the hindsight score, and both plays as value@level:row:col:rotation
//! moves (which `num9 --replay` reads). Deals already in FILE are skipped,
//! so an interrupted run picks up where it stopped.
//!
//! The search finds good plays, not provably best ones: the hindsight scores
//! are lower bounds on the true ceiling.
//!
//! `--reuse FILE` takes the hindsight plays of deals already in FILE instead
//! of searching them again, so a new strategy can be compared cheaply.
//!
//! With `--resume-from FILE --turns 5,10,15` it reads the plays in FILE (as
//! written above) and, for each deal and turn t, keeps the first t moves of
//! one play (`--prefix strategy`, the default, or `--prefix hindsight`) and
//! searches the rest with hindsight. One line per deal and turn goes to
//! `--out` (default `runs/ceiling/resume.tsv`): seed, prefix, t, score. How
//! much the score drops below the full hindsight score is what the first t
//! moves cost; how much it sits above the strategy's own score is what it
//! lost after turn t.

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use num9_core::game::{play_tiles, shuffled_tiles};
use num9_core::solver::{verify, Nested, Solution};
use num9_core::{Board, Move, Rng, Strategy};

fn usage() -> ! {
    eprintln!(
        "usage: ceiling [--games N] [--seed S] [--level L] [--per-layer K] [--strategy SPEC] \
         [--threads T] [--out FILE] [--reuse FILE]\n       ceiling --resume-from FILE [--turns 5,10,15] \
         [--prefix strategy|hindsight] [--level L] [--per-layer K] [--out FILE]"
    );
    std::process::exit(2)
}

fn play(steps: impl Iterator<Item = (u8, Move)>) -> String {
    steps
        .map(|(v, m)| format!("{v}@{}:{}:{}:{}", m.layer, m.i, m.j, m.rot))
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_steps(text: &str) -> Vec<(u8, Move)> {
    text.split_whitespace()
        .map(|t| {
            let (v, rest) = t.split_once('@').unwrap();
            let n: Vec<usize> = rest.split(':').map(|x| x.parse().unwrap()).collect();
            (v.parse().unwrap(), Move::new(n[0], n[1], n[2], n[3]))
        })
        .collect()
}

/// The `--resume-from` mode (see the module docs).
fn resume(nested: &Nested, from: &PathBuf, turns: &[usize], prefix: &str, out: &PathBuf) {
    let column = match prefix {
        "strategy" => 4,
        "hindsight" => 5,
        _ => usage(),
    };
    let text = fs::read_to_string(from).unwrap_or_else(|e| {
        eprintln!("can't read {}: {e}", from.display());
        std::process::exit(2)
    });
    let done: HashSet<(u64, usize)> = fs::read_to_string(out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f.len() == 4 && f[1] == prefix)
                .then(|| Some((f[0].parse().ok()?, f[2].parse().ok()?)))?
        })
        .collect();
    let mut jobs = Vec::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let seed: u64 = f[0].parse().unwrap();
        let tiles: Vec<u8> = f[1].split(',').map(|v| v.parse().unwrap()).collect();
        let steps = parse_steps(f[column]);
        for &t in turns {
            if !done.contains(&(seed, t)) {
                jobs.push((seed, t, tiles.clone(), steps.clone()));
            }
        }
    }
    if let Some(dir) = out.parent() {
        fs::create_dir_all(dir).unwrap();
    }
    let new_file = !out.exists();
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(out)
        .unwrap();
    if new_file {
        writeln!(file, "seed\tprefix\tturn\tscore").unwrap();
    }
    eprintln!(
        "{} searches to go ({} already in {})",
        jobs.len(),
        done.len(),
        out.display()
    );
    let start = Instant::now();
    let stop = AtomicBool::new(false);
    for (n, (seed, t, tiles, steps)) in jobs.iter().enumerate() {
        let mut board = Board::new();
        for &(v, mv) in &steps[..*t] {
            assert_eq!(v, tiles[board.pieces().len()]);
            board.place(v, mv).expect("recorded moves are legal");
        }
        let sol = nested.solve_from(&board, &tiles[*t..], *seed, &stop, |_, _| {});
        let mut all: Vec<Move> = steps[..*t].iter().map(|s| s.1).collect();
        all.extend(&sol.moves);
        assert_eq!(verify(tiles, &all), Ok(sol.score));
        writeln!(file, "{seed}\t{prefix}\t{t}\t{}", sol.score).unwrap();
        file.flush().unwrap();
        let k = (n + 1) as f64;
        eprintln!(
            "deal {seed}, {prefix}'s first {t} moves: {}   ({:.0}s left)",
            sol.score,
            start.elapsed().as_secs_f64() / k * (jobs.len() as f64 - k)
        );
    }
}

fn main() {
    let mut games = 200usize;
    let mut seed = 1u64;
    let mut nested = Nested {
        level: 3,
        per_layer: 8,
        ..Nested::default()
    };
    let mut spec = "monte_carlo".to_string();
    let mut out: Option<PathBuf> = None;
    let mut resume_from: Option<PathBuf> = None;
    let mut reuse: Option<PathBuf> = None;
    let mut turns = vec![5, 10, 15];
    let mut prefix = "strategy".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().unwrap_or_else(|| usage());
        let num = || value.parse::<usize>().unwrap_or_else(|_| usage());
        match flag.as_str() {
            "--games" => games = num(),
            "--seed" => seed = num() as u64,
            "--level" => nested.level = num(),
            "--per-layer" => nested.per_layer = num(),
            "--threads" => nested.threads = num().max(1),
            "--strategy" => spec = value,
            "--out" => out = Some(PathBuf::from(value)),
            "--reuse" => reuse = Some(PathBuf::from(value)),
            "--resume-from" => resume_from = Some(PathBuf::from(value)),
            "--prefix" => prefix = value,
            "--turns" => {
                turns = value
                    .split(',')
                    .map(|t| t.trim().parse().ok().filter(|&t: &usize| t < 20))
                    .collect::<Option<_>>()
                    .unwrap_or_else(|| usage())
            }
            _ => usage(),
        }
    }
    if let Some(from) = resume_from {
        let out = out.unwrap_or_else(|| PathBuf::from("runs/ceiling/resume.tsv"));
        return resume(&nested, &from, &turns, &prefix, &out);
    }
    let out = out.unwrap_or_else(|| PathBuf::from("runs/ceiling/ceiling.tsv"));
    let strategy = Strategy::from_spec(&spec).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });

    let done: HashSet<u64> = fs::read_to_string(&out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split('\t').next()?.parse().ok())
        .collect();
    let todo: Vec<u64> = (0..games as u64)
        .map(|k| seed + k)
        .filter(|s| !done.contains(s))
        .collect();
    if let Some(dir) = out.parent() {
        fs::create_dir_all(dir).unwrap();
    }
    let new_file = !out.exists();
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out)
        .unwrap();
    if new_file {
        writeln!(
            file,
            "seed\ttiles\t{spec}\thindsight\t{spec}_play\thindsight_play"
        )
        .unwrap();
    }
    eprintln!(
        "{} deals to go ({} already in {}); hindsight: nested level {}, per_layer {}",
        todo.len(),
        done.len(),
        out.display(),
        nested.level,
        nested.per_layer
    );

    // Hindsight plays already found for these deals (--reuse FILE, written
    // by an earlier run), so only the strategy has to play.
    let mut known: HashMap<u64, Solution> = HashMap::new();
    if let Some(path) = &reuse {
        for line in fs::read_to_string(path).unwrap().lines().skip(1) {
            let f: Vec<&str> = line.split('\t').collect();
            let moves: Vec<Move> = parse_steps(f[5]).into_iter().map(|s| s.1).collect();
            known.insert(
                f[0].parse().unwrap(),
                Solution {
                    score: f[3].parse().unwrap(),
                    moves,
                },
            );
        }
    }
    let start = Instant::now();
    let stop = AtomicBool::new(false);
    let (mut sum_s, mut sum_h) = (0i64, 0i64);
    for (n, &s) in todo.iter().enumerate() {
        // Exactly arena's game: the deal and then the strategy's play draw
        // from one generator seeded with the deal's seed.
        let mut rng = Rng::new(s);
        let tiles = shuffled_tiles(&mut rng);
        let board: Board = play_tiles(&strategy, &tiles, &mut rng);
        let sol = match known.get(&s) {
            Some(sol) => sol.clone(),
            None => nested.solve(&tiles, s, &stop, |_, _| {}),
        };
        assert_eq!(verify(&tiles, &sol.moves), Ok(sol.score));
        let ours = board.score();
        sum_s += ours;
        sum_h += sol.score;
        let list = tiles
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            file,
            "{s}\t{list}\t{ours}\t{}\t{}\t{}",
            sol.score,
            play(board.pieces().iter().map(|p| (p.value, p.mv))),
            play(tiles.iter().copied().zip(sol.moves.iter().copied())),
        )
        .unwrap();
        file.flush().unwrap();
        let k = (n + 1) as f64;
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "deal {s}: {spec} {ours}, hindsight {}   (this run: {:.1} vs {:.1} over {} deals; \
             {:.0}s left)",
            sol.score,
            sum_s as f64 / k,
            sum_h as f64 / k,
            n + 1,
            elapsed / k * (todo.len() as f64 - k)
        );
    }
}
