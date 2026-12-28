//! Teach a [`num9_core::brain`] network from games already played, by `teach`:
//!
//!     cargo run --release --bin study -- --out DIR --init FILE [--hours H]
//!         [--rate R] [--final-rate R] [--looks SHARE] [--blend L]
//!         [--threads T] GAMES...
//!
//! GAMES are directories with `NNNNN.bin` (games) and `NNNNN.looks` (turns on
//! which a player looked ahead), such as a `teach` run's `games/`. Lessons
//! come from looks: a position after a move that was looked into, with what
//! looking ahead expects from there. With --looks below 1, only that share
//! does, and the rest comes from the games, with the targets `teach` uses
//! (--blend); but the luck in those drowns out what the looks have to teach.
//! The learning rate falls from --rate to --final-rate over the hours given.
//!
//! The looks of the last two files are kept for testing: `log.csv` in DIR
//! has how far the network is from them, move against move, and the points a
//! turn its choices lose by them. `latest.txt` there holds the averaged
//! weights and `state.txt` everything needed to go on: the same command
//! continues a run that was stopped.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use num9_core::brain::{Brain, Buffers};
use num9_core::sight::Scene;
use num9_core::teach::{Lesson, Look, Pupil, Record};
use num9_core::Rng;

/// Positions in a step.
const BATCH: usize = 512;
/// Positions of a game to learn from, as in `teach`.
const TURNS: usize = 18;
/// Hours between tests.
const TEST: f64 = 0.1;

fn usage() -> ! {
    eprintln!("usage: study --out DIR --init FILE [--hours H] [--rate R] [--final-rate R] [--looks SHARE] [--blend L] [--threads T] GAMES...");
    std::process::exit(2)
}

/// Write through a second file, so that stopping halfway loses nothing.
fn save(path: &Path, text: &str) {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, text).expect("save");
    fs::rename(&tmp, path).expect("save");
}

/// On average, how far apart from the looks `brain` puts two moves, and how
/// much its choices lose by them.
fn test(brain: &Brain, looks: &[Look], threads: usize) -> (f64, f64) {
    let part = looks.len().div_ceil(threads);
    let sums = thread::scope(|s| {
        let jobs = looks.chunks(part).map(|looks| {
            s.spawn(move || {
                let mut buf = Buffers::default();
                let (mut var, mut lost) = (0.0, 0.0);
                for l in looks {
                    let (_, v) = l.error(brain, &mut buf);
                    var += v;
                    lost += l.lost(brain, &mut buf);
                }
                (var, lost)
            })
        });
        let jobs: Vec<_> = jobs.collect();
        let sums = jobs.into_iter().map(|j| j.join().unwrap());
        sums.fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
    });
    let n = looks.len() as f64;
    ((sums.0 / n).sqrt(), sums.1 / n)
}

fn main() {
    let (mut out, mut init, mut dirs) = (None, None, Vec::new());
    let (mut hours, mut share, mut blend) = (1.0f64, 1.0f64, 0.7f32);
    let (mut rate, mut final_rate) = (1e-3f32, 3e-5f32);
    let mut threads = thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2));
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        let real = |s: String| s.parse::<f64>().unwrap_or_else(|_| usage());
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value())),
            "--init" => init = Some(value()),
            "--hours" => hours = real(value()),
            "--rate" => rate = real(value()) as f32,
            "--final-rate" => final_rate = real(value()) as f32,
            "--looks" => share = real(value()),
            "--blend" => blend = real(value()) as f32,
            "--threads" => threads = real(value()) as usize,
            _ if a.starts_with("--") => usage(),
            _ => dirs.push(a),
        }
    }
    let (Some(out), Some(init), false) = (out, init, dirs.is_empty()) else {
        usage()
    };
    fs::create_dir_all(&out).expect("make --out");
    let mut files: Vec<PathBuf> = Vec::new();
    for dir in &dirs {
        let dir = fs::read_dir(dir).expect("read GAMES");
        let mut here: Vec<PathBuf> = dir.map(|e| e.unwrap().path()).collect();
        here.sort();
        files.extend(here);
    }
    let with = |ext: &str| {
        let some = files
            .iter()
            .filter(|p| p.extension().is_some_and(|x| x == ext));
        let some = some.map(|p| fs::read(p).expect("read GAMES"));
        some.filter(|b| !b.is_empty()).collect::<Vec<_>>()
    };
    let games: Vec<Record> = with("bin")
        .iter()
        .flat_map(|b| b.chunks_exact(Record::BYTES).map(Record::from_bytes))
        .collect();
    let looks = with("looks");
    let read = |files: &[Vec<u8>]| -> Vec<Look> {
        let looks = files.iter().flat_map(|b| b.chunks_exact(Look::BYTES));
        looks.map(Look::from_bytes).collect()
    };
    let (known, held) = looks.split_at(looks.len().saturating_sub(2));
    let (known, held) = (read(known), read(held));
    // The same sample every time, so that tests can be compared.
    let held: Vec<Look> = held.into_iter().step_by(4).collect();

    let (state, log) = (out.join("state.txt"), out.join("log.csv"));
    let (mut pupil, before) = match fs::read_to_string(&state) {
        Ok(text) => {
            let (first, rest) = text.split_once('\n').expect("state.txt");
            let before: f64 = first.parse().expect("state.txt");
            (Pupil::from_text(rest).expect("state.txt"), before)
        }
        Err(_) => {
            let text = fs::read_to_string(init).expect("read --init");
            let brain = Brain::from_text(&text).expect("--init holds a brain");
            fs::write(&log, "hours,lessons,loss,rate,move_error,lost\n").expect("log");
            (Pupil::new(brain), 0.0)
        }
    };
    let weights: usize = pupil.brain.groups().iter().map(|g| g.len()).sum();
    println!(
        "{weights} weights, {} games, {} looks, {} for testing",
        games.len(),
        known.len(),
        held.len()
    );
    let start = Instant::now();
    let mut rng = Rng::new(0x7374_7564_7900_0000 ^ pupil.steps);
    let mut next = before;
    let (mut loss, mut steps) = (0.0, 0);
    loop {
        let elapsed = before + start.elapsed().as_secs_f64() / 3600.0;
        let at = (elapsed / hours).min(1.0) as f32;
        let now =
            final_rate + (rate - final_rate) * 0.5 * (1.0 + (std::f32::consts::PI * at).cos());
        if elapsed >= next || elapsed >= hours {
            let (apart, lost) = test(&pupil.average, &held, threads);
            let lessons = pupil.steps * BATCH as u64;
            let loss = loss / f64::max(steps as f64, 1.0);
            let line = format!("{elapsed:.3},{lessons},{loss:.3},{now:.2e},{apart:.4},{lost:.4}\n");
            print!("{line}");
            let file = fs::OpenOptions::new().append(true).open(&log);
            let mut file = file.expect("log");
            file.write_all(line.as_bytes()).expect("log");
            save(&out.join("latest.txt"), &pupil.average.to_text());
            save(&state, &format!("{elapsed}\n{}", pupil.to_text()));
            (next, steps) = (elapsed + TEST, 0);
        }
        if elapsed >= hours {
            break;
        }
        if steps == 0 {
            loss = 0.0;
        }
        let picks: Vec<(bool, usize, usize, usize)> = (0..BATCH)
            .map(|_| {
                let looked = games.is_empty()
                    || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 <= share;
                let (a, b) = if looked {
                    let l = rng.below(known.len());
                    (l, rng.below(known[l].judged.len()))
                } else {
                    (rng.below(games.len()), 1 + rng.below(TURNS))
                };
                (looked, a, b, rng.below(4))
            })
            .collect();
        let (full, _) = pupil.step(BATCH, threads, now, &|k| {
            let (looked, a, b, quarters) = picks[k];
            let ((board, left), target) = if looked {
                (known[a].position(b, quarters), known[a].judged[b].1)
            } else {
                let target = games[a].targets(blend)[b - 1];
                (games[a].position(b, quarters), target)
            };
            Lesson {
                scene: Scene::new(&board, &left),
                target,
            }
        });
        loss += full;
        steps += 1;
    }
}
