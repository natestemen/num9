//! Play games that look ahead on every turn, and keep what that found, for
//! `study` to teach a network with:
//!
//!     cargo run --release --bin looks -- --out DIR [--hours H] [--games N]
//!         [--explore P] [--threads T] SPEC
//!
//! SPEC is a `brain:...` that looks ahead. It plays its best move, or with
//! probability --explore one of the next best few, so that the network also
//! sees what comes of mistakes. Each file in DIR has --games games, in the
//! form `teach` writes them. Files already there are kept and new ones added
//! after them, so stopping loses no more than the one being played; keep
//! --games as it was then, as the deals are numbered by it.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use num9_core::brain::{Search, Thinker};
use num9_core::strategies::Strategy;
use num9_core::teach::Record;

/// The deals played, apart from those that `teach` and `arena` play.
const DEALS: u64 = 1 << 48;

fn usage() -> ! {
    eprintln!("usage: looks --out DIR [--hours H] [--games N] [--explore P] [--threads T] SPEC");
    std::process::exit(2)
}

/// Write through a second file, so that stopping halfway leaves no half file.
fn save(path: &Path, bytes: &[u8]) {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes).expect("save");
    fs::rename(&tmp, path).expect("save");
}

fn main() {
    let (mut out, mut spec) = (None, None);
    let (mut hours, mut games, mut explore) = (1.0f64, 500usize, 0.1f64);
    let mut threads = thread::available_parallelism().map_or(1, |n| n.get());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        let real = |s: String| s.parse::<f64>().unwrap_or_else(|_| usage());
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(value())),
            "--hours" => hours = real(value()),
            "--games" => games = real(value()) as usize,
            "--explore" => explore = real(value()),
            "--threads" => threads = real(value()) as usize,
            _ if a.starts_with("--") || spec.is_some() => usage(),
            _ => spec = Some(a),
        }
    }
    let (Some(out), Some(spec)) = (out, spec) else {
        usage()
    };
    let player = Strategy::from_spec(&spec).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let Strategy::Brain { net, search } = &player else {
        eprintln!("only a brain:... looks ahead with a network");
        std::process::exit(2)
    };
    if search.top == 0 {
        eprintln!("{spec} doesn't look ahead: give it top=5");
        std::process::exit(2)
    }
    fs::create_dir_all(&out).expect("make --out");
    // On the turns it doesn't look (the first and the last two).
    let quick = Search {
        keep: search.keep,
        ..Search::default()
    };
    let start = Instant::now();
    for file in 0.. {
        let path = out.join(format!("{file:05}.bin"));
        if path.exists() {
            continue;
        }
        if start.elapsed().as_secs_f64() >= hours * 3600.0 {
            break;
        }
        let next = AtomicUsize::new(0);
        let mut played: Vec<_> = thread::scope(|s| {
            let jobs = (0..threads).map(|_| {
                s.spawn(|| {
                    let mut thinker = Thinker::new(net);
                    let mut played = Vec::new();
                    loop {
                        let n = next.fetch_add(1, Ordering::Relaxed);
                        if n >= games {
                            return played;
                        }
                        let deal = DEALS + (file * games + n) as u64;
                        let game =
                            Record::play_looking(&mut thinker, deal, quick, explore, 1.0, *search);
                        played.push((n, game));
                    }
                })
            });
            let jobs: Vec<_> = jobs.collect();
            jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
        });
        played.sort_by_key(|p| p.0);
        let looks: Vec<u8> = played
            .iter()
            .flat_map(|(_, (_, looks))| looks.iter().flat_map(|l| l.to_bytes()))
            .collect();
        let records: Vec<u8> = played.iter().flat_map(|(_, (r, _))| r.to_bytes()).collect();
        // The looks first: a file counts once its games are there.
        save(&path.with_extension("looks"), &looks);
        save(&path, &records);
        let score: usize = played.iter().map(|(_, (r, _))| r.score()).sum();
        println!(
            "{file:05}: {games} games, {:.2} points on average, {:.2} hours",
            score as f64 / games as f64,
            start.elapsed().as_secs_f64() / 3600.0
        );
    }
}
