//! Teach the `num9_core::learn` evaluator by playing against itself:
//!
//!     cargo run --release --bin selfplay -- [--hours 8] [--games 2000]
//!         [--explore 0.05] [--top K --samples S] [--init FILE] [--conv] [--rate R]
//!         [--out runs/selfplay] [--resume]
//!
//! Starts from random weights (or from --init, or with --resume from
//! DIR/latest.txt; a network from --init that sees only the summary is
//! widened to see the picture too, its new inputs weighted zero; with
//! --conv, it gets convolutional filters scanning the picture in front of
//! it instead, also weighted zero to begin with: see `num9_core::conv`) and repeats until the time is up: play a batch of games
//! on every core, each tile going where the network rates it best (a random
//! legal move with probability --explore); label every position it chose
//! with the points actually scored after it; train the network on a buffer
//! of recent positions.
//!
//! With --top K, moves are chosen by searching one tile ahead: the K moves
//! the network rates best, each judged by the best reply to S draws of the
//! next tile (see `num9_core::learn::Lookahead`). The network then learns
//! what search-guided play scores, so the search's lookahead is distilled
//! into it (expert iteration). The search player is measured every fifth
//! batch, the plain network after every batch.
//!
//! After each batch it plays 200 fixed deals without exploring and writes:
//!
//! - DIR/log.csv: the learning curve, next to keep_support and matching
//!   on the same deals;
//! - DIR/report.md: the curve so far and the habits it has picked up (where
//!   each value ends up, how tall its stacks are), next to keep_support's;
//! - DIR/latest.txt and DIR/best.txt: the weights (see `Model::to_text`).

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::thread;
use std::time::Instant;

use num9_core::conv::ConvNet;
use num9_core::game::{play_tiles, shuffled_tiles};
use num9_core::learn::{choose, Lookahead, Model, Net, Seen, FEATURES, PICTURE, SCALE};
use num9_core::{Board, Rng, Strategy};

const EVAL_DEALS: usize = 200;
const EVAL_SEED: u64 = 900_000;
const BUFFER: usize = 200_000;
const BATCH: usize = 128;
/// A new network sees the summary and the picture (see `num9_core::learn`).
const SIZES: [usize; 4] = [FEATURES + PICTURE, 64, 32, 1];

fn usage() -> ! {
    eprintln!(
        "usage: selfplay [--hours H] [--games N] [--explore P] [--top K --samples S] [--init FILE] [--conv] [--rate R] [--out DIR] [--resume]"
    );
    std::process::exit(2)
}

/// One game: the final board and, for each position the network chose
/// (all but the last), what it saw and the points scored after it.
fn game(
    net: &Model,
    tiles: &[u8],
    look: Lookahead,
    explore: f64,
    rng: &mut Rng,
) -> (Board, Vec<(Seen, f32)>) {
    let mut board = Board::new();
    let mut seen = Vec::with_capacity(tiles.len());
    for (k, &v) in tiles.iter().enumerate() {
        let (mv, x) = choose(net, &board, v, look, explore, rng);
        board.place(v, mv).expect("a legal move");
        if k + 1 < tiles.len() {
            seen.push((x, board.score()));
        }
    }
    let end = board.score();
    let samples = seen
        .into_iter()
        .map(|(x, s)| (x, (end - s) as f32 / SCALE))
        .collect();
    (board, samples)
}

/// Run `f(k)` for k in 0..n on every core, results in order.
fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(n.max(1));
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    thread::scope(|s| {
        let chunks: Vec<_> = out.chunks_mut(n.div_ceil(threads)).enumerate().collect();
        for (c, chunk) in chunks {
            let f = &f;
            let start = c * n.div_ceil(threads);
            s.spawn(move || {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(f(start + i));
                }
            });
        }
    });
    out.into_iter().map(|t| t.expect("every job ran")).collect()
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, (var / n).sqrt())
}

/// Habits on finished boards: per value, the average level and the share
/// left on the ground; the average top level.
fn habits(boards: &[Board]) -> ([f64; 10], [f64; 10], f64) {
    let (mut level, mut ground, mut count) = ([0.0; 10], [0.0; 10], [0.0; 10]);
    let mut top = 0.0;
    for b in boards {
        for p in b.pieces() {
            let v = p.value as usize;
            level[v] += p.mv.layer as f64;
            ground[v] += (p.mv.layer == 0) as u8 as f64;
            count[v] += 1.0;
        }
        top += b.pieces().iter().map(|p| p.mv.layer).max().unwrap_or(0) as f64;
    }
    for v in 0..10 {
        level[v] /= count[v];
        ground[v] /= count[v];
    }
    (level, ground, top / boards.len() as f64)
}

fn main() {
    let (mut hours, mut games, mut explore) = (8.0f64, 2000usize, 0.05f64);
    let mut dir = String::from("runs/selfplay");
    let mut resume = false;
    let mut look = Lookahead { top: 0, samples: 4 };
    let mut conv = false;
    let mut init: Option<String> = None;
    let mut rate_override: Option<f32> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--hours" => hours = value().parse().unwrap_or_else(|_| usage()),
            "--games" => games = value().parse().unwrap_or_else(|_| usage()),
            "--explore" => explore = value().parse().unwrap_or_else(|_| usage()),
            "--out" => dir = value(),
            "--resume" => resume = true,
            "--top" => look.top = value().parse().unwrap_or_else(|_| usage()),
            "--samples" => look.samples = value().parse().unwrap_or_else(|_| usage()),
            "--init" => init = Some(value()),
            "--conv" => conv = true,
            "--rate" => rate_override = Some(value().parse().unwrap_or_else(|_| usage())),
            _ => usage(),
        }
    }
    std::fs::create_dir_all(&dir).expect("make the output directory");
    let log_path = format!("{dir}/log.csv");
    let (mut net, mut round, mut played) = if resume {
        let text = std::fs::read_to_string(format!("{dir}/latest.txt")).expect("read latest.txt");
        let net = Model::from_text(&text).expect("weights");
        let log = std::fs::read_to_string(&log_path).unwrap_or_default();
        let last = log.lines().last().unwrap_or("");
        let field = |k: usize| {
            last.split(',')
                .nth(k)
                .and_then(|s| s.parse().ok())
                .unwrap_or(0)
        };
        (net, field(0), field(1))
    } else {
        std::fs::write(
            &log_path,
            "round,games,hours,loss,score,se,keep_support,matching,search\n",
        )
        .expect("write the log");
        let start = init.as_ref().map(|path| {
            Model::from_text(&std::fs::read_to_string(path).expect("read --init")).expect("weights")
        });
        let net = match (start, conv) {
            // Filters in front of a network that sees only the summary.
            (Some(Model::Net(n)), true) if n.inputs() == FEATURES => {
                Model::Conv(ConvNet::from_summary_net(&n, 16, 16, &mut Rng::new(1)))
            }
            (None, true) => Model::Conv(ConvNet::from_summary_net(
                &Net::new(&[FEATURES, 64, 32, 1], &mut Rng::new(1)),
                16,
                16,
                &mut Rng::new(1),
            )),
            (_, true) => panic!("--conv needs an --init network that sees only the summary"),
            // A summary-only network widened to see the picture too.
            (Some(Model::Net(n)), false) if n.inputs() < SIZES[0] => {
                Model::Net(n.widened(SIZES[0]))
            }
            (Some(m), false) => m,
            (None, false) => Model::Net(Net::new(&SIZES, &mut Rng::new(1))),
        };
        (net, 0usize, 0usize)
    };
    let plain = Lookahead { top: 0, samples: 0 };

    // The fixed deals it is measured on, and the strategies to compare with.
    let deals: Vec<Vec<u8>> = (0..EVAL_DEALS)
        .map(|k| shuffled_tiles(&mut Rng::new(EVAL_SEED + k as u64)))
        .collect();
    let rival = |name: &str| {
        let s = Strategy::from_name(name).expect("a strategy");
        parallel(EVAL_DEALS, |k| {
            play_tiles(&s, &deals[k], &mut Rng::new(k as u64))
        })
    };
    let keep = rival("keep_support");
    let matching = rival("matching");
    let score = |bs: &[Board]| mean_se(&bs.iter().map(|b| b.score() as f64).collect::<Vec<_>>());
    let (keep_avg, _) = score(&keep);
    let (match_avg, _) = score(&matching);
    let keep_habits = habits(&keep);
    println!("on {EVAL_DEALS} fixed deals: keep_support {keep_avg:.2}, matching {match_avg:.2}");

    let start = Instant::now();
    let mut buffer: VecDeque<(Seen, f32)> = VecDeque::with_capacity(BUFFER);
    let mut rng = Rng::new(0x5e1f ^ round as u64);
    let mut curve: Vec<(usize, usize, f64)> = Vec::new();
    let mut search_curve: Vec<(usize, f64)> = Vec::new();
    let mut best = f64::MIN;
    while start.elapsed().as_secs_f64() < hours * 3600.0 {
        round += 1;
        // Play.
        let snapshot = net.clone();
        let results = parallel(games, |k| {
            let mut r = Rng::new((round as u64) << 32 | k as u64);
            let tiles = shuffled_tiles(&mut r);
            game(&snapshot, &tiles, look, explore, &mut r).1
        });
        played += games;
        let mut fresh = 0;
        for samples in results {
            for s in samples {
                if buffer.len() == BUFFER {
                    buffer.pop_front();
                }
                buffer.push_back(s);
                fresh += 1;
            }
        }
        // Learn: about two passes over the new positions, drawn from the buffer.
        let rate = rate_override.unwrap_or(if round <= 100 { 1e-3 } else { 3e-4 });
        let mut loss = 0.0;
        let steps = (2 * fresh / BATCH).max(1);
        for _ in 0..steps {
            let picks: Vec<usize> = (0..BATCH).map(|_| rng.below(buffer.len())).collect();
            // Each shown turned a random number of quarter turns: the same
            // position, as far as the score goes.
            let turned: Vec<Seen> = picks
                .iter()
                .map(|&i| buffer[i].0.turned(rng.below(4)))
                .collect();
            let xs: Vec<&Seen> = turned.iter().collect();
            let ys: Vec<f32> = picks.iter().map(|&i| buffer[i].1).collect();
            loss += net.train(&xs, &ys, rate);
        }
        loss /= steps as f32;
        // Measure.
        let boards = parallel(EVAL_DEALS, |k| {
            game(&net, &deals[k], plain, 0.0, &mut Rng::new(k as u64)).0
        });
        let (avg, se) = score(&boards);
        let searched = (look.top > 0 && round % 5 == 1).then(|| {
            let bs = parallel(EVAL_DEALS, |k| {
                game(&net, &deals[k], look, 0.0, &mut Rng::new(k as u64)).0
            });
            score(&bs).0
        });
        if let Some(s) = searched {
            search_curve.push((round, s));
        }
        let elapsed = start.elapsed().as_secs_f64() / 3600.0;
        curve.push((round, played, avg));
        let mut log = std::fs::read_to_string(&log_path).unwrap_or_default();
        writeln!(
            log,
            "{round},{played},{elapsed:.3},{loss:.5},{avg:.2},{se:.2},{keep_avg:.2},{match_avg:.2},{}",
            searched.map_or(String::new(), |s| format!("{s:.2}"))
        )
        .unwrap();
        std::fs::write(&log_path, log).expect("write the log");
        std::fs::write(format!("{dir}/latest.txt"), net.to_text()).expect("write weights");
        if avg > best {
            best = avg;
            std::fs::write(format!("{dir}/best.txt"), net.to_text()).expect("write weights");
        }
        println!(
            "round {round:4} ({played} games, {elapsed:.2} h): loss {loss:.4}, scores {avg:.2} ± {se:.2}{} (keep_support {keep_avg:.2}, matching {match_avg:.2})",
            searched.map_or(String::new(), |s| format!(", with lookahead {s:.2}"))
        );
        std::fs::write(
            format!("{dir}/report.md"),
            report(
                &curve,
                &search_curve,
                &boards,
                keep_avg,
                match_avg,
                &keep_habits,
                explore,
            ),
        )
        .expect("write the report");
    }
}

fn report(
    curve: &[(usize, usize, f64)],
    search_curve: &[(usize, f64)],
    boards: &[Board],
    keep_avg: f64,
    match_avg: f64,
    keep: &([f64; 10], [f64; 10], f64),
    explore: f64,
) -> String {
    let mut out = String::from("# Self-play\n\n");
    let _ = writeln!(
        out,
        "Average score on {EVAL_DEALS} fixed deals, playing without exploring (it explores {:.0}% of moves while learning). On the same deals keep_support scores {keep_avg:.2} and matching {match_avg:.2}.\n",
        explore * 100.0
    );
    if !search_curve.is_empty() {
        let _ = writeln!(
            out,
            "Moves were chosen by looking one tile ahead; \"with lookahead\" is that search player, measured every fifth round.\n"
        );
    }
    let _ = writeln!(
        out,
        "| round | games played | score | with lookahead |\n| --- | --- | --- | --- |"
    );
    // About twenty rows, evenly spread, and the last.
    let every = curve.len().div_ceil(20).max(1);
    for (k, (round, games, avg)) in curve.iter().enumerate() {
        if k % every == 0 || k + 1 == curve.len() {
            // The search player's latest measurement up to this round.
            let s = search_curve
                .iter()
                .rev()
                .find(|(r, _)| r <= round)
                .map_or(String::from("–"), |(_, s)| format!("{s:.2}"));
            let _ = writeln!(out, "| {round} | {games} | {avg:.2} | {s} |");
        }
    }
    let (level, ground, top) = habits(boards);
    let _ = writeln!(
        out,
        "\n## Habits now\n\nWhere each value ends up, on the same deals: its average level, and how often it stays on the ground.\n\n| value | level | on the ground | keep_support: level | on the ground |\n| --- | --- | --- | --- | --- |"
    );
    for v in 0..10 {
        let _ = writeln!(
            out,
            "| {v} | {:.2} | {:.0}% | {:.2} | {:.0}% |",
            level[v],
            ground[v] * 100.0,
            keep.0[v],
            keep.1[v] * 100.0
        );
    }
    let _ = writeln!(
        out,
        "\nAverage top level: {top:.2} (keep_support {:.2}).",
        keep.2
    );
    out
}
