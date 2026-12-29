//! Strategies head to head on the same deals:
//!
//!     cargo run --release --bin arena -- [--games N] [--seed S] [--threads T]
//!         [--baseline SPEC] [--luck SPEC] [--memory FILE] [--elo] [--readme] SPEC...
//!
//! Every strategy plays deals seed, seed + 1, ... (the same tiles in the same
//! order for all of them), so the difference between two strategies on the
//! same deals is measured far more precisely than their separate averages.
//! Prints a markdown table: each strategy's average (± standard error), and
//! its average difference from the baseline on the same deals (± standard
//! error) with how often it won, tied and lost. A SPEC is a strategy name with
//! optional settings, e.g. `monte_carlo:policy=keep_support,rollouts=128`
//! (see `Strategy::from_spec`). With --readme the table also replaces the one
//! between the arena markers in README.md.
//!
//! With --luck, a `brain:...` SPEC judges how lucky the draws of each game
//! were (see `num9_core::luck`), and strategies are compared by their scores
//! less that luck: the same on average, but far steadier, so a few hundred
//! games tell as much as thousands.
//!
//! With --elo, a ladder follows: Elo ratings from every pair's wins (see
//! `num9_core::elo`), best first, the baseline at 1000. An Elo rating says
//! how often a strategy wins, not by how much; the averages say that.
//!
//! With --memory, the games in FILE aren't played again, and the others are
//! added to it as they finish. It goes by the SPECs alone: start a new FILE
//! when a strategy or its weights change.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

use num9_core::brain::Thinker;
use num9_core::elo::ratings;
use num9_core::game::play_and;
use num9_core::luck::luck;
use num9_core::Strategy;

struct Run {
    spec: String,
    /// Each game's score, and that less its luck (or the score again).
    scores: Vec<(i64, f64)>,
    /// Games played for this run (not remembered), and how long they took.
    played: usize,
    seconds: f64,
}

/// Games played before, by strategy, judge of luck and seed; and the file
/// that new ones go to.
#[derive(Default)]
struct Memory {
    games: HashMap<(String, String, u64), (i64, f64)>,
    file: Option<Mutex<fs::File>>,
}

impl Memory {
    fn open(path: &str) -> Memory {
        let text = fs::read_to_string(path).unwrap_or_default();
        let games = text.lines().filter_map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            let &[spec, judge, seed, score, fair] = &f[..] else {
                return None; // cut off
            };
            let key = (spec.to_string(), judge.to_string(), seed.parse().ok()?);
            Some((key, (score.parse().ok()?, fair.parse().ok()?)))
        });
        let file = fs::OpenOptions::new().append(true).create(true).open(path);
        Memory {
            games: games.collect(),
            file: Some(Mutex::new(file.expect("open --memory"))),
        }
    }
}

fn strategy(spec: &str) -> Strategy {
    Strategy::from_spec(spec).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    })
}

/// Play what isn't remembered of the games from `seed` on.
fn run(
    spec: &str,
    judge: &Option<(String, Strategy)>,
    (seed, games): (u64, usize),
    threads: usize,
    memory: &Memory,
) -> Run {
    let player = strategy(spec);
    let named = judge.as_ref().map_or("", |j| &j.0);
    let key = |s: u64| (spec.to_string(), named.to_string(), s);
    let seeds: Vec<u64> = (0..games as u64).map(|k| seed + k).collect();
    let mut known: HashMap<u64, (i64, f64)> = seeds
        .iter()
        .filter_map(|&s| Some((s, *memory.games.get(&key(s))?)))
        .collect();
    let todo: Vec<u64> = seeds
        .iter()
        .copied()
        .filter(|s| !known.contains_key(s))
        .collect();
    let start = Instant::now();
    let fresh = play_and(&player, &todo, threads, |s, board| {
        let score = board.score();
        let fair = match judge {
            Some((_, Strategy::Brain { net, search })) => {
                score as f64 - luck(&mut Thinker::new(net), board.pieces(), 0, *search)
            }
            _ => score as f64,
        };
        if let Some(file) = &memory.file {
            let line = format!("{spec}\t{named}\t{s}\t{score}\t{fair:.4}\n");
            let mut file = file.lock().unwrap();
            file.write_all(line.as_bytes()).expect("write --memory");
        }
        (s, (score, fair))
    });
    let seconds = start.elapsed().as_secs_f64();
    eprintln!("{spec}: played {} in {seconds:.1}s", todo.len());
    known.extend(fresh);
    Run {
        spec: spec.to_string(),
        scores: seeds.iter().map(|s| known[s]).collect(),
        played: todo.len(),
        seconds,
    }
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, (var / n).sqrt())
}

fn usage() -> ! {
    eprintln!(
        "usage: arena [--games N] [--seed S] [--threads T] [--baseline SPEC] [--luck SPEC] [--memory FILE] [--elo] [--readme] SPEC..."
    );
    std::process::exit(2)
}

fn main() {
    let mut games = 1000;
    let mut seed = 1;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut baseline = String::from("low_to_base");
    let (mut readme, mut elo) = (false, false);
    let (mut judge, mut memory) = (None, Memory::default());
    let mut specs = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--games" => games = value().parse().unwrap_or_else(|_| usage()),
            "--seed" => seed = value().parse().unwrap_or_else(|_| usage()),
            "--threads" => threads = value().parse().unwrap_or_else(|_| usage()),
            "--baseline" => baseline = value(),
            "--luck" => {
                let spec = value();
                let by = strategy(&spec);
                if !matches!(by, Strategy::Brain { .. }) {
                    eprintln!("--luck takes a brain:... SPEC");
                    std::process::exit(2)
                }
                judge = Some((spec, by));
            }
            "--memory" => memory = Memory::open(&value()),
            "--elo" => elo = true,
            "--readme" => readme = true,
            _ if a.starts_with("--") => usage(),
            _ => specs.push(a),
        }
    }
    if !specs.contains(&baseline) {
        specs.insert(0, baseline.clone());
    }
    let runs: Vec<Run> = specs
        .iter()
        .map(|spec| run(spec, &judge, (seed, games), threads, &memory))
        .collect();
    let base = runs.iter().find(|r| r.spec == baseline).unwrap();
    let (less, column, rule) = match judge {
        Some(_) => (", less luck,", " avg less luck |", " --- |"),
        None => ("", "", ""),
    };
    let mut table = format!(
        "`arena --games {games} --seed {seed}`: {games} deals, the same for every strategy; ± is one standard error.\n\n\
         | strategy | avg |{column} vs {baseline}{less} on the same deals | wins / ties / losses | games/s ({threads} threads) |\n\
         | --- | --- |{rule} --- | --- | --- |\n"
    );
    for r in &runs {
        let column = |of: fn(&(i64, f64)) -> f64| {
            let (avg, se) = mean_se(&r.scores.iter().map(of).collect::<Vec<_>>());
            format!(" {avg:.2} ± {se:.2} |")
        };
        let mut averages = column(|s| s.0 as f64);
        if judge.is_some() {
            averages += &column(|s| s.1);
        }
        let versus = if r.spec == baseline {
            ("".to_string(), "".to_string())
        } else {
            let pairs = || r.scores.iter().zip(&base.scores);
            let (m, e) = mean_se(&pairs().map(|(a, b)| a.1 - b.1).collect::<Vec<_>>());
            let wins = pairs().filter(|(a, b)| a.0 > b.0).count();
            let ties = pairs().filter(|(a, b)| a.0 == b.0).count();
            (
                format!("{m:+.2} ± {e:.2}"),
                format!("{wins} / {ties} / {}", games - wins - ties),
            )
        };
        let speed = match r.played {
            0 => "".to_string(),
            n => format!("{:.1}", n as f64 / r.seconds),
        };
        table += &format!(
            "| `{}` |{averages} {} | {} | {speed} |\n",
            r.spec, versus.0, versus.1
        );
    }
    if elo {
        let mut ladder: Vec<&Run> = vec![base];
        ladder.extend(runs.iter().filter(|r| r.spec != baseline));
        let scores: Vec<Vec<i64>> = ladder
            .iter()
            .map(|r| r.scores.iter().map(|s| s.0).collect())
            .collect();
        let rated = ratings(&scores.iter().map(|s| &s[..]).collect::<Vec<_>>());
        let mut ladder: Vec<(&Run, (f64, f64))> = ladder.into_iter().zip(rated).collect();
        ladder.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        table += "\n| | strategy | Elo | avg |\n| --- | --- | --- | --- |\n";
        for (place, (r, (rating, error))) in (1..).zip(ladder) {
            let (avg, _) = mean_se(&r.scores.iter().map(|s| s.0 as f64).collect::<Vec<_>>());
            table += &format!(
                "| {place} | `{}` | {:.0} ± {error:.0} | {avg:.1} |\n",
                r.spec,
                1000.0 + rating
            );
        }
    }
    print!("{table}");
    if readme {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../README.md");
        let text = fs::read_to_string(path).expect("read README.md");
        let (start, end) = ("<!-- arena:start -->\n", "<!-- arena:end -->");
        let (a, b) = (text.find(start), text.find(end));
        let (Some(a), Some(b)) = (a, b) else {
            eprintln!("README.md has no arena markers");
            std::process::exit(1)
        };
        let updated = format!("{}{start}{table}{}", &text[..a], &text[b..]);
        fs::write(path, updated).expect("write README.md");
        eprintln!("README.md updated");
    }
}
