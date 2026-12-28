//! Grade strategies on a fixed set of positions, judged once by a deep
//! search:
//!
//!     cargo run --release --bin exam -- FILE [--make N] [--seed S]
//!         [--player SPEC] [--judge SPEC] [--games R] [--finisher SPEC]
//!         [--threads T] SPEC...
//!
//! With --make, first add N positions to FILE (starting it if need be), one
//! from each game that --player plays on deals seed, seed + 1, ..., after
//! each number of tiles in turn, with what the judge makes of the likely
//! moves. The judge, a `brain:...` SPEC, says what a move is worth by
//! looking ahead from it (its `top` best, and any other a strategy picks).
//!
//! Then every SPEC picks a move in every position. What it loses is how much
//! less its moves are worth than the best the judge knows: on average, a
//! game (the eighteen turns with a choice), and in the opening, middle and end of games. Two
//! strategies that differ little are compared far more precisely like this
//! than by their games, as long as the judge sees further than both; it
//! can't tell anything about a strategy that sees as far as it does.
//!
//! For those there is --games: where a strategy picks another move than the
//! first one does, play the rest of the game R times from both moves, with
//! the tiles in the same order, by the --finisher, a `brain:...` SPEC. The
//! difference in the scores, less the luck of the draws (see
//! `num9_core::luck`), says which was better, whatever any judge thinks.
//!
//! What strategies picked is kept in FILE.picks, by their SPECs, and isn't
//! worked out again: remove it when a strategy or its weights change.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use num9_core::brain::{Brain, Search, Thinker};
use num9_core::learn::left_after;
use num9_core::luck::luck;
use num9_core::{Board, Move, Rng, Strategy};

/// Turns with a choice to make: the first tile has one place to go, and the
/// last one's best is plain.
const TURNS: usize = 18;

fn from_move(m: &Move) -> String {
    format!("{}:{}:{}:{}", m.layer, m.i, m.j, m.rot)
}

fn to_move(s: &str) -> Option<Move> {
    let n: Vec<usize> = s
        .split(':')
        .map(|x| x.parse().ok())
        .collect::<Option<_>>()?;
    let &[layer, i, j, rot] = &n[..] else {
        return None;
    };
    Some(Move::new(layer, i, j, rot))
}

struct Question {
    before: Vec<(u8, Move)>,
    value: u8,
    judged: Vec<(Move, f64)>,
}

impl Question {
    fn board(&self) -> Board {
        let mut board = Board::new();
        for &(v, m) in &self.before {
            board.place(v, m).expect("a legal move");
        }
        board
    }

    fn worth(&self, m: Move) -> Option<f64> {
        self.judged.iter().find(|j| j.0 == m).map(|j| j.1)
    }

    /// The tiles before, the one to place, and moves with their worth.
    fn to_line(&self) -> String {
        let before: Vec<String> = self
            .before
            .iter()
            .map(|(v, m)| format!("{v}@{}", from_move(m)))
            .collect();
        let judged: Vec<String> = self
            .judged
            .iter()
            .map(|(m, w)| format!("{}={w:.4}", from_move(m)))
            .collect();
        format!(
            "{}\t{}\t{}\n",
            before.join(" "),
            self.value,
            judged.join(" ")
        )
    }

    fn from_line(line: &str) -> Option<Question> {
        let mut parts = line.split('\t');
        let before = parts.next()?.split(' ').map(|s| {
            let (v, m) = s.split_once('@')?;
            Some((v.parse().ok()?, to_move(m)?))
        });
        let before = before.collect::<Option<_>>()?;
        let value = parts.next()?.parse().ok()?;
        let judged = parts.next()?.split(' ').map(|s| {
            let (m, w) = s.split_once('=')?;
            Some((to_move(m)?, w.parse().ok()?))
        });
        Some(Question {
            before,
            value,
            judged: judged.collect::<Option<_>>()?,
        })
    }
}

/// What putting `value` at `mv` is worth to the judge.
fn judge(thinker: &mut Thinker, board: &mut Board, value: u8, mv: Move, search: Search) -> f64 {
    let left = left_after(board, value);
    let to_come: u8 = left.iter().sum();
    let mut worth = value as f64 * mv.layer as f64;
    for u in (0..10u8).filter(|&u| left[u as usize] > 0) {
        let reply = thinker.reply(board, value, mv, u, search, &mut Rng::new(0));
        worth += reply as f64 * left[u as usize] as f64 / to_come as f64;
    }
    worth
}

/// The final score after putting `value` at `mv`, less luck, with the tiles
/// left in the order `seed` gives them and `finisher` playing.
fn finish(board: &Board, value: u8, mv: Move, seed: u64, finisher: &Strategy) -> f64 {
    let mut rng = Rng::new(seed);
    let left = left_after(board, value);
    let mut tiles: Vec<u8> = (0..10u8)
        .flat_map(|v| std::iter::repeat_n(v, left[v as usize] as usize))
        .collect();
    rng.shuffle(&mut tiles);
    let mut board = board.clone();
    board.place(value, mv).expect("a legal move");
    let before = board.pieces().len();
    for v in tiles {
        let m = finisher.choose(&board, v, &mut rng);
        board.place(v, m).expect("a legal move");
    }
    let Strategy::Brain { net, .. } = finisher else {
        unreachable!("checked at the start")
    };
    let mut thinker = Thinker::new(net);
    board.score() as f64 - luck(&mut thinker, board.pieces(), before, Search::default())
}

/// Answers to questions 0 to `n - 1`, worked out on `threads` threads.
fn each<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(n));
    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Relaxed);
                if k >= n {
                    break;
                }
                let t = f(k);
                done.lock().unwrap().push((k, t));
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, (var / n).sqrt())
}

fn usage() -> ! {
    eprintln!("usage: exam FILE [--make N] [--seed S] [--player SPEC] [--judge SPEC] [--games R] [--finisher SPEC] [--threads T] SPEC...");
    std::process::exit(2)
}

fn strategy(spec: &str) -> Strategy {
    Strategy::from_spec(spec).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    })
}

fn main() {
    let (mut make, mut seed) = (0usize, 700_000u64);
    let mut threads = thread::available_parallelism().map_or(1, |n| n.get());
    let mut player = String::from("brain:file=weights/brain-2172k.txt,top=5,samples=0,finish=3");
    let mut by = String::from(
        "brain:file=weights/brain-2172k.txt,top=8,samples=0,top2=5,samples2=0,finish=4",
    );
    let mut games = 0usize;
    let mut finisher =
        String::from("brain:file=weights/brain-2172k.txt,top=3,samples=0,cut=3,keep2=4");
    let mut rest = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--make" => make = value().parse().unwrap_or_else(|_| usage()),
            "--seed" => seed = value().parse().unwrap_or_else(|_| usage()),
            "--threads" => threads = value().parse().unwrap_or_else(|_| usage()),
            "--player" => player = value(),
            "--judge" => by = value(),
            "--games" => games = value().parse().unwrap_or_else(|_| usage()),
            "--finisher" => finisher = value(),
            _ if a.starts_with("--") => usage(),
            _ => rest.push(a),
        }
    }
    if rest.is_empty() {
        usage()
    }
    let file = rest.remove(0);
    let mut questions = Vec::new();
    if let Ok(text) = fs::read_to_string(&file) {
        let mut lines = text.lines();
        by = lines.next().expect("a judge").to_string();
        questions = lines
            .map(|l| Question::from_line(l).expect("a question"))
            .collect();
    }
    let Strategy::Brain { net, search }: Strategy = strategy(&by) else {
        eprintln!("the judge must be a brain");
        std::process::exit(2)
    };
    let net: &Brain = &net;
    let save = |questions: &[Question]| {
        let lines: String = questions.iter().map(|q| q.to_line()).collect();
        let tmp = format!("{file}.tmp");
        fs::write(&tmp, format!("{by}\n{lines}")).expect("save");
        fs::rename(&tmp, &file).expect("save");
    };
    if make > 0 {
        let start = Instant::now();
        let player = strategy(&player);
        let had = questions.len();
        questions.extend(each(make, threads, |k| {
            let k = k + had;
            let mut rng = Rng::new(seed + k as u64);
            let tiles = num9_core::game::shuffled_tiles(&mut rng);
            let mut board = Board::new();
            let turn = 1 + k % TURNS;
            for &v in &tiles[..turn] {
                let m = player.choose(&board, v, &mut rng);
                board.place(v, m).expect("a legal move");
            }
            let value = tiles[turn];
            let mut thinker = Thinker::new(net);
            let left = left_after(&board, value);
            let mut likely = thinker.rate(&board, value, &left, search.keep);
            likely.truncate(search.top);
            Question {
                before: board.pieces().iter().map(|p| (p.value, p.mv)).collect(),
                value,
                judged: likely
                    .iter()
                    .map(|&(m, _)| (m, judge(&mut thinker, &mut board, value, m, search)))
                    .collect(),
            }
        }));
        save(&questions);
        let seconds = start.elapsed().as_secs_f64();
        println!("{make} positions judged in {seconds:.0}s");
    }

    // What each strategy picks, and how long it takes over it. They take
    // turns, so that a computer slowing down as it warms up is fair to all.
    let players: Vec<Strategy> = rest.iter().map(|spec| strategy(spec)).collect();
    let kept = format!("{file}.picks");
    let mut known: HashMap<(String, usize), (Move, f64)> = HashMap::new();
    for line in fs::read_to_string(&kept).unwrap_or_default().lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if let &[spec, k, m, seconds] = &f[..] {
            if let (Ok(k), Some(m), Ok(s)) = (k.parse(), to_move(m), seconds.parse()) {
                known.insert((spec.to_string(), k), (m, s));
            }
        }
    }
    let keep = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&kept)
        .expect("open FILE.picks");
    let keep = Mutex::new(keep);
    let answers = each(questions.len(), threads, |k| {
        let (board, value) = (questions[k].board(), questions[k].value);
        let answer = |(spec, player): (&String, &Strategy)| {
            if let Some(&a) = known.get(&(spec.clone(), k)) {
                return a;
            }
            let start = Instant::now();
            let m = player.choose(&board, value, &mut Rng::new(k as u64));
            let seconds = start.elapsed().as_secs_f64();
            let line = format!("{spec}\t{k}\t{}\t{seconds:.6}\n", from_move(&m));
            let mut keep = keep.lock().unwrap();
            keep.write_all(line.as_bytes()).expect("write FILE.picks");
            (m, seconds)
        };
        rest.iter().zip(&players).map(answer).collect::<Vec<_>>()
    });
    let picks: Vec<(String, Vec<(Move, f64)>)> = rest
        .iter()
        .enumerate()
        .map(|(n, spec)| (spec.clone(), answers.iter().map(|a| a[n]).collect()))
        .collect();
    // Have the judge look at moves it hadn't thought of.
    let mut new = Vec::new();
    for (k, q) in questions.iter().enumerate() {
        for (_, picks) in &picks {
            let m = picks[k].0;
            if q.worth(m).is_none() && !new.contains(&(k, m)) {
                new.push((k, m));
            }
        }
    }
    if !new.is_empty() {
        let worths = each(new.len(), threads, |n| {
            let (k, m) = new[n];
            let (q, mut thinker) = (&questions[k], Thinker::new(net));
            judge(&mut thinker, &mut q.board(), q.value, m, search)
        });
        for ((k, m), w) in new.into_iter().zip(worths) {
            questions[k].judged.push((m, w));
        }
        save(&questions);
    }
    println!(
        "{} positions, judged by `{by}`\n\n\
         | strategy | loses a game | vs the first | turns 2-7 | 8-13 | 14-19 | ms a move | slowest |\n\
         | --- | --- | --- | --- | --- | --- | --- | --- |",
        questions.len()
    );
    let lost = |picks: &[(Move, f64)]| -> Vec<f64> {
        let best = |q: &Question| q.judged.iter().map(|j| j.1).fold(f64::MIN, f64::max);
        let pairs = questions.iter().zip(picks);
        pairs
            .map(|(q, p)| best(q) - q.worth(p.0).unwrap())
            .collect()
    };
    let turns = TURNS as f64;
    for (spec, answers) in &picks {
        let l = lost(answers);
        let (m, e) = mean_se(&l);
        let versus = if spec == &picks[0].0 {
            String::new()
        } else {
            let d: Vec<f64> = lost(&picks[0].1)
                .iter()
                .zip(&l)
                .map(|(a, b)| a - b)
                .collect();
            let (m, e) = mean_se(&d);
            format!("{:+.2} ± {:.2}", m * turns, e * turns)
        };
        let phase = |from: usize, to: usize| {
            let some = l.iter().zip(&questions);
            let some = some.filter(|(_, q)| (from..=to).contains(&(q.before.len() + 1)));
            let some: Vec<f64> = some.map(|x| *x.0).collect();
            format!("{:.2}", some.iter().sum::<f64>() / some.len() as f64 * 6.0)
        };
        let times: Vec<f64> = answers.iter().map(|p| p.1 * 1000.0).collect();
        println!(
            "| `{spec}` | {:.2} ± {:.2} | {versus} | {} | {} | {} | {:.1} | {:.0} |",
            m * turns,
            e * turns,
            phase(2, 7),
            phase(8, 13),
            phase(14, 19),
            times.iter().sum::<f64>() / times.len() as f64,
            times.iter().cloned().fold(0.0, f64::max)
        );
    }

    if games == 0 || picks.len() < 2 {
        return;
    }
    let finisher = strategy(&finisher);
    if !matches!(finisher, Strategy::Brain { .. }) {
        eprintln!("the finisher must be a brain");
        std::process::exit(2)
    }
    println!(
        "\nWhere they differ from the first, by {games} games from both moves:\n\n\
         | strategy | other moves | better by, a game |\n| --- | --- | --- |"
    );
    for (spec, answers) in &picks[1..] {
        let differ: Vec<usize> = (0..questions.len())
            .filter(|&k| answers[k].0 != picks[0].1[k].0)
            .collect();
        let gains = each(differ.len() * games, threads, |n| {
            let k = differ[n / games];
            let (board, value) = (questions[k].board(), questions[k].value);
            let seed = (k as u64) << 32 | (n % games) as u64;
            let points = |m: Move| finish(&board, value, m, seed, &finisher);
            points(answers[k].0) - points(picks[0].1[k].0)
        });
        // The average of each position's games, and nothing where they agree.
        let mut by: Vec<f64> = gains
            .chunks(games)
            .map(|g| g.iter().sum::<f64>() / games as f64)
            .collect();
        by.resize(questions.len(), 0.0);
        let (m, e) = mean_se(&by);
        println!(
            "| `{spec}` | {:.1}% | {:+.2} ± {:.2} |",
            100.0 * differ.len() as f64 / questions.len() as f64,
            m * turns,
            e * turns
        );
    }
}
