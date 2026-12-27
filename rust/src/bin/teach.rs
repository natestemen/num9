//! Teach a [`num9_core::brain`] network by letting it play:
//!
//!     cargo run --release --bin teach -- --out DIR [--hours H]
//!         [--init FILE] [--width W --blocks B] [--warm N]
//!         [--games N] [--keep K] [--top T] [--samples S] [--explore P]
//!         [--blend L] [--passes P] [--buffer N] [--rate R] [--final-rate R]
//!         [--look P] [--look-top T] [--look-samples S]
//!
//! Repeats until the time is up: play --games deals with the average of the
//! weights so far, on every core; then learn from positions drawn from the
//! last --buffer games, --passes for each new one, every position turned a
//! random number of quarter turns. What a position is taught is in
//! `Record::targets` (--blend). The learning rate falls from --rate to
//! --final-rate over the hours given.
//!
//! With --look, that share of the turns is played by looking one tile ahead
//! (the --look-top best moves, --look-samples draws of the next tile, 0 for
//! every one), and the position after each move looked into is a lesson too:
//! what looking expects to score from there. `looks.csv` has, for each
//! round, how far the network was from the looks of that round before
//! learning from them: on average, and move against move.
//!
//! --init starts from saved weights; if their shape isn't the one asked for,
//! only the quick network is taken. --warm first plays that many games with
//! the quick network alone, for a new full network to start from.
//!
//! In DIR: `latest.txt`, the average weights, for playing (`arena
//! brain:file=DIR/latest.txt`); `log.csv`, with the score on a thousand fixed
//! deals after each round; `games/`, the games in the buffer; `state.txt`,
//! to go on from: the same command continues a run that was stopped.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use num9_core::brain::{Brain, Buffers, Search, Thinker};
use num9_core::sight::Scene;
use num9_core::teach::{Lesson, Look, Pupil, Record};
use num9_core::Rng;

/// The deals it is measured on, and the first it learns from.
const MEASURED: u64 = 900_000;
const MEASURE: usize = 1000;
const LEARNED: u64 = 1 << 40;
/// Positions in a step.
const BATCH: usize = 512;
/// Turns whose positions are learned from: after the nineteenth tile the
/// last one's score is worked out, not predicted.
const TURNS: usize = 18;

fn usage() -> ! {
    eprintln!("usage: teach --out DIR [--hours H] [--init FILE] [--width W] [--blocks B] [--warm N] [--games N] [--keep K] [--top T] [--samples S] [--explore P] [--blend L] [--passes P] [--buffer N] [--rate R] [--final-rate R] [--look P] [--look-top T] [--look-samples S]");
    std::process::exit(2)
}

/// How games are played.
#[derive(Clone, Copy)]
struct Style {
    search: Search,
    explore: f64,
    look: f64,
    deep: Search,
}

fn play(brain: &Brain, first: u64, games: usize, how: Style) -> (Vec<Record>, Vec<Look>) {
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Record, Vec<Look>)>> = Mutex::new(Vec::with_capacity(games));
    thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| {
                let mut thinker = Thinker::new(brain);
                loop {
                    let k = next.fetch_add(1, Relaxed);
                    if k >= games {
                        break;
                    }
                    let (r, looks) = Record::play_looking(
                        &mut thinker,
                        first + k as u64,
                        how.search,
                        how.explore,
                        how.look,
                        how.deep,
                    );
                    done.lock().unwrap().push((k, r, looks));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|d| d.0);
    let (mut records, mut looks) = (Vec::with_capacity(games), Vec::new());
    for (_, r, l) in done {
        records.push(r);
        looks.extend(l);
    }
    (records, looks)
}

fn threads() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get())
}

/// Average and its standard error.
fn mean(xs: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = xs.clone().count() as f64;
    let m = xs.clone().sum::<f64>() / n;
    let var = xs.map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (m, (var / n).sqrt())
}

/// How far `brain` is from (some of) these looks: the average of its errors,
/// and the typical error around a turn's average.
fn errors(brain: &Brain, looks: &[Look]) -> (f64, f64) {
    let mut buf = Buffers::default();
    let every = looks.len().div_ceil(1000);
    let (mut mean, mut var, mut n) = (0.0, 0.0, 0.0);
    for l in looks.iter().step_by(every) {
        let (m, v) = l.error(brain, &mut buf);
        mean += m;
        var += v;
        n += 1.0;
    }
    (mean / n, (var / n).sqrt())
}

/// Write through a second file, so that stopping halfway loses nothing.
fn save(path: &Path, bytes: &[u8]) {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes).expect("save");
    fs::rename(&tmp, path).expect("save");
}

/// The saved games, oldest first, with their round.
fn saved_games(dir: &Path) -> Vec<(usize, PathBuf)> {
    let mut out: Vec<(usize, PathBuf)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some((e.path().file_stem()?.to_str()?.parse().ok()?, e.path())))
        .filter(|(_, p)| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    out.sort();
    out
}

fn main() {
    let mut out = None;
    let mut init = None;
    let (mut hours, mut explore, mut passes) = (1.0f64, 0.1f64, 4.0f64);
    let (mut width, mut blocks, mut warm) = (48usize, 3usize, 0usize);
    let (mut games, mut buffer) = (20_000usize, 400_000usize);
    let (mut blend, mut rate, mut final_rate) = (0.7f32, 1e-3f32, 1e-4f32);
    let mut search = Search::default();
    let mut look = 0.0f64;
    let mut deep = Search {
        top: 5,
        ..Search::default()
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let value = args.next().unwrap_or_else(|| usage());
        let int = || value.parse::<usize>().unwrap_or_else(|_| usage());
        let real = || value.parse::<f64>().unwrap_or_else(|_| usage());
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(&value)),
            "--init" => init = Some(value),
            "--hours" => hours = real(),
            "--width" => width = int(),
            "--blocks" => blocks = int(),
            "--warm" => warm = int(),
            "--games" => games = int(),
            "--keep" => search.keep = int(),
            "--top" => search.top = int(),
            "--samples" => search.samples = int(),
            "--explore" => explore = real(),
            "--blend" => blend = real() as f32,
            "--passes" => passes = real(),
            "--buffer" => buffer = int(),
            "--rate" => rate = real() as f32,
            "--final-rate" => final_rate = real() as f32,
            "--look" => look = real(),
            "--look-top" => deep.top = int(),
            "--look-samples" => deep.samples = int(),
            _ => usage(),
        }
    }
    let dir = out.unwrap_or_else(|| usage());
    let games_dir = dir.join("games");
    fs::create_dir_all(&games_dir).expect("make --out");
    let (state, log) = (dir.join("state.txt"), dir.join("log.csv"));
    let resumed = fs::read_to_string(&state).ok();
    let (mut pupil, mut round, mut played, before) = match &resumed {
        Some(text) => {
            let (first, rest) = text.split_once('\n').expect("state.txt");
            let n: Vec<f64> = first
                .split(' ')
                .map(|x| x.parse().expect("state.txt"))
                .collect();
            let pupil = Pupil::from_text(rest).expect("state.txt");
            (pupil, n[0] as usize, n[1] as u64, n[2])
        }
        None => {
            let mut brain = Brain::random(width, blocks, [128, 32, 64, 32], &mut Rng::new(1));
            if let Some(path) = init {
                let text = fs::read_to_string(path).expect("read --init");
                let from = Brain::from_text(&text).expect("--init holds a brain");
                if !brain.take(from) {
                    println!("took the quick network only: the shapes differ");
                }
            }
            fs::write(
                &log,
                "round,games,hours,full_loss,quick_loss,rate,score,se\n",
            )
            .expect("log");
            (Pupil::new(brain), 0, 0, 0.0)
        }
    };
    deep.keep = search.keep;
    let mut kept: Vec<Record> = Vec::new();
    let mut looks: Vec<Look> = Vec::new();
    for (_, path) in saved_games(&games_dir) {
        let bytes = fs::read(&path).expect("read games");
        kept.extend(bytes.chunks_exact(Record::BYTES).map(Record::from_bytes));
        // A round played without looking has none.
        let bytes = fs::read(path.with_extension("looks")).unwrap_or_default();
        looks.extend(bytes.chunks_exact(Look::BYTES).map(Look::from_bytes));
    }
    let start = Instant::now();
    let mut rng = Rng::new(0x7465_6163_6800_0000 ^ round as u64);
    loop {
        let elapsed = before + start.elapsed().as_secs_f64() / 3600.0;
        if elapsed >= hours {
            break;
        }
        round += 1;
        let warming = round == 1 && warm > 0;
        let how = Style {
            search,
            explore,
            look,
            deep,
        };
        let (n, how) = if warming {
            let search = Search { keep: 0, ..search };
            let look = 0.0;
            (
                warm,
                Style {
                    search,
                    look,
                    ..how
                },
            )
        } else {
            (games, how)
        };
        let (fresh, seen) = play(&pupil.average, LEARNED + played, n, how);
        played += n as u64;
        if !seen.is_empty() {
            let (mean, apart) = errors(&pupil.average, &seen);
            let line = format!("{round},{},{mean:.3},{apart:.3}\n", seen.len());
            let path = dir.join("looks.csv");
            if !path.exists() {
                fs::write(&path, "round,looks,mean_error,move_error\n").expect("looks");
            }
            let mut f = fs::OpenOptions::new().append(true).open(&path);
            let f = f.as_mut().expect("looks");
            f.write_all(line.as_bytes()).expect("looks");
        }
        // The looks first: a round counts once its games are there.
        let judged: usize = seen.iter().map(|l| l.judged.len()).sum();
        let bytes: Vec<u8> = seen.iter().flat_map(|l| l.to_bytes()).collect();
        save(&games_dir.join(format!("{round:05}.looks")), &bytes);
        looks.extend(seen);
        let bytes: Vec<u8> = fresh.iter().flat_map(|r| r.to_bytes()).collect();
        save(&games_dir.join(format!("{round:05}.bin")), &bytes);
        kept.extend(fresh);
        // Forget the oldest rounds, on disk too.
        let files = saved_games(&games_dir);
        let mut spare = kept.len();
        for (_, path) in &files {
            let size = fs::metadata(path).expect("games").len() as usize / Record::BYTES;
            if spare - size < buffer {
                break;
            }
            spare -= size;
            fs::remove_file(path).expect("forget games");
            let path = path.with_extension("looks");
            if let Ok(file) = fs::metadata(&path) {
                looks.drain(..file.len() as usize / Look::BYTES);
                fs::remove_file(path).expect("forget looks");
            }
        }
        kept.drain(..kept.len() - spare);

        // Half the threads learn: two on a core only make it hotter.
        let lessons = n * TURNS + judged;
        let steps = (lessons as f64 * passes / BATCH as f64).ceil() as usize;
        let at = (elapsed / hours).min(1.0) as f32;
        let now =
            final_rate + (rate - final_rate) * 0.5 * (1.0 + (std::f32::consts::PI * at).cos());
        let (mut full, mut quick) = (0.0, 0.0);
        for _ in 0..steps {
            // From a look: which, and which of its moves. From a game: which,
            // and after how many tiles.
            let picks: Vec<(bool, usize, usize, usize)> = (0..BATCH)
                .map(|_| {
                    let looked = judged > 0 && rng.below(lessons) < judged;
                    let (a, b) = if looked {
                        let l = rng.below(looks.len());
                        (l, rng.below(looks[l].judged.len()))
                    } else {
                        (rng.below(kept.len()), 1 + rng.below(TURNS))
                    };
                    (looked, a, b, rng.below(4))
                })
                .collect();
            let (kept, looks) = (&kept, &looks);
            let (a, b) = pupil.step(BATCH, threads().div_ceil(2), now, &|k| {
                let (looked, a, b, quarters) = picks[k];
                let ((board, left), target) = if looked {
                    (looks[a].position(b, quarters), looks[a].judged[b].1)
                } else {
                    let target = kept[a].targets(blend)[b - 1];
                    (kept[a].position(b, quarters), target)
                };
                Lesson {
                    scene: Scene::new(&board, &left),
                    target,
                }
            });
            full += a / steps as f64;
            quick += b / steps as f64;
        }

        let plain = Style {
            search: Search::default(),
            explore: 0.0,
            look: 0.0,
            deep,
        };
        let (measured, _) = play(&pupil.average, MEASURED, MEASURE, plain);
        let (score, se) = mean(measured.iter().map(|r| r.score() as f64));
        let elapsed = before + start.elapsed().as_secs_f64() / 3600.0;
        let line = format!(
            "{round},{played},{elapsed:.3},{full:.2},{quick:.2},{now:.2e},{score:.2},{se:.2}\n"
        );
        let mut f = fs::OpenOptions::new().append(true).open(&log).expect("log");
        f.write_all(line.as_bytes()).expect("log");
        print!("{line}");
        save(&dir.join("latest.txt"), pupil.average.to_text().as_bytes());
        let text = format!("{round} {played} {elapsed}\n{}", pupil.to_text());
        save(&state, text.as_bytes());
    }
}
