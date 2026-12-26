//! How long the brain takes: `cargo run --release --example brain_speed`.
use num9_core::brain::{Brain, Buffers, Search, Thinker};
use num9_core::game::shuffled_tiles;
use num9_core::learn::left_after;
use num9_core::sight::Scene;
use num9_core::teach::{Lesson, Pupil};
use num9_core::{Board, Rng, Strategy};
use std::time::Instant;

fn main() {
    let low = Strategy::from_name("low_to_base").unwrap();
    let mut rng = Rng::new(9);
    let mut at = Vec::new();
    for _ in 0..10 {
        let mut b = Board::new();
        for v in shuffled_tiles(&mut rng) {
            at.push((b.clone(), v));
            let m = low.choose(&b, v, &mut rng);
            b.place(v, m).unwrap();
        }
    }
    let us = |t: Instant, n: usize| t.elapsed().as_secs_f64() * 1e6 / n as f64;
    let (mut after, mut summary, mut n) = (0.0, 0.0, 0);
    for (b, v) in &at {
        let before = Scene::new(b, &left_after(b, *v));
        let mut s = before.clone();
        let mut last = None;
        let moves = b.find_valid_moves(*v);
        let t = Instant::now();
        for &m in &moves {
            s.after(&before, last, *v, m);
            last = Some(m.layer);
        }
        after += t.elapsed().as_secs_f64() * 1e6;
        let t = Instant::now();
        for _ in &moves {
            std::hint::black_box(s.summary());
        }
        summary += t.elapsed().as_secs_f64() * 1e6;
        n += moves.len();
    }
    println!(
        "scene after a move {:.2} us, summary {:.2} us",
        after / n as f64,
        summary / n as f64
    );
    for (width, blocks) in [(32, 3), (48, 3), (64, 3), (64, 4)] {
        let net = Brain::random(width, blocks, [128, 32, 64, 32], &mut rng);
        let mut buf = Buffers::default();
        let scenes: Vec<Scene> = at.iter().map(|(b, _)| Scene::new(b, &[1; 10])).collect();
        let t = Instant::now();
        for _ in 0..20 {
            for s in &scenes {
                std::hint::black_box(net.value(s, &s.summary(), &mut buf));
            }
        }
        let value = us(t, 20 * scenes.len());
        let sums: Vec<_> = scenes.iter().map(|s| s.summary()).collect();
        let t = Instant::now();
        for _ in 0..50 {
            for s in &sums {
                std::hint::black_box(net.quick(s, &mut buf));
            }
        }
        let quick = us(t, 50 * sums.len());
        let mut th = Thinker::new(&net);
        let t = Instant::now();
        for (b, v) in &mut at {
            std::hint::black_box(th.consider(b, *v, Search::default(), &mut rng));
        }
        let moving = us(t, at.len());
        // Learning, on one thread.
        let mut pupil = Pupil::new(net.clone());
        let lesson = |k: usize| Lesson {
            scene: scenes[k % scenes.len()].clone(),
            target: 40.0,
        };
        let t = Instant::now();
        for _ in 0..4 {
            pupil.step(512, 1, 1e-4, &lesson);
        }
        let learning = us(t, 4 * 512);
        println!("width {width}, {blocks} blocks: value {value:.1} us, quick {quick:.2} us, a move {moving:.0} us, learning {learning:.0} us a position");
    }
}
