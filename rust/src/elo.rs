//! Elo ratings from strategies' scores on the same deals.
//!
//! What one player does changes nothing for another, so when all have played
//! the same deals every pair has met on each of them. The ratings are the
//! ones that make the wins of each strategy over all the others most likely
//! (Bradley and Terry's model), a tie being half a win: 100 points more
//! means winning about 64% of the time, 400 more about 91%.

use crate::rng::Rng;

/// Ratings of the players whose `scores` on the deals `on` are given, the
/// first of them rated 0. Every pair starts with one tie, so that one who
/// never wins isn't rated infinitely low.
fn fit(scores: &[&[i64]], on: &[usize]) -> Vec<f64> {
    let n = scores.len();
    let mut won = vec![0.0; n];
    let met = on.len() as f64 + 1.0;
    for a in 0..n {
        for b in 0..a {
            let mut w = 0.5;
            for &k in on {
                w += match scores[a][k].cmp(&scores[b][k]) {
                    std::cmp::Ordering::Greater => 1.0,
                    std::cmp::Ordering::Equal => 0.5,
                    std::cmp::Ordering::Less => 0.0,
                };
            }
            won[a] += w;
            won[b] += met - w;
        }
    }
    // Move each to where it would win as often as it did, until none moves.
    let mut r = vec![0.0f64; n];
    for _ in 0..10_000 {
        let mut most = 0.0f64;
        for a in 0..n {
            let (mut expected, mut slope) = (0.0, 0.0);
            for b in (0..n).filter(|&b| b != a) {
                let p = 1.0 / (1.0 + (r[b] - r[a]).exp());
                expected += met * p;
                slope += met * p * (1.0 - p);
            }
            let step = ((won[a] - expected) / f64::max(slope, 1e-9)).clamp(-1.0, 1.0);
            r[a] += step;
            most = most.max(step.abs());
        }
        if most < 1e-6 {
            break;
        }
    }
    let first = r.first().copied().unwrap_or(0.0);
    let scale = 400.0 / std::f64::consts::LN_10;
    r.iter().map(|x| (x - first) * scale).collect()
}

/// Each player's rating above the first one's, and its standard error, by
/// drawing the deals again with repeats. `scores` are by player, then deal.
pub fn ratings(scores: &[&[i64]]) -> Vec<(f64, f64)> {
    const DRAWS: usize = 100;
    let deals = scores.first().map_or(0, |s| s.len());
    let all: Vec<usize> = (0..deals).collect();
    let r = fit(scores, &all);
    let mut rng = Rng::new(1);
    let mut squares = vec![0.0; r.len()];
    for _ in 0..DRAWS {
        let some: Vec<usize> = (0..deals).map(|_| rng.below(deals)).collect();
        for (s, (x, y)) in squares.iter_mut().zip(fit(scores, &some).iter().zip(&r)) {
            *s += (x - y).powi(2);
        }
    }
    let errors = squares.iter().map(|s| (s / DRAWS as f64).sqrt());
    r.iter().copied().zip(errors).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratings_say_how_often_each_wins() {
        // Of 1000 deals the second beats the first 640 times: 100 points.
        let a = vec![1i64; 1000];
        let b: Vec<i64> = (0..1000).map(|k| if k < 640 { 2 } else { 0 }).collect();
        let r = ratings(&[&a, &b]);
        assert_eq!(r[0], (0.0, 0.0));
        assert!((r[1].0 - 100.0).abs() < 1.0, "{r:?}");
        // One standard error of the share won, 1.5%, is about 11 points.
        assert!((r[1].1 - 11.0).abs() < 3.0, "{r:?}");
    }

    #[test]
    fn equals_are_level_and_a_loser_is_far_below_but_not_lost() {
        let a: Vec<i64> = (0..200).map(|k| 50 + k % 7).collect();
        let b: Vec<i64> = (0..200).map(|k| 50 + (k + 1) % 7).collect();
        let c = vec![0i64; 200];
        let r = ratings(&[&a, &a, &b, &c]);
        assert!(r[1].0.abs() < 1e-3);
        assert!(r[3].0 < r[2].0 - 500.0 && r[3].0 > -5000.0, "{r:?}");
    }
}
