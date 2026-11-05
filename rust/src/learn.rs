//! A position evaluator that learns from its own games (see `bin/selfplay`).
//!
//! What it is shown about a position is deliberately raw: the tiles still to
//! come; how many tiles and cells each level holds; for each level and value
//! still to come, how many spots that tile could rest on there; and how much
//! room each level offers. No strategy is built in (no edges touching, no
//! stranded support, no "low tiles on the ground"): a small neural network
//! learns from the games it plays how many points the tiles still to come
//! will earn, and play is choosing the move worth most now plus that.

use crate::board::{Board, Move, DEPTH, HEIGHT};
use crate::piece::shape;
use crate::rng::Rng;

/// Levels described (the ground and five above it; higher levels are rare
/// and folded into the top one).
const LEVELS: usize = 6;
/// Inputs: tiles to come (10), per level tiles and cells (2 × LEVELS), per
/// level above the ground spots for each value (10 × (LEVELS - 1)) and room
/// (LEVELS - 1), tiles placed (1).
pub const FEATURES: usize = 10 + 2 * LEVELS + 11 * (LEVELS - 1) + 1;
/// Points are learned divided by this, to keep the numbers near 1.
pub const SCALE: f32 = 50.0;

/// What the network sees of `board` with the tiles `left` still to come.
pub fn features(board: &Board, left: &[u8; 10]) -> [f32; FEATURES] {
    let mut x = [0.0f32; FEATURES];
    for v in 0..10 {
        x[v] = left[v] as f32 / 2.0;
    }
    let lvl = |l: usize| l.min(LEVELS - 1);
    let mut tiles = [0u32; LEVELS];
    let mut cells = [0u32; LEVELS];
    for p in board.pieces() {
        tiles[lvl(p.mv.layer)] += 1;
        cells[lvl(p.mv.layer)] += shape(p.value, 0).tiles;
    }
    for l in 0..LEVELS {
        x[10 + 2 * l] = tiles[l] as f32 / 5.0;
        x[11 + 2 * l] = cells[l] as f32 / 40.0;
    }
    let mut spots = [[0u32; 10]; LEVELS];
    let mut room = [[0u128; HEIGHT]; DEPTH];
    for v in (0..10u8).filter(|&v| left[v as usize] > 0) {
        board.for_each_spot_above_ground(v, |m| {
            spots[lvl(m.layer)][v as usize] += 1;
            for (r, row) in shape(v, m.rot).rows.iter().enumerate() {
                room[m.layer][m.i + r] |= (*row as u128) << m.j;
            }
        });
    }
    let base = 10 + 2 * LEVELS;
    for l in 1..LEVELS {
        for v in 0..10 {
            x[base + 11 * (l - 1) + v] = (spots[l][v] as f32).ln_1p() / 4.0;
        }
        let cells: u32 = (l..if l + 1 == LEVELS { DEPTH } else { l + 1 })
            .map(|d| room[d].iter().map(|r| r.count_ones()).sum::<u32>())
            .sum();
        x[base + 11 * (l - 1) + 10] = cells as f32 / 40.0;
    }
    x[FEATURES - 1] = board.pieces().len() as f32 / 20.0;
    x
}

/// One fully connected layer: `out` = W `input` + b.
#[derive(Clone, Debug, PartialEq)]
struct Layer {
    inputs: usize,
    outputs: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

/// A small multilayer perceptron with ReLU hidden layers and one output,
/// trained with Adam on squared error.
#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    layers: Vec<Layer>,
    /// Adam's moment estimates, one per parameter, and its step count.
    m: Vec<f32>,
    v: Vec<f32>,
    steps: u32,
}

impl Net {
    /// Random weights (He initialisation) for layer sizes `sizes`, the last 1.
    pub fn new(sizes: &[usize], rng: &mut Rng) -> Net {
        let mut layers = Vec::new();
        for pair in sizes.windows(2) {
            let (inputs, outputs) = (pair[0], pair[1]);
            let scale = (2.0 / inputs as f32).sqrt();
            let w = (0..inputs * outputs).map(|_| scale * normal(rng)).collect();
            layers.push(Layer {
                inputs,
                outputs,
                w,
                b: vec![0.0; outputs],
            });
        }
        let n = layers.iter().map(|l| l.w.len() + l.b.len()).sum();
        Net {
            layers,
            m: vec![0.0; n],
            v: vec![0.0; n],
            steps: 0,
        }
    }

    /// Each layer's outputs (after ReLU, except the last), input first.
    fn activations(&self, x: &[f32]) -> Vec<Vec<f32>> {
        let mut acts = vec![x.to_vec()];
        for (k, l) in self.layers.iter().enumerate() {
            let input = acts.last().unwrap();
            let last = k + 1 == self.layers.len();
            let out = (0..l.outputs)
                .map(|o| {
                    let row = &l.w[o * l.inputs..(o + 1) * l.inputs];
                    let z = l.b[o] + row.iter().zip(input).map(|(w, x)| w * x).sum::<f32>();
                    if last {
                        z
                    } else {
                        z.max(0.0)
                    }
                })
                .collect();
            acts.push(out);
        }
        acts
    }

    /// The prediction for input `x`.
    pub fn predict(&self, x: &[f32]) -> f32 {
        self.activations(x).last().unwrap()[0]
    }

    /// One Adam step on the mean squared error over a batch; returns it.
    pub fn train(&mut self, xs: &[&[f32]], ys: &[f32], rate: f32) -> f32 {
        let n = self.m.len();
        let mut grad = vec![0.0f32; n];
        let mut loss = 0.0;
        for (x, &y) in xs.iter().zip(ys) {
            let acts = self.activations(x);
            let err = acts.last().unwrap()[0] - y;
            loss += err * err;
            // Back-propagate: delta is d(loss)/d(layer output before ReLU).
            let mut delta = vec![2.0 * err];
            let mut offset = n;
            for k in (0..self.layers.len()).rev() {
                let l = &self.layers[k];
                offset -= l.w.len() + l.b.len();
                let input = &acts[k];
                let mut back = vec![0.0f32; l.inputs];
                for o in 0..l.outputs {
                    let d = delta[o];
                    if d == 0.0 {
                        continue;
                    }
                    let row = o * l.inputs;
                    for i in 0..l.inputs {
                        grad[offset + row + i] += d * input[i];
                        back[i] += d * l.w[row + i];
                    }
                    grad[offset + l.w.len() + o] += d;
                }
                if k > 0 {
                    for (b, a) in back.iter_mut().zip(input) {
                        if *a <= 0.0 {
                            *b = 0.0;
                        }
                    }
                }
                delta = back;
            }
        }
        let batch = xs.len() as f32;
        self.steps += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let (c1, c2) = (
            1.0 - b1.powi(self.steps as i32),
            1.0 - b2.powi(self.steps as i32),
        );
        let mut k = 0;
        for l in self.layers.iter_mut() {
            for p in l.w.iter_mut().chain(l.b.iter_mut()) {
                let g = grad[k] / batch;
                self.m[k] = b1 * self.m[k] + (1.0 - b1) * g;
                self.v[k] = b2 * self.v[k] + (1.0 - b2) * g * g;
                *p -= rate * (self.m[k] / c1) / ((self.v[k] / c2).sqrt() + eps);
                k += 1;
            }
        }
        loss / batch
    }

    /// The weights as text: layer sizes on the first line, then every
    /// parameter (Adam's state isn't kept).
    pub fn to_text(&self) -> String {
        let mut sizes = vec![self.layers[0].inputs];
        sizes.extend(self.layers.iter().map(|l| l.outputs));
        let mut out = sizes
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        out.push('\n');
        for l in &self.layers {
            for p in l.w.iter().chain(&l.b) {
                out += &format!("{p} ");
            }
            out.push('\n');
        }
        out
    }

    /// Weights saved by [`Net::to_text`].
    pub fn from_text(text: &str) -> Option<Net> {
        let mut lines = text.lines();
        let sizes: Vec<usize> = lines
            .next()?
            .split_whitespace()
            .map(|s| s.parse().ok())
            .collect::<Option<_>>()?;
        let mut net = Net::new(&sizes, &mut Rng::new(0));
        for l in net.layers.iter_mut() {
            let ps: Vec<f32> = lines
                .next()?
                .split_whitespace()
                .map(|s| s.parse().ok())
                .collect::<Option<_>>()?;
            if ps.len() != l.w.len() + l.b.len() {
                return None;
            }
            let (w, b) = ps.split_at(l.w.len());
            l.w.copy_from_slice(w);
            l.b.copy_from_slice(b);
        }
        Some(net)
    }
}

/// A standard normal sample (Box–Muller).
fn normal(rng: &mut Rng) -> f32 {
    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let v = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    ((-2.0 * (u.max(1e-12)).ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
}

/// Tiles still to come after `value` is placed on `board`.
fn left_after(board: &Board, value: u8) -> [u8; 10] {
    let mut left = [2u8; 10];
    for p in board.pieces() {
        left[p.value as usize] -= 1;
    }
    left[value as usize] -= 1;
    left
}

/// Every placement of `value` on `board` (each once, though half-turn
/// symmetric pieces list it twice), with what the network sees after it and
/// its worth: points now plus the predicted points still to come (none
/// after the last tile).
fn rated(
    net: &Net,
    board: &Board,
    value: u8,
    left: &[u8; 10],
) -> Vec<(Move, [f32; FEATURES], f32)> {
    let mut moves = board.find_valid_moves(value);
    if shape(value, 0).rows == shape(value, 2).rows {
        moves.retain(|m| m.rot < 2);
    }
    let last = left.iter().all(|&c| c == 0);
    let mut b = board.clone();
    moves
        .into_iter()
        .map(|mv| {
            b.place(value, mv).expect("a legal move");
            let x = features(&b, left);
            b.undo();
            let later = if last { 0.0 } else { SCALE * net.predict(&x) };
            (mv, x, (value as usize * mv.layer) as f32 + later)
        })
        .collect()
}

/// How far to look before choosing a move: none (`top` 0), or one tile
/// ahead for the `top` moves the network rates best, averaging over
/// `samples` draws of the next tile (every value still to come, weighted by
/// how many are left, when `samples` is 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lookahead {
    pub top: usize,
    pub samples: usize,
}

/// The move worth most by `net` (see [`rated`]), looking one tile ahead as
/// `look` says. With probability `explore`, a random legal move instead.
/// Returns the move and what the network saw after it.
pub fn choose(
    net: &Net,
    board: &Board,
    value: u8,
    look: Lookahead,
    explore: f64,
    rng: &mut Rng,
) -> (Move, [f32; FEATURES]) {
    let left = left_after(board, value);
    let mut options = rated(net, board, value, &left);
    if explore > 0.0 && (rng.next_u64() as f64 / u64::MAX as f64) < explore {
        let k = rng.below(options.len());
        let (mv, x, _) = options.swap_remove(k);
        return (mv, x);
    }
    options.sort_by(|a, b| b.2.total_cmp(&a.2));
    let to_come: Vec<u8> = (0..10u8)
        .flat_map(|v| std::iter::repeat_n(v, left[v as usize] as usize))
        .collect();
    if look.top == 0 || options.len() == 1 || to_come.is_empty() {
        let (mv, x, _) = options.swap_remove(0);
        return (mv, x);
    }
    // The next tiles to average over (the same for every candidate, so they
    // are compared on the same draws), with their weights.
    let next: Vec<(u8, f32)> = if look.samples == 0 {
        let n = to_come.len() as f32;
        (0..10u8)
            .filter(|&v| left[v as usize] > 0)
            .map(|v| (v, left[v as usize] as f32 / n))
            .collect()
    } else {
        (0..look.samples)
            .map(|_| (*rng.choose(&to_come), 1.0 / look.samples as f32))
            .collect()
    };
    options.truncate(look.top);
    let mut b = board.clone();
    let mut best: Option<(f32, usize)> = None;
    for (k, &(mv, _, _)) in options.iter().enumerate() {
        b.place(value, mv).expect("a legal move");
        let later: f32 = next
            .iter()
            .map(|&(u, weight)| {
                let mut after = left;
                after[u as usize] -= 1;
                let replies = rated(net, &b, u, &after);
                weight * replies.iter().map(|r| r.2).fold(f32::MIN, f32::max)
            })
            .sum();
        b.undo();
        let worth = (value as usize * mv.layer) as f32 + later;
        if best.is_none_or(|(w, _)| worth > w) {
            best = Some((worth, k));
        }
    }
    let (_, k) = best.expect("a candidate");
    let (mv, x, _) = options.swap_remove(k);
    (mv, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_a_simple_function() {
        let mut rng = Rng::new(1);
        let mut net = Net::new(&[3, 16, 1], &mut rng);
        let data: Vec<([f32; 3], f32)> = (0..256)
            .map(|k| {
                let x = [
                    (k % 7) as f32 / 7.0,
                    (k % 5) as f32 / 5.0,
                    (k % 3) as f32 / 3.0,
                ];
                (x, x[0] + 2.0 * x[1] - x[2])
            })
            .collect();
        let mut loss = f32::MAX;
        for _ in 0..2000 {
            let xs: Vec<&[f32]> = data.iter().map(|(x, _)| &x[..]).collect();
            let ys: Vec<f32> = data.iter().map(|(_, y)| *y).collect();
            loss = net.train(&xs, &ys, 0.01);
        }
        assert!(loss < 0.01, "{loss}");
        // Saving and loading keeps the predictions.
        let back = Net::from_text(&net.to_text()).unwrap();
        assert_eq!(back.predict(&data[5].0), net.predict(&data[5].0));
    }

    #[test]
    fn plays_legal_moves() {
        let mut rng = Rng::new(2);
        let net = Net::new(&[FEATURES, 8, 1], &mut rng);
        let mut board = Board::new();
        for &v in &crate::game::shuffled_tiles(&mut rng) {
            let look = Lookahead { top: 3, samples: 2 };
            let (mv, x) = choose(&net, &board, v, look, 0.1, &mut rng);
            assert!(board.is_valid_move(v, mv));
            assert!(x.iter().all(|f| f.is_finite()));
            board.place(v, mv).unwrap();
        }
        assert_eq!(board.pieces().len(), 20);
    }
}
