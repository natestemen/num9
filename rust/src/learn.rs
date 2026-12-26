//! A position evaluator that learns from its own games (see `bin/selfplay`).
//!
//! What it is shown about a position is deliberately raw: the tiles still to
//! come; how many tiles and cells each level holds; for each level and value
//! still to come, how many spots that tile could rest on there; and how much
//! room each level offers. Networks with more inputs also see a picture of
//! the stack: for each of the lowest levels, which cells are filled and
//! which some tile still to come could rest on, in a window around the
//! ground. No strategy is built in (no edges touching, no stranded support,
//! no "low tiles on the ground"): a small neural network learns from the
//! games it plays how many points the tiles still to come will earn, and
//! play is choosing the move worth most now plus that.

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
/// Side of the picture's window, in cells, centred on the ground.
pub(crate) const WINDOW: usize = 20;
/// Levels pictured: filled cells on levels 0 to 4, room on levels 1 to 5.
pub(crate) const PICTURED: usize = 5;
/// Picture inputs: a filled and a room channel per pictured level.
pub const PICTURE: usize = 2 * PICTURED * WINDOW * WINDOW;
/// The value of a set picture cell. A few hundred are set at once, and Adam
/// moves every weight by about the same step, so at 1 the picture would
/// swamp what the summary has taught a widened network within a few steps.
const PIXEL: f32 = 1.0 / 16.0;

/// What the network sees of a position: the summary numbers, and which
/// cells of the picture are set (indices into the picture's channels).
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    pub summary: [f32; FEATURES],
    pub picture: Vec<u16>,
}

impl Seen {
    /// The same position with the board turned `quarters` quarter turns
    /// (which changes nothing about it: only the picture turns).
    pub fn turned(&self, quarters: usize) -> Seen {
        let picture = self
            .picture
            .iter()
            .map(|&k| {
                let k = k as usize;
                let (ch, mut r, mut c) = (k / (WINDOW * WINDOW), k / WINDOW % WINDOW, k % WINDOW);
                for _ in 0..quarters % 4 {
                    (r, c) = (c, WINDOW - 1 - r);
                }
                ((ch * WINDOW + r) * WINDOW + c) as u16
            })
            .collect();
        Seen {
            summary: self.summary,
            picture,
        }
    }
}

/// What the network sees of `board` with the tiles `left` still to come.
pub fn features(board: &Board, left: &[u8; 10]) -> Seen {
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

    // The picture: a window centred on the ground's bounding box.
    let mut picture = Vec::new();
    if let Some((a, b, c, d)) = board.layer_bbox(0) {
        let top = ((a + b) / 2) as isize - (WINDOW / 2) as isize;
        let left_col = ((c + d) / 2) as isize - (WINDOW / 2) as isize;
        let mut set = |ch: usize, i: usize, j: usize| {
            let (r, c) = (i as isize - top, j as isize - left_col);
            if (0..WINDOW as isize).contains(&r) && (0..WINDOW as isize).contains(&c) {
                picture.push(((ch * WINDOW + r as usize) * WINDOW + c as usize) as u16);
            }
        };
        for p in board.pieces().iter().filter(|p| p.mv.layer < PICTURED) {
            for (r, c) in shape(p.value, p.mv.rot).cells() {
                set(p.mv.layer, p.mv.i + r, p.mv.j + c);
            }
        }
        let rows = top.max(0) as usize..((top + WINDOW as isize).max(0) as usize).min(HEIGHT);
        for l in 1..=PICTURED.min(DEPTH - 1) {
            for i in rows.clone() {
                let mut bits = room[l][i];
                while bits != 0 {
                    let j = bits.trailing_zeros() as usize;
                    set(PICTURED + l - 1, i, j);
                    bits &= bits - 1;
                }
            }
        }
    }
    Seen {
        summary: x,
        picture,
    }
}

/// One fully connected layer: `out` = W `input` + b.
#[derive(Clone, Debug, PartialEq)]
struct Layer {
    inputs: usize,
    outputs: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

/// Adam's state for `n` parameters: moment estimates and the step count.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    steps: u32,
}

impl Adam {
    pub(crate) fn new(n: usize) -> Adam {
        Adam {
            m: vec![0.0; n],
            v: vec![0.0; n],
            steps: 0,
        }
    }

    /// One step on `params` (in the order `grad` lists them), the gradient
    /// summed over a batch of `batch`.
    pub(crate) fn step<'a>(
        &mut self,
        params: impl Iterator<Item = &'a mut f32>,
        grad: &[f32],
        batch: f32,
        rate: f32,
    ) {
        self.steps += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let (c1, c2) = (
            1.0 - b1.powi(self.steps as i32),
            1.0 - b2.powi(self.steps as i32),
        );
        for (k, p) in params.enumerate() {
            let g = grad[k] / batch;
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g;
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * g * g;
            *p -= rate * (self.m[k] / c1) / ((self.v[k] / c2).sqrt() + eps);
        }
    }
}

/// A small multilayer perceptron with ReLU hidden layers and one output,
/// trained with Adam on squared error.
#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    layers: Vec<Layer>,
    adam: Adam,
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
            adam: Adam::new(n),
        }
    }

    /// The number of parameters.
    pub(crate) fn params(&self) -> usize {
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }

    /// Each layer's outputs (after ReLU, except the last), input first. The
    /// input is `dense` followed by inputs that are `PIXEL` at the indices
    /// `on` (counted after `dense`) and 0 elsewhere; a network with no inputs
    /// past `dense` ignores `on`.
    fn activations(&self, dense: &[f32], on: &[u16]) -> Vec<Vec<f32>> {
        let mut acts = vec![dense.to_vec()];
        for (k, l) in self.layers.iter().enumerate() {
            let input = acts.last().unwrap();
            let last = k + 1 == self.layers.len();
            let sparse = k == 0 && l.inputs > dense.len();
            let out = (0..l.outputs)
                .map(|o| {
                    let row = &l.w[o * l.inputs..(o + 1) * l.inputs];
                    let mut z = l.b[o] + row.iter().zip(input).map(|(w, x)| w * x).sum::<f32>();
                    if sparse {
                        z += PIXEL
                            * on.iter()
                                .map(|&a| row[dense.len() + a as usize])
                                .sum::<f32>();
                    }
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

    /// The prediction for the input `dense` and `on` (see `activations`).
    pub fn predict(&self, dense: &[f32], on: &[u16]) -> f32 {
        self.activations(dense, on).last().unwrap()[0]
    }

    /// The prediction for what the network sees of a position.
    pub fn value(&self, seen: &Seen) -> f32 {
        self.predict(&seen.summary, &seen.picture)
    }

    /// The squared error of the prediction for (`dense`, `on`) against `y`;
    /// adds its gradient to `grad` (one entry per parameter) and returns,
    /// with `input_grad`, its gradient with respect to `dense` too.
    pub(crate) fn backward(
        &self,
        dense: &[f32],
        on: &[u16],
        y: f32,
        grad: &mut [f32],
        input_grad: bool,
    ) -> (f32, Vec<f32>) {
        let n = grad.len();
        let acts = self.activations(dense, on);
        let err = acts.last().unwrap()[0] - y;
        // Back-propagate: delta is d(loss)/d(layer output before ReLU).
        let mut delta = vec![2.0 * err];
        let mut offset = n;
        for k in (0..self.layers.len()).rev() {
            let l = &self.layers[k];
            offset -= l.w.len() + l.b.len();
            let input = &acts[k];
            let want_back = k > 0 || input_grad;
            let mut back = vec![0.0f32; if want_back { input.len() } else { 0 }];
            let sparse = k == 0 && l.inputs > dense.len();
            for o in 0..l.outputs {
                let d = delta[o];
                if d == 0.0 {
                    continue;
                }
                let row = o * l.inputs;
                for i in 0..input.len() {
                    grad[offset + row + i] += d * input[i];
                }
                if want_back {
                    for i in 0..input.len() {
                        back[i] += d * l.w[row + i];
                    }
                }
                if sparse {
                    for &a in on {
                        grad[offset + row + dense.len() + a as usize] += d * PIXEL;
                    }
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
        (err * err, delta)
    }

    /// One Adam step with `grad` (from `backward`), summed over `batch` inputs.
    pub(crate) fn apply(&mut self, grad: &[f32], batch: f32, rate: f32) {
        let params = self
            .layers
            .iter_mut()
            .flat_map(|l| l.w.iter_mut().chain(l.b.iter_mut()));
        self.adam.step(params, grad, batch, rate);
    }

    /// One Adam step on the mean squared error over a batch of inputs
    /// (`dense`, `on`; see `activations`) and targets; returns the error.
    pub fn train(&mut self, xs: &[(&[f32], &[u16])], ys: &[f32], rate: f32) -> f32 {
        let mut grad = vec![0.0f32; self.params()];
        let loss: f32 = xs
            .iter()
            .zip(ys)
            .map(|(&(dense, on), &y)| self.backward(dense, on, y, &mut grad, false).0)
            .sum();
        self.apply(&grad, xs.len() as f32, rate);
        loss / xs.len() as f32
    }

    /// The same network with `inputs` inputs in all, the new ones weighted
    /// zero: it predicts exactly as before, and training can start using
    /// the new inputs from there.
    pub fn widened(&self, inputs: usize) -> Net {
        let first = &self.layers[0];
        assert!(inputs >= first.inputs, "can't narrow a network");
        let mut w = vec![0.0; inputs * first.outputs];
        for o in 0..first.outputs {
            w[o * inputs..o * inputs + first.inputs]
                .copy_from_slice(&first.w[o * first.inputs..(o + 1) * first.inputs]);
        }
        let mut layers = self.layers.clone();
        layers[0] = Layer {
            inputs,
            outputs: first.outputs,
            w,
            b: first.b.clone(),
        };
        let n = layers.iter().map(|l| l.w.len() + l.b.len()).sum();
        Net {
            layers,
            adam: Adam::new(n),
        }
    }

    /// The number of inputs.
    pub fn inputs(&self) -> usize {
        self.layers[0].inputs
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
pub(crate) fn normal(rng: &mut Rng) -> f32 {
    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let v = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    ((-2.0 * (u.max(1e-12)).ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
}

/// Either kind of evaluator: a fully connected network ([`Net`]), or a
/// convolutional one ([`crate::conv::ConvNet`]) that scans the picture.
#[derive(Clone, Debug, PartialEq)]
pub enum Model {
    Net(Net),
    Conv(crate::conv::ConvNet),
}

impl Model {
    /// The predicted points still to come (÷ `SCALE`) after a position.
    pub fn value(&self, seen: &Seen) -> f32 {
        match self {
            Model::Net(n) => n.value(seen),
            Model::Conv(c) => c.value(seen),
        }
    }

    /// One Adam step on the mean squared error over a batch; returns it.
    pub fn train(&mut self, xs: &[&Seen], ys: &[f32], rate: f32) -> f32 {
        match self {
            Model::Net(n) => {
                let xs: Vec<(&[f32], &[u16])> = xs
                    .iter()
                    .map(|x| (&x.summary[..], &x.picture[..]))
                    .collect();
                n.train(&xs, ys, rate)
            }
            Model::Conv(c) => c.train(xs, ys, rate),
        }
    }

    /// A fast network to shortlist moves with before this one judges them.
    pub fn screen(&self) -> Option<&Net> {
        match self {
            Model::Net(_) => None,
            Model::Conv(c) => c.screen(),
        }
    }

    pub fn to_text(&self) -> String {
        match self {
            Model::Net(n) => n.to_text(),
            Model::Conv(c) => c.to_text(),
        }
    }

    /// Weights saved by `to_text`, of either kind.
    pub fn from_text(text: &str) -> Option<Model> {
        if text.starts_with("conv") {
            crate::conv::ConvNet::from_text(text).map(Model::Conv)
        } else {
            Net::from_text(text).map(Model::Net)
        }
    }
}

/// Tiles still to come after `value` is placed on `board`.
pub fn left_after(board: &Board, value: u8) -> [u8; 10] {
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
fn rated(net: &Model, board: &Board, value: u8, left: &[u8; 10]) -> Vec<(Move, Seen, f32)> {
    let mut moves = board.find_valid_moves(value);
    if shape(value, 0).rows == shape(value, 2).rows {
        moves.retain(|m| m.rot < 2);
    }
    let last = left.iter().all(|&c| c == 0);
    let mut b = board.clone();
    // With a screen, it rates every move and only its shortlist is judged
    // by the (slower) network itself.
    let first = net.screen();
    let mut out: Vec<(Move, Seen, f32)> = moves
        .into_iter()
        .map(|mv| {
            b.place(value, mv).expect("a legal move");
            let x = features(&b, left);
            b.undo();
            let later = match (last, first) {
                (true, _) => 0.0,
                (false, Some(s)) => SCALE * s.value(&x),
                (false, None) => SCALE * net.value(&x),
            };
            (mv, x, (value as usize * mv.layer) as f32 + later)
        })
        .collect();
    if first.is_some() && !last {
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out.truncate(SHORTLIST);
        for (mv, x, worth) in out.iter_mut() {
            *worth = (value as usize * mv.layer) as f32 + SCALE * net.value(x);
        }
    }
    out
}

/// Moves a screen passes on to a slower network (see `rated`).
const SHORTLIST: usize = 12;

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
    net: &Model,
    board: &Board,
    value: u8,
    look: Lookahead,
    explore: f64,
    rng: &mut Rng,
) -> (Move, Seen) {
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
            let xs: Vec<(&[f32], &[u16])> = data.iter().map(|(x, _)| (&x[..], &[][..])).collect();
            let ys: Vec<f32> = data.iter().map(|(_, y)| *y).collect();
            loss = net.train(&xs, &ys, 0.01);
        }
        assert!(loss < 0.01, "{loss}");
        // Saving and loading keeps the predictions.
        let back = Net::from_text(&net.to_text()).unwrap();
        assert_eq!(back.predict(&data[5].0, &[]), net.predict(&data[5].0, &[]));
    }

    #[test]
    fn widening_keeps_the_predictions() {
        let mut rng = Rng::new(3);
        let net = Net::new(&[FEATURES, 8, 1], &mut rng);
        let wide = net.widened(FEATURES + PICTURE);
        let mut board = Board::new();
        for &v in &crate::game::shuffled_tiles(&mut rng)[..8] {
            let mv = board.find_valid_moves(v)[0];
            board.place(v, mv).unwrap();
        }
        let seen = features(&board, &[1; 10]);
        assert!(!seen.picture.is_empty());
        assert_eq!(wide.value(&seen), net.value(&seen));
        assert_eq!(wide.inputs(), FEATURES + PICTURE);
    }

    #[test]
    fn plays_legal_moves() {
        let mut rng = Rng::new(2);
        let net = Net::new(&[FEATURES + PICTURE, 8, 1], &mut rng);
        let mut board = Board::new();
        for &v in &crate::game::shuffled_tiles(&mut rng) {
            let look = Lookahead { top: 3, samples: 2 };
            let (mv, x) = choose(&Model::Net(net.clone()), &board, v, look, 0.1, &mut rng);
            assert!(board.is_valid_move(v, mv));
            assert!(x.summary.iter().all(|f| f.is_finite()));
            assert!(x.picture.iter().all(|&k| (k as usize) < PICTURE));
            // Four quarter turns bring the picture back.
            assert_eq!(x.turned(1).turned(3), x);
            board.place(v, mv).unwrap();
        }
        assert_eq!(board.pieces().len(), 20);
    }
}
