//! Teaching a [`Brain`] from recorded games (see `bin/teach`): what each
//! position should have predicted, back-propagation through the network, and
//! Adam. The gradients are checked against finite differences.

#![allow(clippy::needless_range_loop)] // lanes and rows go side by side

use std::thread;

use crate::board::{Board, Move, HEIGHT, WIDTH};
use crate::brain::{cell, pooled, Block, Brain, Buffers, Mlp, Search, Thinker, CELLS, LANE};
use crate::game::shuffled_tiles;
use crate::learn::{FEATURES, SCALE};
use crate::piece::shape;
use crate::rng::Rng;
use crate::sight::{Scene, CHANNELS};

/// A finished game, with what the player thought.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// The tiles, in order, and where they went.
    pub tiles: [(u8, Move); 20],
    /// The worth of the best move on each turn, as the player saw it: the
    /// points for the tile and those it expected later.
    pub worth: [f32; 20],
    /// Whether it explored on that turn instead of playing the best move.
    pub explored: [bool; 20],
}

/// Moves an exploring player picks among, besides the best.
const EXPLORED: usize = 8;

impl Record {
    /// Play the deal of `seed` (the tiles `game::play_games` deals for it).
    /// With probability `explore`, a move is one of the next best few
    /// instead of the best.
    pub fn play(thinker: &mut Thinker, seed: u64, search: Search, explore: f64) -> Record {
        Record::play_looking(thinker, seed, search, explore, 0.0, search).0
    }

    /// The same, but with probability `look` a move is chosen by `deep`,
    /// which looks ahead; what it found out on those turns comes too.
    pub fn play_looking(
        thinker: &mut Thinker,
        seed: u64,
        search: Search,
        explore: f64,
        look: f64,
        deep: Search,
    ) -> (Record, Vec<Look>) {
        let deal = shuffled_tiles(&mut Rng::new(seed));
        let mut rng = Rng::new(seed ^ 0x6272_6169_6e00_0000);
        let mut board = Board::new();
        let mut record = Record {
            tiles: [(0, Move::new(0, 0, 0, 0)); 20],
            worth: [0.0; 20],
            explored: [false; 20],
        };
        let mut looks = Vec::new();
        let roll = |rng: &mut Rng| (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        for (k, &v) in deal.iter().enumerate() {
            // The first turn has one move, and the last two are worked out.
            let looking = look > 0.0 && (1..18).contains(&k) && roll(&mut rng) < look;
            let how = if looking { deep } else { search };
            let rated = thinker.consider(&mut board, v, how, &mut rng);
            if looking && rated.len() > 1 {
                looks.push(Look::new(&record.tiles[..k], v, &rated));
            }
            let choices = rated.len().min(EXPLORED);
            let explores = roll(&mut rng) < explore && choices > 1;
            let pick = if explores {
                1 + rng.below(choices - 1)
            } else {
                0
            };
            record.tiles[k] = (v, rated[pick].0);
            record.worth[k] = rated[0].1;
            record.explored[k] = explores;
            board.place(v, rated[pick].0).expect("a legal move");
        }
        (record, looks)
    }

    pub fn score(&self) -> usize {
        self.tiles.iter().map(|(v, m)| *v as usize * m.layer).sum()
    }

    /// The position after the first `placed` tiles, the whole board turned
    /// `quarters` quarter turns (which changes nothing that matters), and
    /// the tiles to come.
    pub fn position(&self, placed: usize, quarters: usize) -> (Board, [u8; 10]) {
        position(self.tiles[..placed].iter().copied(), quarters)
    }

    /// What each position is taught, the points still to come after 1 to 19
    /// tiles. Going back from the end, the target after k tiles mixes the
    /// worth the player saw in its next move (`1 - blend` of it) with the
    /// points that move made plus the target after it (`blend` of it): less
    /// luck than the final score, less wishful than the player. Where the
    /// next move explored, what came of it says nothing about good play, so
    /// only the worth of the best move counts.
    pub fn targets(&self, blend: f32) -> [f32; 19] {
        let mut out = [0.0; 19];
        let mut later = 0.0;
        for k in (1..20).rev() {
            let (v, m) = self.tiles[k];
            let played = v as f32 * m.layer as f32 + later;
            later = if self.explored[k] {
                self.worth[k]
            } else {
                (1.0 - blend) * self.worth[k] + blend * played
            };
            out[k - 1] = later;
        }
        out
    }

    /// Bytes a record takes in a file.
    pub const BYTES: usize = 180;

    pub fn to_bytes(&self) -> [u8; Record::BYTES] {
        let mut out = [0; Record::BYTES];
        for (k, &(v, m)) in self.tiles.iter().enumerate() {
            out[4 * k..4 * k + 4].copy_from_slice(&pack(v, m));
            out[80 + 4 * k..84 + 4 * k].copy_from_slice(&self.worth[k].to_le_bytes());
            out[160 + k] = self.explored[k] as u8;
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Record {
        assert_eq!(b.len(), Record::BYTES);
        Record {
            tiles: std::array::from_fn(|k| unpack(&b[4 * k..4 * k + 4])),
            worth: std::array::from_fn(|k| {
                f32::from_le_bytes(b[80 + 4 * k..84 + 4 * k].try_into().unwrap())
            }),
            explored: std::array::from_fn(|k| b[160 + k] != 0),
        }
    }
}

/// A turn a player looked ahead on: the moves it looked into, and what it
/// expects to score after each. That is a lesson on every one of them, with
/// the luck of the next tile averaged out, and on what sets them apart.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    /// The tiles placed before.
    before: Vec<(u8, Move)>,
    value: u8,
    /// The moves for `value`, and the points still to come after each.
    pub judged: Vec<(Move, f32)>,
}

/// Moves kept of a look.
const JUDGED: usize = 5;

impl Look {
    /// From moves and their worth, best first.
    fn new(before: &[(u8, Move)], value: u8, rated: &[(Move, f32)]) -> Look {
        Look {
            before: before.to_vec(),
            value,
            judged: rated
                .iter()
                .take(JUDGED)
                .map(|&(m, worth)| (m, worth - value as f32 * m.layer as f32))
                .collect(),
        }
    }

    /// The position after the `n`th move judged, as [`Record::position`].
    pub fn position(&self, n: usize, quarters: usize) -> (Board, [u8; 10]) {
        let last = (self.value, self.judged[n].0);
        position(self.before.iter().copied().chain([last]), quarters)
    }

    /// How far `brain` is from what looking found: on average over the
    /// moves (above it: positive), and the variance around that, which is
    /// what can make it choose another move.
    pub fn error(&self, brain: &Brain, buf: &mut Buffers) -> (f64, f64) {
        let off: Vec<f64> = (0..self.judged.len())
            .map(|n| {
                let (board, left) = self.position(n, 0);
                let scene = Scene::new(&board, &left);
                (brain.value(&scene, &scene.summary(), buf) - self.judged[n].1) as f64
            })
            .collect();
        let mean = off.iter().sum::<f64>() / off.len() as f64;
        let var = off.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / off.len() as f64;
        (mean, var)
    }

    /// How many points less than the best move the one `brain` would choose
    /// is worth, by what looking found.
    pub fn lost(&self, brain: &Brain, buf: &mut Buffers) -> f64 {
        let now = |n: usize| self.value as f32 * self.judged[n].0.layer as f32;
        let (mut best, mut chosen) = (f32::MIN, (f32::MIN, 0.0));
        for (n, &(_, later)) in self.judged.iter().enumerate() {
            let (board, left) = self.position(n, 0);
            let scene = Scene::new(&board, &left);
            let ours = now(n) + brain.value(&scene, &scene.summary(), buf);
            let worth = now(n) + later;
            best = best.max(worth);
            if ours > chosen.0 {
                chosen = (ours, worth);
            }
        }
        (best - chosen.1) as f64
    }

    /// Bytes a look takes in a file.
    pub const BYTES: usize = 84 + 8 * JUDGED;

    pub fn to_bytes(&self) -> [u8; Look::BYTES] {
        let mut out = [0; Look::BYTES];
        for (k, &(v, m)) in self.before.iter().enumerate() {
            out[4 * k..4 * k + 4].copy_from_slice(&pack(v, m));
        }
        out[80] = self.before.len() as u8;
        out[81] = self.judged.len() as u8;
        for (k, &(m, later)) in self.judged.iter().enumerate() {
            let at = 84 + 8 * k;
            out[at..at + 4].copy_from_slice(&pack(self.value, m));
            out[at + 4..at + 8].copy_from_slice(&later.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Look {
        assert_eq!(b.len(), Look::BYTES);
        let four = |at: usize| &b[at..at + 4];
        Look {
            before: (0..b[80] as usize).map(|k| unpack(four(4 * k))).collect(),
            value: unpack(four(84)).0,
            judged: (0..b[81] as usize)
                .map(|k| {
                    let later = f32::from_le_bytes(four(88 + 8 * k).try_into().unwrap());
                    (unpack(four(84 + 8 * k)).1, later)
                })
                .collect(),
        }
    }
}

/// A tile and its place in four bytes.
fn pack(v: u8, m: Move) -> [u8; 4] {
    [v | (m.rot as u8) << 4, m.layer as u8, m.i as u8, m.j as u8]
}

fn unpack(t: &[u8]) -> (u8, Move) {
    let rot = (t[0] >> 4) as usize;
    let mv = Move::new(t[1] as usize, t[2] as usize, t[3] as usize, rot);
    (t[0] & 15, mv)
}

/// The position these tiles make, with the board turned, and what is left.
fn position(tiles: impl Iterator<Item = (u8, Move)>, quarters: usize) -> (Board, [u8; 10]) {
    let mut board = Board::new();
    let mut left = [2u8; 10];
    for (v, m) in tiles {
        board
            .place(v, turned(v, m, quarters))
            .expect("a recorded move");
        left[v as usize] -= 1;
    }
    (board, left)
}

/// `mv` after the whole board turns `quarters` quarter turns clockwise.
fn turned(value: u8, mut mv: Move, quarters: usize) -> Move {
    // About the middle of a square that both sides of the board hold.
    let side = HEIGHT.min(WIDTH);
    let shift = (HEIGHT - side) / 2;
    for _ in 0..quarters % 4 {
        let s = shape(value, mv.rot);
        let (i, j) = (mv.i - shift, mv.j);
        mv = Move::new(mv.layer, j + shift, side - i - s.h, (mv.rot + 1) % 4);
    }
    mv
}

/// `sum(a × b)`.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = [0.0f32; LANE];
    let (a, b) = (a.chunks_exact(LANE), b.chunks_exact(LANE));
    let rest: f32 = a
        .remainder()
        .iter()
        .zip(b.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in a.zip(b) {
        for n in 0..LANE {
            sum[n] += x[n] * y[n];
        }
    }
    sum.iter().sum::<f32>() + rest
}

/// `y += a × x`.
#[inline(always)]
fn add(a: f32, x: &[f32], y: &mut [f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

impl Mlp {
    /// Predict for `x`, add the gradient of `weight × (prediction - y)²` to
    /// `grad`, and put its gradient by the input in `back`. Returns the
    /// squared error.
    #[inline(always)]
    fn learn(&self, x: &[f32], y: f32, weight: f32, grad: &mut Mlp, back: &mut Vec<f32>) -> f32 {
        let mut acts = vec![x.to_vec()];
        for (k, l) in self.0.iter().enumerate() {
            let mut out = l.b.clone();
            for (i, &x) in acts[k].iter().enumerate() {
                if x != 0.0 {
                    add(x, &l.w[i * l.outputs..(i + 1) * l.outputs], &mut out);
                }
            }
            if k + 1 < self.0.len() {
                out.iter_mut().for_each(|x| *x = x.max(0.0));
            }
            acts.push(out);
        }
        let error = acts.last().unwrap()[0] - y;
        let mut d = vec![2.0 * weight * error];
        for (k, l) in self.0.iter().enumerate().rev() {
            let g = &mut grad.0[k];
            add(1.0, &d, &mut g.b);
            back.clear();
            for (i, &x) in acts[k].iter().enumerate() {
                // A zero is an input that adds nothing, or a unit ReLU has
                // switched off: nothing to learn through either.
                if x == 0.0 {
                    back.push(0.0);
                    continue;
                }
                let at = i * l.outputs..(i + 1) * l.outputs;
                back.push(dot(&l.w[at.clone()], &d));
                add(x, &d, &mut g.w[at]);
            }
            if k > 0 {
                std::mem::swap(&mut d, back);
            }
        }
        error * error
    }
}

/// Space for one position's forward pass, kept for going back through it.
#[derive(Default)]
struct Tape {
    /// What each block starts from, and what the last leaves.
    x: Vec<Vec<f32>>,
    /// Each block's filtered values and outputs, cell by cell.
    f: Vec<Vec<f32>>,
    out: Vec<Vec<f32>>,
    /// Gradients by `x`, before and after a block.
    d: Vec<f32>,
    before: Vec<f32>,
    /// All cells pooled before each block that wants it, and what the block
    /// then adds to every cell alike.
    pools: Vec<Vec<f32>>,
    bias: Vec<f32>,
    head: Vec<f32>,
    back: Vec<f32>,
}

/// Go back through one cell of a block. `d` is the gradient by its outputs
/// and `f` its filtered values; adds to the gradient of the weights in
/// `grad`, and to the gradient by what the block started from in `before`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cell_back<const F: bool, const K: usize>(
    block: &Block,
    x: &[f32],
    at: usize,
    stride: usize,
    f: &[f32],
    d: &[Lane; K],
    grad: &mut Block,
    before: &mut [f32],
) {
    let c = K * LANE;
    let mut df = [[0.0f32; LANE]; K];
    #[cfg(target_arch = "x86_64")]
    if F {
        // SAFETY: fused paths only run on processors with AVX2 and FMA, and
        // the function checks the lengths it uses.
        unsafe { mix_back::<K>(block, f, d, grad, &mut df) };
    }
    if !F {
        let d = d.as_flattened();
        for i in 0..c {
            let row = i * c..(i + 1) * c;
            df[i / LANE][i % LANE] = dot(&block.mix[row.clone()], d);
            add(f[i], d, &mut grad.mix[row]);
        }
    }
    let (df, d) = (df.as_flattened(), d.as_flattened());
    add(1.0, d, &mut grad.b);
    for n in 0..9 {
        let from = at + n / 3 * stride + n % 3 * c;
        let (x, before) = (&x[from..from + c], &mut before[from..from + c]);
        let by = &block.filter[n * c..(n + 1) * c];
        let g = &mut grad.filter[n * c..(n + 1) * c];
        for k in 0..c {
            g[k] += x[k] * df[k];
            before[k] += by[k] * df[k];
        }
    }
}

type Lane = [f32; LANE];

/// The part of [`cell_back`] through the mix.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn mix_back<const K: usize>(
    block: &Block,
    f: &[f32],
    d: &[Lane; K],
    grad: &mut Block,
    df: &mut [Lane; K],
) {
    use std::arch::x86_64::*;
    let c = K * LANE;
    assert!(block.mix.len() == c * c && grad.mix.len() == c * c && f.len() == c);
    let mut by = [_mm256_setzero_ps(); K];
    for k in 0..K {
        by[k] = _mm256_loadu_ps(d[k].as_ptr());
    }
    let (m, g) = (block.mix.as_ptr(), grad.mix.as_mut_ptr());
    for i in 0..c {
        let v = _mm256_broadcast_ss(&f[i]);
        let mut sum = _mm256_setzero_ps();
        for k in 0..K {
            let at = i * c + k * LANE;
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(m.add(at)), by[k], sum);
            let new = _mm256_fmadd_ps(v, by[k], _mm256_loadu_ps(g.add(at)));
            _mm256_storeu_ps(g.add(at), new);
        }
        let half = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        let two = _mm_add_ps(half, _mm_movehl_ps(half, half));
        let one = _mm_add_ss(two, _mm_shuffle_ps(two, two, 1));
        df[i / LANE][i % LANE] = _mm_cvtss_f32(one);
    }
}

/// Go back through [`pooled`]: add to `d`, the gradient by the cells `x`,
/// what comes from the gradients by their mean and their maximum.
#[inline(always)]
fn unpool(x: &[f32], (h, w): (usize, usize), dmean: &[f32], dmax: &[f32], d: &mut [f32]) {
    let c = dmean.len();
    let stride = (w + 2) * c;
    let (mut max, mut top) = (vec![0.0f32; c], vec![usize::MAX; c]);
    for r in 0..h {
        for j in 0..w {
            let at = (r + 1) * stride + (j + 1) * c;
            let (cell, d) = (&x[at..at + c], &mut d[at..at + c]);
            for k in 0..c {
                d[k] += dmean[k] / CELLS;
                if cell[k] > max[k] {
                    max[k] = cell[k];
                    top[k] = at + k;
                }
            }
        }
    }
    for k in 0..c {
        if top[k] != usize::MAX {
            d[top[k]] += dmax[k];
        }
    }
}

/// A position to learn from.
pub struct Lesson {
    pub scene: Scene,
    /// The points still to come it should predict.
    pub target: f32,
}

impl Brain {
    /// The same shape, all zeros: for gradients and Adam's averages.
    pub fn zeros(&self) -> Brain {
        let mut z = self.clone();
        z.groups_mut().into_iter().for_each(|g| g.fill(0.0));
        z
    }

    /// Take the weights of `from`, or, if its full network has another shape,
    /// its quick network only. Returns whether it took everything.
    pub fn take(&mut self, from: Brain) -> bool {
        let shape = |b: &Brain| b.groups().iter().map(|g| g.len()).collect::<Vec<_>>();
        let whole = shape(self) == shape(&from);
        if whole {
            *self = from;
        } else {
            self.quick = from.quick;
        }
        whole
    }

    /// Every group of weights, in the order they're saved.
    pub fn groups(&self) -> Vec<&Vec<f32>> {
        let mut out = vec![&self.embed, &self.base, &self.global];
        for b in &self.blocks {
            out.extend([&b.filter, &b.mix, &b.b]);
            out.extend((!b.pool.is_empty()).then_some(&b.pool));
        }
        for l in self.head.0.iter().chain(&self.quick.0) {
            out.extend([&l.w, &l.b]);
        }
        out
    }

    pub fn groups_mut(&mut self) -> Vec<&mut Vec<f32>> {
        let mut out = vec![&mut self.embed, &mut self.base, &mut self.global];
        for b in &mut self.blocks {
            out.extend([&mut b.filter, &mut b.mix, &mut b.b]);
            out.extend((!b.pool.is_empty()).then_some(&mut b.pool));
        }
        for l in self.head.0.iter_mut().chain(&mut self.quick.0) {
            out.extend([&mut l.w, &mut l.b]);
        }
        out
    }

    /// Weights as [`Brain::from_text`] reads them.
    pub fn to_text(&self) -> String {
        let hidden = |m: &Mlp| format!("{} {}", m.0[0].outputs, m.0[1].outputs);
        let mut out = format!(
            "brain {} {} {} {}{}\n",
            self.width,
            self.blocks.len(),
            hidden(&self.head),
            hidden(&self.quick),
            match self.blocks.iter().any(|b| !b.pool.is_empty()) {
                true => " pool",
                false => "",
            }
        );
        for g in self.groups() {
            let line: Vec<String> = g.iter().map(|x| x.to_string()).collect();
            out += &line.join(" ");
            out.push('\n');
        }
        out
    }

    /// Add the gradient of both networks' squared errors on `lesson` to
    /// `grad`; returns the errors (full, quick), in units of [`SCALE`].
    fn learn(&self, lesson: &Lesson, grad: &mut Brain, tape: &mut Tape) -> (f32, f32) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the processor has the features.
            return unsafe { self.learn_avx2(lesson, grad, tape) };
        }
        self.learn_any::<false>(lesson, grad, tape)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn learn_avx2(&self, l: &Lesson, grad: &mut Brain, tape: &mut Tape) -> (f32, f32) {
        self.learn_any::<true>(l, grad, tape)
    }

    #[inline(always)]
    fn learn_any<const F: bool>(&self, l: &Lesson, g: &mut Brain, t: &mut Tape) -> (f32, f32) {
        match self.width / LANE {
            2 => self.learn_in::<F, 2>(l, g, t),
            3 => self.learn_in::<F, 3>(l, g, t),
            4 => self.learn_in::<F, 4>(l, g, t),
            6 => self.learn_in::<F, 6>(l, g, t),
            8 => self.learn_in::<F, 8>(l, g, t),
            _ => unreachable!("widths are checked when loading"),
        }
    }

    #[inline(always)]
    fn learn_in<const F: bool, const K: usize>(
        &self,
        lesson: &Lesson,
        grad: &mut Brain,
        tape: &mut Tape,
    ) -> (f32, f32) {
        let c = K * LANE;
        let scene = &lesson.scene;
        let summary = scene.summary();
        let y = lesson.target / SCALE;
        let n = self.blocks.len();
        tape.x.resize_with(n + 1, Vec::new);
        tape.f.resize_with(n, Vec::new);
        tape.out.resize_with(n, Vec::new);
        tape.pools.resize_with(n, Vec::new);

        // Forward, as `Brain::cells`, keeping everything.
        let (h, w) = self.start::<F, K>(scene, &summary, &mut tape.x[0]);
        let stride = (w + 2) * c;
        let row = |r: usize| (r + 1) * stride + c..(r + 1) * stride + c + w * c;
        for (b, block) in self.blocks.iter().enumerate() {
            let (f, out) = (&mut tape.f[b], &mut tape.out[b]);
            f.resize(h * w * c, 0.0);
            out.resize(h * w * c, 0.0);
            let (done, next) = tape.x.split_at_mut(b + 1);
            let (x, next) = (&done[b], &mut next[0]);
            tape.pools[b].clear();
            if !block.pool.is_empty() {
                pooled(x, h, w, c, &mut tape.pools[b]);
            }
            block.bias::<F>(&tape.pools[b], &mut tape.bias);
            for (k, (f, out)) in f
                .chunks_exact_mut(c)
                .zip(out.chunks_exact_mut(c))
                .enumerate()
            {
                let at = k / w * stride + k % w * c;
                cell::<F, K>(block, &tape.bias, x, at, stride, f, out);
            }
            next.clear();
            next.extend_from_slice(x);
            for r in 0..h {
                add(1.0, &out[r * w * c..(r + 1) * w * c], &mut next[row(r)]);
            }
        }
        let last = &tape.x[n];
        tape.head.clear();
        tape.head.extend_from_slice(&summary);
        pooled(last, h, w, c, &mut tape.head);

        // Back again.
        let quick = self
            .quick
            .learn(&summary, y, 1.0, &mut grad.quick, &mut tape.back);
        let full = self
            .head
            .learn(&tape.head, y, 1.0, &mut grad.head, &mut tape.back);
        let (dmean, dmax) = tape.back[FEATURES..].split_at(c);
        let d = &mut tape.d;
        d.clear();
        d.resize(last.len(), 0.0);
        unpool(last, (h, w), dmean, dmax, d);
        for b in (0..n).rev() {
            let (x, f, out) = (&tape.x[b], &tape.f[b], &tape.out[b]);
            let before = &mut tape.before;
            before.clear();
            before.extend_from_slice(d);
            let mut all = [[0.0f32; LANE]; K];
            for k in 0..h * w {
                let (r, j) = (k / w, k % w);
                let at = r * stride + j * c;
                let from = &d[at + stride + c..at + stride + 2 * c];
                let out = &out[k * c..(k + 1) * c];
                let mut dout = [[0.0f32; LANE]; K];
                let mut any = false;
                for (i, slot) in dout.as_flattened_mut().iter_mut().enumerate() {
                    *slot = if out[i] > 0.0 { from[i] } else { 0.0 };
                    any |= out[i] > 0.0;
                }
                if any {
                    add(1.0, dout.as_flattened(), all.as_flattened_mut());
                    let f = &f[k * c..(k + 1) * c];
                    let (block, g) = (&self.blocks[b], &mut grad.blocks[b]);
                    cell_back::<F, K>(block, x, at, stride, f, &dout, g, before);
                }
            }
            let (pool, g) = (&self.blocks[b].pool, &mut grad.blocks[b].pool);
            if !pool.is_empty() {
                let all = all.as_flattened();
                tape.back.clear();
                for (i, &p) in tape.pools[b].iter().enumerate() {
                    let at = i * c..(i + 1) * c;
                    tape.back.push(dot(&pool[at.clone()], all));
                    add(p, all, &mut g[at]);
                }
                let (dmean, dmax) = tape.back.split_at(c);
                unpool(x, (h, w), dmean, dmax, before);
            }
            std::mem::swap(d, before);
        }
        // What the cells started as: only what ReLU let through.
        let x = &tape.x[0];
        let mut all = [[0.0f32; LANE]; K];
        for r in 0..h {
            for (d, x) in d[row(r)].chunks_exact_mut(c).zip(x[row(r)].chunks_exact(c)) {
                for k in 0..c {
                    d[k] = if x[k] > 0.0 { d[k] } else { 0.0 };
                    all[k / LANE][k % LANE] += d[k];
                }
            }
        }
        let all = all.as_flattened();
        add(1.0, all, &mut grad.base);
        for (i, &s) in summary.iter().enumerate() {
            if s != 0.0 {
                add(s, all, &mut grad.global[i * c..(i + 1) * c]);
            }
        }
        let (top, _, edge, _) = scene.frame();
        for ch in (0..CHANNELS).filter(|&ch| scene.has(ch)) {
            let g = &mut grad.embed[ch * c..(ch + 1) * c];
            for (r, bits) in scene.channel(ch)[top..top + h].iter().enumerate() {
                let mut bits = bits >> edge;
                while bits != 0 {
                    let at = row(r).start + bits.trailing_zeros() as usize * c;
                    bits &= bits - 1;
                    add(1.0, &d[at..at + c], g);
                }
            }
        }
        (full, quick)
    }
}

/// A network being taught: its weights, Adam's averages, and a slow average
/// of the weights, which plays better than the weights of the moment.
pub struct Pupil {
    pub brain: Brain,
    pub average: Brain,
    m: Brain,
    v: Brain,
    pub steps: u64,
}

/// How much of the average of the weights each step keeps, at most.
const KEEP: f32 = 0.9995;

impl Pupil {
    pub fn new(brain: Brain) -> Pupil {
        Pupil {
            average: brain.clone(),
            m: brain.zeros(),
            v: brain.zeros(),
            brain,
            steps: 0,
        }
    }

    /// One Adam step on `batch`, made by calling `lesson` for each of its
    /// `n` positions on `threads` threads. Returns the mean squared errors
    /// (full, quick), in points squared.
    pub fn step(
        &mut self,
        n: usize,
        threads: usize,
        rate: f32,
        lesson: &(impl Fn(usize) -> Lesson + Sync),
    ) -> (f64, f64) {
        let brain = &self.brain;
        let part = n.div_ceil(threads.max(1));
        let parts: Vec<(Brain, f64, f64)> = thread::scope(|s| {
            let jobs: Vec<_> = (0..n)
                .step_by(part)
                .map(|from| {
                    s.spawn(move || {
                        let mut grad = brain.zeros();
                        let mut tape = Tape::default();
                        let (mut full, mut quick) = (0.0, 0.0);
                        for k in from..(from + part).min(n) {
                            let (a, b) = brain.learn(&lesson(k), &mut grad, &mut tape);
                            full += a as f64;
                            quick += b as f64;
                        }
                        (grad, full, quick)
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        let mut parts = parts.into_iter();
        let (mut grad, mut full, mut quick) = parts.next().expect("a batch");
        for (g, a, b) in parts {
            for (to, from) in grad.groups_mut().into_iter().zip(g.groups()) {
                add(1.0, from, to);
            }
            full += a;
            quick += b;
        }
        self.apply(&grad, n as f32, rate);
        let scale = (SCALE * SCALE) as f64 / n as f64;
        (full * scale, quick * scale)
    }

    fn apply(&mut self, grad: &Brain, batch: f32, rate: f32) {
        self.steps += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let t = self.steps.min(1_000_000) as i32;
        let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        let keep = KEEP.min(self.steps as f32 / (self.steps as f32 + 10.0));
        let groups = self
            .brain
            .groups_mut()
            .into_iter()
            .zip(self.average.groups_mut())
            .zip(self.m.groups_mut())
            .zip(self.v.groups_mut())
            .zip(grad.groups());
        for ((((w, a), m), v), g) in groups {
            for k in 0..w.len() {
                let g = g[k] / batch;
                m[k] = b1 * m[k] + (1.0 - b1) * g;
                v[k] = b2 * v[k] + (1.0 - b2) * g * g;
                w[k] -= rate * (m[k] / c1) / ((v[k] / c2).sqrt() + eps);
                a[k] = keep * a[k] + (1.0 - keep) * w[k];
            }
        }
    }

    /// Everything needed to go on teaching later.
    pub fn to_text(&self) -> String {
        let mut out = format!("pupil {}\n", self.steps);
        for b in [&self.brain, &self.average, &self.m, &self.v] {
            out += &b.to_text();
        }
        out
    }

    pub fn from_text(text: &str) -> Option<Pupil> {
        let (first, rest) = text.split_once('\n')?;
        let steps = first.strip_prefix("pupil ")?.parse().ok()?;
        let starts: Vec<usize> = rest.match_indices("brain ").map(|(k, _)| k).collect();
        let &[_, b, c, d] = &starts[..] else {
            return None;
        };
        Some(Pupil {
            brain: Brain::from_text(&rest[..b])?,
            average: Brain::from_text(&rest[b..c])?,
            m: Brain::from_text(&rest[c..d])?,
            v: Brain::from_text(&rest[d..])?,
            steps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::Buffers;

    fn games(brain: &Brain, n: u64, explore: f64) -> Vec<Record> {
        let mut thinker = Thinker::new(brain);
        let search = Search {
            keep: 3,
            ..Search::default()
        };
        (0..n)
            .map(|s| Record::play(&mut thinker, s, search, explore))
            .collect()
    }

    fn lesson(r: &Record, placed: usize, target: f32) -> Lesson {
        let (board, left) = r.position(placed, 0);
        Lesson {
            scene: Scene::new(&board, &left),
            target,
        }
    }

    #[test]
    fn records_survive_a_file_and_targets_add_up() {
        let brain = Brain::random(16, 1, [8, 8, 8, 8], &mut Rng::new(1));
        for r in games(&brain, 4, 0.3) {
            assert_eq!(Record::from_bytes(&r.to_bytes()), r);
            assert!(r.explored.iter().any(|&e| e));
            // From the last exploring move on, unblended targets are the
            // points scored; before it, they start from what it was worth.
            let t = r.targets(1.0);
            let points = |k: usize| r.tiles[k].0 as f32 * r.tiles[k].1.layer as f32;
            let last = (0..20).rev().find(|&k| r.explored[k]).unwrap();
            for k in 1..20 {
                if k > last {
                    let rest: f32 = (k..20).map(points).sum();
                    assert_eq!(t[k - 1], rest);
                } else if r.explored[k] {
                    assert_eq!(t[k - 1], r.worth[k]);
                }
            }
            // All of the player's own estimate, and nothing of the outcome.
            assert_eq!(r.targets(0.0), r.worth[1..]);
        }
    }

    #[test]
    fn looks_keep_what_looking_ahead_found() {
        let brain = Brain::random(16, 1, [8, 8, 8, 8], &mut Rng::new(1));
        let mut thinker = Thinker::new(&brain);
        let quick = Search {
            keep: 3,
            ..Search::default()
        };
        let deep = Search { top: 3, ..quick };
        let mut rng = Rng::new(0);
        for seed in 0..3 {
            let (r, looks) = Record::play_looking(&mut thinker, seed, quick, 0.2, 1.0, deep);
            assert_eq!(looks.len(), 17);
            for (l, k) in looks.iter().zip(1..) {
                assert_eq!(&Look::from_bytes(&l.to_bytes()), l);
                assert_eq!(l.before, r.tiles[..k]);
                // Looking again finds the same, for the same places.
                let (mut board, _) = r.position(k, 0);
                let v = r.tiles[k].0;
                let again = thinker.consider(&mut board, v, deep, &mut rng);
                assert_eq!(l.judged.len(), again.len());
                for (n, &(m, worth)) in again.iter().enumerate() {
                    let (there, left) = l.position(n, 0);
                    assert_eq!(there.pieces().last().map(|p| p.value), Some(v));
                    assert_eq!(there.score() - board.score(), v as i64 * m.layer as i64);
                    assert_eq!(left.iter().sum::<u8>() as usize, 19 - k);
                    let points = v as f32 * m.layer as f32;
                    assert!((l.judged[n].1 + points - worth).abs() < 1e-3);
                }
                // The network's own choice, by what looking found.
                let worth = |n: usize| v as f32 * l.judged[n].0.layer as f32 + l.judged[n].1;
                let mut buf = Buffers::default();
                let own = (0..l.judged.len()).map(|n| {
                    let (there, left) = l.position(n, 0);
                    let scene = Scene::new(&there, &left);
                    let later = brain.value(&scene, &scene.summary(), &mut buf);
                    later + v as f32 * l.judged[n].0.layer as f32
                });
                let own: Vec<f32> = own.collect();
                let pick = (0..own.len()).fold(0, |a, n| if own[n] > own[a] { n } else { a });
                let best = (0..own.len()).map(worth).fold(f32::MIN, f32::max);
                let lost = l.lost(&brain, &mut buf);
                assert!((lost - (best - worth(pick)) as f64).abs() < 1e-3);
            }
            // Never looking is plain play.
            let plain = Record::play(&mut thinker, seed, quick, 0.2);
            let never = Record::play_looking(&mut thinker, seed, quick, 0.2, 0.0, deep);
            assert_eq!(never, (plain, vec![]));
        }
    }

    #[test]
    fn turning_the_board_keeps_the_game() {
        let brain = Brain::random(16, 1, [8, 8, 8, 8], &mut Rng::new(1));
        for r in games(&brain, 5, 0.0) {
            for quarters in 1..4 {
                let mut b = Board::new();
                for (k, &(v, m)) in r.tiles.iter().enumerate() {
                    let mv = turned(v, m, quarters);
                    assert!(k == 0 || b.is_valid_move(v, mv));
                    b.place(v, mv).unwrap();
                    assert_eq!(turned(v, mv, 4 - quarters), m);
                }
                let (here, left) = r.position(6, 0);
                let there = r.position(6, quarters).0;
                let (a, b) = (Scene::new(&here, &left), Scene::new(&there, &left));
                assert_eq!(a.summary(), b.summary());
                let ((_, h, _, w), (_, h2, _, w2)) = (a.frame(), b.frame());
                assert_eq!((h, w), if quarters == 2 { (h2, w2) } else { (w2, h2) });
            }
        }
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = Rng::new(3);
        let brain = Brain::random(16, 2, [8, 8, 8, 8], &mut rng);
        gradients_match(brain.clone(), &mut rng);
        gradients_match(brain.pooling(0.1, &mut rng), &mut rng);
    }

    fn gradients_match(mut brain: Brain, rng: &mut Rng) {
        let r = &games(&brain, 1, 0.0)[0];
        let l = lesson(r, 9, 30.0);
        let mut grad = brain.zeros();
        let mut plain = brain.zeros();
        let mut tape = Tape::default();
        let loss = brain.learn(&l, &mut grad, &mut tape);
        let other = brain.learn_any::<false>(&l, &mut plain, &mut tape);
        assert!((loss.0 - other.0).abs() < 1e-3 * loss.0.max(1.0));
        let mut buf = Buffers::default();
        let mut both = |b: &Brain| -> f64 {
            let s = l.scene.summary();
            let e = |p: f32| ((p - l.target) / SCALE) as f64;
            e(b.value(&l.scene, &s, &mut buf)).powi(2) + e(b.quick(&s, &mut buf)).powi(2)
        };
        assert!((both(&brain) - (loss.0 + loss.1) as f64).abs() < 1e-3);
        let sizes: Vec<usize> = brain.groups().iter().map(|g| g.len()).collect();
        let (mut close, mut tried) = (0, 0);
        for (g, &size) in sizes.iter().enumerate() {
            let largest = grad.groups()[g].iter().fold(0.0f32, |a, x| a.max(x.abs()));
            for (a, b) in grad.groups()[g].iter().zip(plain.groups()[g]) {
                assert!((a - b).abs() <= 1e-3 * largest.max(1e-3), "group {g}");
            }
            for _ in 0..12 {
                let k = rng.below(size);
                let ours = grad.groups()[g][k] as f64;
                let was = brain.groups()[g][k];
                let e = 2e-3f32;
                brain.groups_mut()[g][k] = was + e;
                let up = both(&brain);
                brain.groups_mut()[g][k] = was - e;
                let down = both(&brain);
                brain.groups_mut()[g][k] = was;
                let real = (up - down) / (2.0 * e as f64);
                tried += 1;
                // Now and then a step crosses a ReLU's corner.
                close += ((ours - real).abs() < 0.02 * ours.abs().max(largest as f64 * 0.05)
                    || (ours - real).abs() < 2e-3) as usize;
            }
        }
        assert!(close * 100 >= tried * 93, "{close} of {tried}");
    }

    #[test]
    fn learns_the_games_it_is_shown() {
        let mut rng = Rng::new(5);
        let brain = Brain::random(16, 1, [16, 8, 16, 8], &mut rng).pooling(0.1, &mut rng);
        let records = games(&brain, 6, 0.0);
        let mut pupil = Pupil::new(brain);
        let teach = |k: usize| {
            let r = &records[k % 6];
            lesson(r, 1 + k % 19, r.targets(1.0)[k % 19])
        };
        let first = pupil.step(114, 2, 1e-3, &teach);
        let mut last = first;
        for _ in 0..150 {
            last = pupil.step(114, 2, 1e-3, &teach);
        }
        assert!(
            last.0 < 0.2 * first.0 && last.1 < 0.3 * first.1,
            "{first:?} {last:?}"
        );
        // Saving keeps everything: the next step comes out the same.
        let mut again = Pupil::from_text(&pupil.to_text()).unwrap();
        let (a, b) = (
            pupil.step(114, 1, 1e-3, &teach),
            again.step(114, 1, 1e-3, &teach),
        );
        assert_eq!(a, b);
        assert_eq!(pupil.brain, again.brain);
        assert_eq!(pupil.average, again.average);
    }
}
