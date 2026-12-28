//! A bigger, faster evaluator than [`crate::conv`], trained by
//! [`crate::teach`] and played here.
//!
//! Like the others it predicts the points still to come after a move, from
//! what [`crate::sight`] sees. Every cell of the ground, and one around it,
//! starts as the sum of a learned vector for each channel set there, plus
//! one for the summary numbers, so what matters about a cell can depend on
//! the tiles to come. Residual blocks then let each cell look at its
//! neighbours: a 3x3 filter per component, then a mix of the components;
//! they may also see the mean and the maximum over all cells (`pool`), as
//! what a spot is worth depends on the others.
//! The mean and the maximum over the cells join the summary in a fully
//! connected head.
//!
//! A `quick` network that sees only the summary rates every move first, and
//! the full one judges its shortlist. With one tile left nothing is
//! predicted: what it will score is worked out.

#![allow(clippy::needless_range_loop)] // lanes and rows go side by side

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::thread;

use crate::board::{Board, Move};
use crate::learn::{left_after, FEATURES, SCALE};
use crate::rng::Rng;
use crate::sight::{half_turn, Scene, CHANNELS};

/// Numbers handled at once (an AVX register).
pub(crate) const LANE: usize = 8;
type Lane = [f32; LANE];
/// Cells are summed, then divided by this, for the mean's place in the head.
pub(crate) const CELLS: f32 = 100.0;

/// `a × b + c`, fused when the processor can (and the caller was compiled
/// for that: elsewhere a fused one is a slow library call).
#[inline(always)]
fn fma<const FUSED: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FUSED {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn lane(xs: &[f32], k: usize) -> &Lane {
    xs[k * LANE..(k + 1) * LANE].try_into().unwrap()
}

/// One cell of a block: filter its 3x3 neighbourhood (the top left
/// neighbour is at `at` in `x`, whose rows are `stride` long), mix the
/// components, add `b`, and write what survives ReLU to `to`. The filtered
/// values, which training needs, are left in `f`.
#[inline(always)]
pub(crate) fn cell<const F: bool, const K: usize>(
    block: &Block,
    b: &[f32],
    x: &[f32],
    at: usize,
    stride: usize,
    f: &mut [f32],
    to: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if F {
        // SAFETY: fused paths only run on processors with AVX2 and FMA, and
        // the function checks the lengths it reads.
        return unsafe { cell_avx2::<K>(block, b, x, at, stride, f, to) };
    }
    let c = K * LANE;
    f.fill(0.0);
    for d in 0..9 {
        let from = &x[at + d / 3 * stride + d % 3 * c..][..c];
        let by = &block.filter[d * c..(d + 1) * c];
        for n in 0..c {
            f[n] += from[n] * by[n];
        }
    }
    to.copy_from_slice(b);
    for (v, row) in f.iter().zip(block.mix.chunks_exact(c)) {
        for (t, m) in to.iter_mut().zip(row) {
            *t += v * m;
        }
    }
    to.iter_mut().for_each(|t| *t = t.max(0.0));
}

/// [`cell`], with the registers spelled out: left to itself the compiler
/// keeps the running sums in memory, several times slower.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn cell_avx2<const K: usize>(
    block: &Block,
    b: &[f32],
    x: &[f32],
    at: usize,
    stride: usize,
    f: &mut [f32],
    to: &mut [f32],
) {
    use std::arch::x86_64::*;
    let c = K * LANE;
    assert!(x.len() >= at + 2 * stride + 3 * c && to.len() == c && f.len() == c);
    assert!(block.filter.len() == 9 * c && block.mix.len() == c * c && b.len() == c);
    let (x, by) = (x.as_ptr().add(at), block.filter.as_ptr());
    for k in 0..K {
        let mut sum = _mm256_setzero_ps();
        for d in 0..9 {
            let from = _mm256_loadu_ps(x.add(d / 3 * stride + d % 3 * c + k * LANE));
            sum = _mm256_fmadd_ps(from, _mm256_loadu_ps(by.add(d * c + k * LANE)), sum);
        }
        _mm256_storeu_ps(f.as_mut_ptr().add(k * LANE), sum);
    }
    let mut out = [_mm256_setzero_ps(); K];
    for k in 0..K {
        out[k] = _mm256_loadu_ps(b.as_ptr().add(k * LANE));
    }
    let m = block.mix.as_ptr();
    let f = f.as_ptr();
    for i in 0..c {
        let v = _mm256_broadcast_ss(&*f.add(i));
        for k in 0..K {
            out[k] = _mm256_fmadd_ps(v, _mm256_loadu_ps(m.add(i * c + k * LANE)), out[k]);
        }
    }
    for k in 0..K {
        let kept = _mm256_max_ps(out[k], _mm256_setzero_ps());
        _mm256_storeu_ps(to.as_mut_ptr().add(k * LANE), kept);
    }
}

/// A fully connected layer, weights grouped by input.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Dense {
    pub(crate) inputs: usize,
    pub(crate) outputs: usize,
    pub(crate) w: Vec<f32>,
    pub(crate) b: Vec<f32>,
}

impl Dense {
    #[inline(always)]
    fn run<const FUSED: bool>(&self, x: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(&self.b);
        for (i, &x) in x.iter().enumerate() {
            if x != 0.0 {
                let row = &self.w[i * self.outputs..(i + 1) * self.outputs];
                for (o, w) in out.iter_mut().zip(row) {
                    *o = fma::<FUSED>(x, *w, *o);
                }
            }
        }
    }
}

/// Fully connected layers with ReLU between them and one output.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Mlp(pub(crate) Vec<Dense>);

impl Mlp {
    #[inline(always)]
    fn run<const FUSED: bool>(&self, x: &[f32], a: &mut Vec<f32>, b: &mut Vec<f32>) -> f32 {
        self.0[0].run::<FUSED>(x, a);
        for l in &self.0[1..] {
            a.iter_mut().for_each(|x| *x = x.max(0.0));
            l.run::<FUSED>(a, b);
            std::mem::swap(a, b);
        }
        a[0]
    }
}

/// A residual block: `x += relu(mix × filter(x) + b)`, or with `pool`
/// `x += relu(mix × filter(x) + b + pool × (mean of x, maximum of x))`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Block {
    /// 9 × width: the 3x3 filters, neighbour by neighbour.
    pub(crate) filter: Vec<f32>,
    /// width × width, grouped by input.
    pub(crate) mix: Vec<f32>,
    pub(crate) b: Vec<f32>,
    /// 2 width × width, grouped by input; or empty.
    pub(crate) pool: Vec<f32>,
}

impl Block {
    /// What the block adds to every cell alike, given [`pooled`] cells.
    #[inline(always)]
    pub(crate) fn bias<const F: bool>(&self, pooled: &[f32], to: &mut Vec<f32>) {
        to.clear();
        to.extend_from_slice(&self.b);
        for (&p, row) in pooled.iter().zip(self.pool.chunks_exact(self.b.len())) {
            if p != 0.0 {
                for (t, r) in to.iter_mut().zip(row) {
                    *t = fma::<F>(p, *r, *t);
                }
            }
        }
    }
}

/// Add to `out` the sum over the `h` × `w` cells of `x` (with a border, `c`
/// numbers a cell) divided by [`CELLS`], and then their maximum.
#[inline(always)]
pub(crate) fn pooled(x: &[f32], h: usize, w: usize, c: usize, out: &mut Vec<f32>) {
    let (from, stride) = (out.len(), (w + 2) * c);
    out.resize(from + 2 * c, 0.0);
    let (sum, max) = out[from..].split_at_mut(c);
    for r in 0..h {
        for cell in x[(r + 1) * stride + c..][..w * c].chunks_exact(c) {
            for n in 0..c {
                sum[n] += cell[n];
                max[n] = max[n].max(cell[n]);
            }
        }
    }
    sum.iter_mut().for_each(|s| *s /= CELLS);
}

#[derive(Clone, Debug, PartialEq)]
pub struct Brain {
    /// Numbers per cell, a multiple of 8.
    pub(crate) width: usize,
    /// CHANNELS × width.
    pub(crate) embed: Vec<f32>,
    /// width.
    pub(crate) base: Vec<f32>,
    /// FEATURES × width: the summary's part in every cell.
    pub(crate) global: Vec<f32>,
    pub(crate) blocks: Vec<Block>,
    pub(crate) head: Mlp,
    pub(crate) quick: Mlp,
}

/// Working space, kept between evaluations.
#[derive(Default)]
pub struct Buffers {
    x: Vec<f32>,
    z: Vec<f32>,
    f: Vec<f32>,
    head: Vec<f32>,
    a: Vec<f32>,
    pub(crate) b: Vec<f32>,
}

impl Brain {
    /// The predicted points still to come after the position `scene`, whose
    /// summary is `summary`.
    pub fn value(&self, scene: &Scene, summary: &[f32; FEATURES], buf: &mut Buffers) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the processor has the features.
            return SCALE * unsafe { self.forward_avx2(scene, summary, buf) };
        }
        SCALE * self.forward::<false>(scene, summary, buf)
    }

    /// The quick network's prediction, from the summary alone.
    pub fn quick(&self, summary: &[f32; FEATURES], buf: &mut Buffers) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the processor has the features.
            return SCALE * unsafe { self.quick_avx2(summary, buf) };
        }
        SCALE * self.quick.run::<false>(summary, &mut buf.a, &mut buf.b)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn quick_avx2(&self, summary: &[f32; FEATURES], buf: &mut Buffers) -> f32 {
        self.quick.run::<true>(summary, &mut buf.a, &mut buf.b)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_avx2(&self, s: &Scene, summary: &[f32; FEATURES], buf: &mut Buffers) -> f32 {
        self.forward::<true>(s, summary, buf)
    }

    #[inline(always)]
    fn forward<const F: bool>(&self, s: &Scene, sum: &[f32; FEATURES], buf: &mut Buffers) -> f32 {
        match self.width / LANE {
            2 => self.cells::<F, 2>(s, sum, buf),
            3 => self.cells::<F, 3>(s, sum, buf),
            4 => self.cells::<F, 4>(s, sum, buf),
            6 => self.cells::<F, 6>(s, sum, buf),
            8 => self.cells::<F, 8>(s, sum, buf),
            _ => unreachable!("widths are checked when loading"),
        }
        self.head.run::<F>(&buf.head, &mut buf.a, &mut buf.b)
    }

    /// Everything up to the head's input, `K` lanes a cell.
    #[inline(always)]
    fn cells<const F: bool, const K: usize>(
        &self,
        scene: &Scene,
        summary: &[f32; FEATURES],
        buf: &mut Buffers,
    ) {
        let c = K * LANE;
        let Buffers {
            x,
            z,
            f,
            head,
            a,
            b,
            ..
        } = buf;
        let (h, w) = self.start::<F, K>(scene, summary, x);
        let stride = (w + 2) * c;
        f.clear();
        f.resize(c, 0.0);
        z.clear();
        z.resize(h * w * c, 0.0);
        for block in &self.blocks {
            a.clear();
            if !block.pool.is_empty() {
                pooled(x, h, w, c, a);
            }
            block.bias::<F>(a, b);
            // Every cell's output is worked out before any is added.
            for (k, to) in z.chunks_exact_mut(c).enumerate() {
                cell::<F, K>(block, b, x, k / w * stride + k % w * c, stride, f, to);
            }
            for r in 0..h {
                let to = &mut x[(r + 1) * stride + c..][..w * c];
                for (x, d) in to.iter_mut().zip(&z[r * w * c..(r + 1) * w * c]) {
                    *x += d;
                }
            }
        }
        head.clear();
        head.extend_from_slice(summary);
        pooled(x, h, w, c, head);
    }

    /// What every cell starts as, in rows of the frame's columns with a
    /// border of zeros all around; returns the frame's rows and columns.
    #[inline(always)]
    pub(crate) fn start<const F: bool, const K: usize>(
        &self,
        scene: &Scene,
        summary: &[f32; FEATURES],
        x: &mut Vec<f32>,
    ) -> (usize, usize) {
        let c = K * LANE;
        let (top, h, edge, w) = scene.frame();
        let stride = (w + 2) * c;
        let size = (h + 2) * stride;
        x.clear();
        x.resize(size, 0.0);
        let mut base = [[0.0f32; LANE]; K];
        for k in 0..K {
            base[k] = *lane(&self.base, k);
        }
        for (i, &s) in summary.iter().enumerate() {
            if s != 0.0 {
                let row = &self.global[i * c..(i + 1) * c];
                for k in 0..K {
                    let r = lane(row, k);
                    for n in 0..LANE {
                        base[k][n] = fma::<F>(s, r[n], base[k][n]);
                    }
                }
            }
        }
        for r in 0..h {
            for cell in x[(r + 1) * stride + c..][..w * c].chunks_exact_mut(c) {
                for k in 0..K {
                    cell[k * LANE..(k + 1) * LANE].copy_from_slice(&base[k]);
                }
            }
        }
        for ch in (0..CHANNELS).filter(|&ch| scene.has(ch)) {
            let e = &self.embed[ch * c..(ch + 1) * c];
            let rows = &scene.channel(ch)[top..top + h];
            for (r, &bits) in rows.iter().enumerate() {
                let mut bits = bits >> edge;
                while bits != 0 {
                    let j = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let at = (r + 1) * stride + (j + 1) * c;
                    for (x, e) in x[at..at + c].iter_mut().zip(e) {
                        *x += e;
                    }
                }
            }
        }
        x.iter_mut().for_each(|x| *x = x.max(0.0));
        (h, w)
    }

    /// Weights as `Brain::to_text` writes them: a `brain` line with the width,
    /// the number of blocks, the hidden sizes of the head and the quick
    /// network, and `pool` if the blocks have one, then one line per group of
    /// weights.
    pub fn from_text(text: &str) -> Option<Brain> {
        let mut lines = text.lines();
        let mut first = lines.next()?.split_whitespace();
        if first.next()? != "brain" {
            return None;
        }
        let mut words: Vec<&str> = first.collect();
        let pool = words.last() == Some(&"pool");
        words.truncate(words.len() - pool as usize);
        let n: Vec<usize> = words
            .iter()
            .map(|s| s.parse().ok())
            .collect::<Option<_>>()?;
        let &[width, blocks, h1, h2, q1, q2] = &n[..] else {
            return None;
        };
        if ![16, 24, 32, 48, 64].contains(&width) {
            return None;
        }
        let mut next = |len: usize| -> Option<Vec<f32>> {
            let xs: Vec<f32> = lines
                .next()?
                .split_whitespace()
                .map(|s| s.parse().ok())
                .collect::<Option<_>>()?;
            (xs.len() == len).then_some(xs)
        };
        let embed = next(CHANNELS * width)?;
        let base = next(width)?;
        let global = next(FEATURES * width)?;
        let blocks = (0..blocks)
            .map(|_| {
                Some(Block {
                    filter: next(9 * width)?,
                    mix: next(width * width)?,
                    b: next(width)?,
                    pool: match pool {
                        true => next(2 * width * width)?,
                        false => Vec::new(),
                    },
                })
            })
            .collect::<Option<_>>()?;
        let mut mlp = |sizes: &[usize]| -> Option<Mlp> {
            sizes
                .windows(2)
                .map(|s| {
                    Some(Dense {
                        inputs: s[0],
                        outputs: s[1],
                        w: next(s[0] * s[1])?,
                        b: next(s[1])?,
                    })
                })
                .collect::<Option<_>>()
                .map(Mlp)
        };
        let head = mlp(&[FEATURES + 2 * width, h1, h2, 1])?;
        let quick = mlp(&[FEATURES, q1, q2, 1])?;
        Some(Brain {
            width,
            embed,
            base,
            global,
            blocks,
            head,
            quick,
        })
    }

    /// Random weights, for tests and timing.
    pub fn random(width: usize, blocks: usize, hidden: [usize; 4], rng: &mut Rng) -> Brain {
        let mut some = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| scale * crate::learn::normal(rng)).collect()
        };
        let embed = some(CHANNELS * width, 0.3);
        let base = some(width, 0.1);
        let global = some(FEATURES * width, 0.1);
        let blocks = (0..blocks)
            .map(|_| Block {
                filter: some(9 * width, 0.3),
                mix: some(width * width, (1.0 / width as f32).sqrt()),
                b: some(width, 0.1),
                pool: Vec::new(),
            })
            .collect();
        let mut mlp = |sizes: &[usize]| {
            Mlp(sizes
                .windows(2)
                .map(|s| Dense {
                    inputs: s[0],
                    outputs: s[1],
                    w: some(s[0] * s[1], (1.0 / s[0] as f32).sqrt()),
                    b: some(s[1], 0.1),
                })
                .collect())
        };
        let head = mlp(&[FEATURES + 2 * width, hidden[0], hidden[1], 1]);
        let quick = mlp(&[FEATURES, hidden[2], hidden[3], 1]);
        Brain {
            width,
            embed,
            base,
            global,
            blocks,
            head,
            quick,
        }
    }
}

impl Brain {
    /// The same, with blocks that see all cells pooled too: random weights of
    /// about `scale` for that.
    pub fn pooling(mut self, scale: f32, rng: &mut Rng) -> Brain {
        for b in &mut self.blocks {
            let n = 2 * self.width * self.width;
            b.pool = (0..n).map(|_| scale * crate::learn::normal(rng)).collect();
        }
        self
    }
}

/// Moves the quick network passes on, unless told otherwise.
pub const SHORTLIST: usize = 12;

/// How a move is chosen with a [`Brain`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Search {
    /// Moves the quick network passes on to the full one (0: the quick
    /// network decides alone).
    pub keep: usize,
    /// Moves judged by looking one tile ahead (0: don't look ahead).
    pub top: usize,
    /// Draws of the next tile to average over (0: every one that can come).
    pub samples: usize,
    /// Replies to each of those judged by looking a second tile ahead (0:
    /// don't).
    pub top2: usize,
    /// Draws of the second tile to average over (0: every one).
    pub samples2: usize,
    /// Replies to each of those judged by looking a third tile ahead (0:
    /// don't).
    pub top3: usize,
    /// Moves the quick network passes on when choosing a reply (0: `keep`).
    pub keep2: usize,
    /// Don't look ahead from moves the network puts more than this many
    /// points behind the best (0: do).
    pub cut: f32,
    /// With this many tiles to come or fewer, look on to the end of the
    /// game, at every order they can come in and the best `top2` replies
    /// (0: [`REPLIES`]) to each.
    pub finish: usize,
    /// Look a second tile ahead only after moves that looking one ahead puts
    /// within this many points of the best (0: after all `top` of them), and
    /// a third only after those that looking two ahead does.
    pub margin: f32,
    /// Threads to look ahead on, for one decision at a time (0 or 1: only
    /// the caller's). The moves chosen are the same, except by chance when
    /// tiles are drawn (`samples2`).
    pub threads: usize,
}

/// Replies looked into on the way to the end of a game.
const REPLIES: usize = 3;

impl Default for Search {
    fn default() -> Self {
        Search {
            keep: SHORTLIST,
            top: 0,
            samples: 0,
            top2: 0,
            samples2: 0,
            top3: 0,
            keep2: 0,
            cut: 0.0,
            finish: 0,
            margin: 0.0,
            threads: 0,
        }
    }
}

impl Search {
    /// How the best reply to a move is chosen, to judge the move; `ending`
    /// when that is by looking on to the end of the game.
    fn reply(self, ending: bool) -> Search {
        let keep = if self.keep2 == 0 {
            self.keep
        } else {
            self.keep2
        };
        let how = Search {
            keep,
            threads: 0,
            ..self
        };
        if ending {
            let top = if self.top2 == 0 { REPLIES } else { self.top2 };
            Search {
                top,
                top2: top,
                ..how
            }
        } else {
            Search {
                top: self.top2,
                samples: self.samples2,
                top2: self.top3,
                samples2: 0,
                top3: 0,
                finish: 0,
                ..how
            }
        }
    }

    /// The same without the furthest look ahead, if it is more than one.
    fn shallower(self) -> Option<Search> {
        if self.top3 > 0 {
            Some(Search { top3: 0, ..self })
        } else if self.top2 > 0 {
            Some(Search { top2: 0, ..self })
        } else {
            None
        }
    }
}

/// A brain at work: the network, and working space.
pub struct Thinker<'a> {
    brain: &'a Brain,
    buf: Buffers,
}

/// A move and its worth: points now plus the points expected later.
pub type Rated = (Move, f32);

impl<'a> Thinker<'a> {
    pub fn new(brain: &'a Brain) -> Thinker<'a> {
        Thinker {
            brain,
            buf: Buffers::default(),
        }
    }

    /// The best `keep` moves for `value` ([`SHORTLIST`] of them, by the
    /// quick network alone, when 0), best first, with their worth; `left`
    /// counts the tiles to come after it.
    pub fn rate(&mut self, board: &Board, value: u8, left: &[u8; 10], keep: usize) -> Vec<Rated> {
        let mut moves = board.find_valid_moves(value);
        if half_turn(value) {
            moves.retain(|m| m.rot < 2);
        }
        let now = |m: &Move| value as f32 * m.layer as f32;
        let to_come: u8 = left.iter().sum();
        if to_come == 0 {
            let best = moves.iter().max_by_key(|m| m.layer).expect("a legal move");
            return vec![(*best, now(best))];
        }
        let before = Scene::new(board, left);
        let mut scene = before.clone();
        let mut last = None;
        let only = (to_come == 1).then(|| left.iter().position(|&c| c > 0).unwrap() as u8);
        let mut rated: Vec<Rated> = moves
            .iter()
            .map(|&m| {
                scene.after(&before, last, value, m);
                last = Some(m.layer);
                let later = match only {
                    Some(u) => u as f32 * scene.highest(u) as f32,
                    None => self.brain.quick(&scene.summary(), &mut self.buf),
                };
                (m, now(&m) + later)
            })
            .collect();
        rated.sort_by(|a, b| b.1.total_cmp(&a.1));
        rated.truncate(if keep == 0 { SHORTLIST } else { keep });
        if only.is_none() && keep > 0 {
            for (m, worth) in rated.iter_mut() {
                scene.after(&before, last, value, *m);
                last = Some(m.layer);
                *worth = now(m) + self.brain.value(&scene, &scene.summary(), &mut self.buf);
            }
            rated.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        rated
    }

    /// The moves worth considering, best first, with their worth, judged as
    /// `search` says; with a margin, only those within it.
    pub fn consider(
        &mut self,
        board: &mut Board,
        value: u8,
        search: Search,
        rng: &mut Rng,
    ) -> Vec<Rated> {
        self.think(board, value, search, rng, false)
    }

    /// The same; for the `reply` to a move, its worth counts even if there
    /// is only one worth considering.
    fn think(
        &mut self,
        board: &mut Board,
        value: u8,
        search: Search,
        rng: &mut Rng,
        reply: bool,
    ) -> Vec<Rated> {
        let left = left_after(board, value);
        let to_come: u8 = left.iter().sum();
        let ending = to_come as usize <= search.finish;
        let mut rated = match search.shallower() {
            Some(first) if search.margin > 0.0 && !ending => {
                let mut rated = self.think(board, value, first, rng, reply);
                let enough = rated[0].1 - search.margin;
                rated.retain(|r| r.1 >= enough);
                rated
            }
            _ => {
                let mut rated = self.rate(board, value, &left, search.keep);
                if search.cut > 0.0 && to_come > 1 {
                    let enough = rated[0].1 - search.cut;
                    rated.retain(|r| r.1 >= enough);
                }
                rated
            }
        };
        let top = if ending && search.top == 0 {
            REPLIES
        } else {
            search.top
        };
        // With one tile or none to come, the worths are already exact.
        if top == 0 || to_come < 2 {
            return rated;
        }
        // Nothing to choose between, if that's all there is to it.
        if rated.len() == 1 && !reply {
            return rated;
        }
        rated.truncate(top);
        // The next tiles to average over, the same for every move.
        let mut weights = [0.0f32; 10];
        if ending || search.samples == 0 || search.samples >= to_come as usize {
            for v in 0..10 {
                weights[v] = left[v] as f32 / to_come as f32;
            }
        } else {
            let mut bag: Vec<u8> = (0..10u8)
                .flat_map(|v| std::iter::repeat_n(v, left[v as usize] as usize))
                .collect();
            for k in 0..search.samples {
                let j = k + rng.below(bag.len() - k);
                bag.swap(k, j);
                weights[bag[k] as usize] += 1.0 / search.samples as f32;
            }
        }
        if search.threads > 1 {
            let next: Vec<u8> = (0..10u8).filter(|&u| weights[u as usize] > 0.0).collect();
            let jobs = rated.len() * next.len();
            let (turn, seed) = (AtomicUsize::new(0), rng.next_u64());
            let worths: Vec<AtomicU32> = (0..jobs).map(|_| AtomicU32::new(0)).collect();
            let (from, moves) = (&*board, &rated);
            thread::scope(|s| {
                for _ in 0..search.threads.min(jobs) {
                    s.spawn(|| {
                        let mut thinker = Thinker::new(self.brain);
                        loop {
                            let k = turn.fetch_add(1, Relaxed);
                            if k >= jobs {
                                break;
                            }
                            let mut board = from.clone();
                            let mut rng = Rng::new(seed ^ k as u64);
                            let m = moves[k / next.len()].0;
                            let u = next[k % next.len()];
                            let best = thinker.reply(&mut board, value, m, u, search, &mut rng);
                            worths[k].store(best.to_bits(), Relaxed);
                        }
                    });
                }
            });
            for ((m, worth), of) in rated.iter_mut().zip(worths.chunks(next.len())) {
                let later: f32 = next.iter().zip(of).fold(0.0, |sum, (&u, w)| {
                    sum + weights[u as usize] * f32::from_bits(w.load(Relaxed))
                });
                *worth = value as f32 * m.layer as f32 + later;
            }
            rated.sort_by(|a, b| b.1.total_cmp(&a.1));
            return rated;
        }
        for (m, worth) in rated.iter_mut() {
            let mut later = 0.0;
            for u in (0..10u8).filter(|&u| weights[u as usize] > 0.0) {
                later += weights[u as usize] * self.reply(board, value, *m, u, search, rng);
            }
            *worth = value as f32 * m.layer as f32 + later;
        }
        rated.sort_by(|a, b| b.1.total_cmp(&a.1));
        rated
    }

    /// The points expected after putting `value` at `mv` if `next` is the
    /// tile after it: the worth of the best reply, chosen as `search` says.
    /// Averaged over the tiles that can be next, it judges the move, so this
    /// is what looking ahead comes down to, in parts that can be shared out.
    pub fn reply(
        &mut self,
        board: &mut Board,
        value: u8,
        mv: Move,
        next: u8,
        search: Search,
        rng: &mut Rng,
    ) -> f32 {
        let to_come: u8 = left_after(board, value).iter().sum();
        let how = search.reply(to_come as usize <= search.finish);
        board.place(value, mv).expect("a legal move");
        let best = self.think(board, next, how, rng, true)[0].1;
        board.undo();
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::shuffled_tiles;

    fn brain(rng: &mut Rng) -> Brain {
        Brain::random(16, 2, [16, 8, 16, 8], rng)
    }

    #[test]
    fn the_fused_and_plain_paths_agree() {
        let mut rng = Rng::new(1);
        let net = brain(&mut rng);
        let mut board = Board::new();
        let mut buf = Buffers::default();
        for v in shuffled_tiles(&mut rng) {
            let moves = board.find_valid_moves(v);
            let mv = *rng.choose(&moves);
            board.place(v, mv).unwrap();
            let s = Scene::new(&board, &[1; 10]);
            let a = net.value(&s, &s.summary(), &mut buf);
            let b = SCALE * net.forward::<false>(&s, &s.summary(), &mut buf);
            assert!((a - b).abs() < 1e-2 * a.abs().max(1.0), "{a} {b}");
        }
    }

    #[test]
    fn plays_legal_moves_and_finishes_exactly() {
        let mut rng = Rng::new(2);
        let net = brain(&mut rng);
        let mut thinker = Thinker::new(&net);
        for search in [
            Search {
                keep: 0,
                top: 0,
                ..Search::default()
            },
            Search {
                keep: 4,
                top: 2,
                samples: 2,
                ..Search::default()
            },
            Search {
                keep: 4,
                top: 2,
                samples: 2,
                top2: 2,
                samples2: 1,
                finish: 3,
                margin: 1.0,
                threads: 2,
                ..Search::default()
            },
            Search {
                keep: 4,
                keep2: 3,
                top: 3,
                samples: 2,
                top2: 2,
                samples2: 1,
                top3: 1,
                cut: 5.0,
                margin: 5.0,
                ..Search::default()
            },
        ] {
            let mut board = Board::new();
            for (t, v) in shuffled_tiles(&mut rng).into_iter().enumerate() {
                let rated = thinker.consider(&mut board, v, search, &mut rng);
                assert_eq!(board.pieces().len(), t);
                assert!(rated.windows(2).all(|w| w[0].1 >= w[1].1));
                assert!(board.is_valid_move(v, rated[0].0));
                if t == 18 {
                    // The last tile's points are known: no move does better.
                    let left = left_after(&board, v);
                    let u = left.iter().position(|&c| c == 1).unwrap() as u8;
                    let best = board
                        .find_valid_moves(v)
                        .into_iter()
                        .map(|m| {
                            board.place(v, m).unwrap();
                            let top = board.find_valid_moves(u).iter().map(|m| m.layer).max();
                            board.undo();
                            v as usize * m.layer + u as usize * top.unwrap()
                        })
                        .max();
                    assert_eq!(rated[0].1, best.unwrap() as f32);
                }
                board.place(v, rated[0].0).unwrap();
            }
        }
    }

    #[test]
    fn looking_further_ahead_averages_the_best_replies() {
        let mut rng = Rng::new(3);
        let net = brain(&mut rng);
        let mut thinker = Thinker::new(&net);
        let one = Search {
            keep: 4,
            top: 2,
            ..Search::default()
        };
        let two = Search { top2: 2, ..one };
        let three = Search { top3: 2, ..two };
        let mut board = Board::new();
        for (t, v) in shuffled_tiles(&mut rng).into_iter().enumerate() {
            let left = left_after(&board, v);
            let to_come = left.iter().sum::<u8>();
            // Three tiles ahead now and then, as it takes long.
            let (whole, one) = if t % 6 == 5 { (three, two) } else { (two, one) };
            let rated = thinker.consider(&mut board, v, whole, &mut rng);
            // An only move, as on the first turn, isn't looked into.
            if to_come >= 2 && rated.len() > 1 {
                for &(m, worth) in &rated {
                    let mut expected = v as f32 * m.layer as f32;
                    board.place(v, m).unwrap();
                    for u in (0..10u8).filter(|&u| left[u as usize] > 0) {
                        let best = thinker.consider(&mut board, u, one, &mut rng)[0].1;
                        expected += best * left[u as usize] as f32 / to_come as f32;
                    }
                    board.undo();
                    assert!((worth - expected).abs() < 1e-2, "{worth} {expected}");
                }
            }
            board.place(v, rated[0].0).unwrap();
        }
    }

    #[test]
    fn finishing_plays_the_last_tiles_perfectly() {
        let mut rng = Rng::new(4);
        let net = brain(&mut rng);
        let mut thinker = Thinker::new(&net);
        // Every move and reply, so nothing depends on the network.
        let all = Search {
            keep: 10_000,
            top: 10_000,
            top2: 10_000,
            finish: 2,
            ..Search::default()
        };
        let deal = shuffled_tiles(&mut rng);
        let mut board = Board::new();
        for &v in &deal[..17] {
            let mv = thinker.rate(&board, v, &left_after(&board, v), 4)[0].0;
            board.place(v, mv).unwrap();
        }
        let points = |v: u8, m: &Move| v as usize * m.layer;
        // The most the tiles in this order can still score.
        fn most(board: &mut Board, tiles: &[u8]) -> usize {
            let Some((&v, rest)) = tiles.split_first() else {
                return 0;
            };
            let moves = board.find_valid_moves(v);
            if rest.is_empty() {
                return v as usize * moves.iter().map(|m| m.layer).max().unwrap();
            }
            let mut best = 0;
            for m in moves {
                board.place(v, m).unwrap();
                best = best.max(v as usize * m.layer + most(board, rest));
                board.undo();
            }
            best
        }
        let (v, a, b) = (deal[17], deal[18], deal[19]);
        let rated = thinker.consider(&mut board, v, all, &mut rng);
        for (m, worth) in rated.iter().step_by(rated.len().div_ceil(12)) {
            board.place(v, *m).unwrap();
            let twice = most(&mut board, &[a, b]) + most(&mut board, &[b, a]);
            board.undo();
            let expected = points(v, m) as f32 + twice as f32 / 2.0;
            assert!((worth - expected).abs() < 1e-3, "{worth} {expected}");
        }
        // Further from the end, it finishes from every reply.
        let some = Search {
            top: 2,
            top2: 2,
            finish: 4,
            ..Search::default()
        };
        board.undo();
        board.undo();
        let v = deal[15];
        let left = left_after(&board, v);
        for (m, worth) in thinker.consider(&mut board, v, some, &mut rng) {
            let mut expected = points(v, &m) as f32;
            board.place(v, m).unwrap();
            for u in (0..10u8).filter(|&u| left[u as usize] > 0) {
                let best = thinker.consider(&mut board, u, some, &mut rng)[0].1;
                expected += best * left[u as usize] as f32 / 4.0;
            }
            board.undo();
            assert!((worth - expected).abs() < 1e-3, "{worth} {expected}");
        }
    }

    #[test]
    fn a_cut_leaves_out_moves_the_network_rates_low() {
        let mut rng = Rng::new(7);
        let net = brain(&mut rng);
        let mut thinker = Thinker::new(&net);
        let all = Search {
            keep: 6,
            top: 4,
            ..Search::default()
        };
        let cut = Search { cut: 1.0, ..all };
        let mut board = Board::new();
        let mut fewer = 0;
        // The last two tiles' worths are exact: nothing is looked into.
        for &v in &shuffled_tiles(&mut rng)[..18] {
            let rated = thinker.rate(&board, v, &left_after(&board, v), 6);
            let every = thinker.consider(&mut board, v, all, &mut rng);
            let some = thinker.consider(&mut board, v, cut, &mut rng);
            let near = rated.iter().filter(|r| r.1 >= rated[0].1 - 1.0);
            let near: Vec<Move> = near.take(4).map(|r| r.0).collect();
            assert_eq!(some.len(), near.len());
            assert!(some.iter().all(|r| near.contains(&r.0)));
            fewer += (some.len() < every.len()) as usize;
            board.place(v, every[0].0).unwrap();
        }
        assert!(fewer > 0);
    }

    #[test]
    fn a_margin_leaves_out_moves_far_from_the_best() {
        let mut rng = Rng::new(6);
        let net = brain(&mut rng);
        let mut thinker = Thinker::new(&net);
        let one = Search {
            keep: 6,
            top: 4,
            ..Search::default()
        };
        let two = Search { top2: 2, ..one };
        let mut board = Board::new();
        let mut fewer = 0;
        for v in shuffled_tiles(&mut rng) {
            let first = thinker.consider(&mut board, v, one, &mut rng);
            let every = thinker.consider(&mut board, v, two, &mut rng);
            for margin in [0.5, 1e9] {
                let some = Search { margin, ..two };
                let some = thinker.consider(&mut board, v, some, &mut rng);
                // The close ones, each with the worth it always gets.
                let close = |m: &Move| {
                    let worth = first.iter().find(|r| r.0 == *m).unwrap().1;
                    worth >= first[0].1 - margin
                };
                let mut expected = every.clone();
                expected.retain(|r| close(&r.0));
                fewer += (expected.len() < every.len()) as usize;
                if expected.len() > 1 {
                    assert_eq!(some, expected);
                } else {
                    assert_eq!(some[0].0, expected[0].0);
                }
            }
            board.place(v, every[0].0).unwrap();
        }
        assert!(fewer > 0);
    }

    #[test]
    fn threads_find_the_same_moves() {
        let mut rng = Rng::new(8);
        let net = brain(&mut rng);
        let mut thinker = Thinker::new(&net);
        let alone = Search {
            keep: 4,
            top: 3,
            top2: 2,
            finish: 3,
            margin: 2.0,
            ..Search::default()
        };
        let mut board = Board::new();
        for v in shuffled_tiles(&mut rng) {
            let rated = thinker.consider(&mut board, v, alone, &mut rng);
            let shared = Search {
                threads: 3,
                ..alone
            };
            let before = board.clone();
            assert_eq!(thinker.consider(&mut board, v, shared, &mut rng), rated);
            assert_eq!(board.pieces(), before.pieces());
            board.place(v, rated[0].0).unwrap();
        }
    }
}
