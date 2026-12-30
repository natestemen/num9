//! Simple ideas about what makes a good spot, to try alone, together or as a
//! committee.
//!
//! Each idea is one number per move, larger for what the idea likes, and a
//! move is worth its points plus a weight times each idea's number. So an
//! idea can be tried by itself, any mix of them is a strategy, and weights
//! can be tuned (`bin/tune`). A spec names the ideas it wants:
//! `ideas:patience=4,edges=0.3`.
//!
//! Ideas about building for later fade as the tiles run out: they count in
//! proportion to the tiles still to come.
//!
//! `mix` is `ideas` with the best weights found, all of which can be set as
//! for `ideas`: `mix:top=8`.
//!
//! `early_edges=0.3` adds weight at the start of the game, falling to none
//! at the end, and `ground_edges=0.3` for spots on the ground.
//!
//! `file=PATH` takes weights from a file. It may also hold values for small
//! shapes and for the spots of the tiles to come ([`crate::shapes`]), which
//! count besides the ideas. Settings after it change its weights.
//!
//! With `vote=1` the ideas don't add up numbers but vote: each ranks the
//! moves, and its weight is how many votes it has. With `top=K` the best K
//! moves are judged by the best replies to every tile that can come next.

use std::sync::Arc;

use crate::board::{Board, Move};
use crate::learn::left_after;
use crate::piece::shape;
use crate::shapes::{Shapes, Spots};
use crate::sight::{Scene, LEVELS, SIDE};

/// The ideas, by the names a spec uses.
pub const NAMES: [&str; COUNT] = [
    "patience", "edges", "seams", "land", "strand", "next", "choice", "hopes", "compact", "square",
    "dents", "centre", "span", "calm", "pads", "terrace", "chairs", "round", "corners", "tidy",
    "nooks", "whole", "flex", "levels", "pack", "spare",
];
pub const COUNT: usize = 26;

/// High spots are for high tiles: a spot on level L costs L while many tiles
/// are to come and nothing at the end. With weight c only tiles worth more
/// than c want to go up at first, and by the end all do.
const PATIENCE: usize = 0;
/// Touch as many edges on the level as possible.
const EDGES: usize = 1;
/// A raised tile must rest on two others, so what the next level needs is
/// open seams between tiles: count those made less those covered, each
/// times the level it serves.
const SEAMS: usize = 2;
/// Cells where a tile to come could rest: those gained less those used up,
/// each times its level.
const LAND: usize = 3;
/// Avoid cutting off cells that a tile could have rested on.
const STRAND: usize = 4;
/// What the next tile would score, on average, going as high as it can.
const NEXT: usize = 5;
/// How many spots there are to pick from on each tile's best level.
const CHOICE: usize = 6;
/// What the tiles to come would score if each, from the highest down, took
/// room on the highest level that has some ([`crate::matching`], faster).
const HOPES: usize = 7;
/// Keep the level's bounding box small.
const COMPACT: usize = 8;
/// Keep the level as wide as it is long.
const SQUARE: usize = 9;
/// Avoid empty cells with neighbours on three sides or more.
const DENTS: usize = 10;
/// Build over the middle of the ground.
const CENTRE: usize = 11;
/// Rest on many tiles, like a brick over several others.
const SPAN: usize = 12;
/// Don't depend on luck: how little the level the next tile could reach
/// varies with which tile it is.
const CALM: usize = 13;
/// What the 7s, 8s and 9s to come would score if each had its own spot,
/// highest first, none overlapping ([`crate::ready`], faster).
const PADS: usize = 14;
/// Each level about two thirds of the one below: neither wasted ground nor
/// a level too full to add to.
const TERRACE: usize = 15;
/// Don't take a bigger tile's chair: for each bigger tile to come, the
/// levels it could have reached before this move and can't after.
const CHAIRS: usize = 16;
/// Keep the level round: a short outline for its area.
const ROUND: usize = 17;
/// Straight edges: few corners in the level's outline.
const CORNERS: usize = 18;
/// Leave what is still open of the level below in a tidy piece: a short
/// outline for it...
const TIDY: usize = 19;
/// ... and few corners.
const NOOKS: usize = 20;
/// Keep one large open area on each level rather than scraps: the cells of
/// the largest, gained less lost, each times the level it serves.
const WHOLE: usize = 21;
/// How many spots the next tile could take at once on its best level.
const FLEX: usize = 22;
/// Spots for the tiles to come on every level, not just the best.
const EVERY: usize = 23;
/// What all tiles to come would score if each had its own spot, highest
/// first, none overlapping: `pads` for all of them.
const PACK: usize = 24;
/// Have another spot ready: what the next tile would score if the first
/// spot it could take were gone.
const SPARE: usize = 25;

/// Ideas about the position a move leads to rather than about the move:
/// looking ahead, only the last position's count.
const OF_POSITION: [usize; 9] = [NEXT, CHOICE, HOPES, CALM, PADS, FLEX, EVERY, PACK, SPARE];

/// Ideas that take long to work out: see [`Ideas::keep`].
const SLOW: [usize; 4] = [FLEX, PACK, PADS, SPARE];

#[derive(Clone, Debug, PartialEq)]
pub struct Ideas {
    /// What a point scored now counts.
    pub points: f64,
    /// The weight of each idea, in the order of [`NAMES`].
    pub weights: [f64; COUNT],
    /// More weight at the start of the game, falling to none at the end:
    /// `early_edges=0.3` in a spec.
    pub early: [f64; COUNT],
    /// More weight for spots on the ground: `ground_edges=0.3`.
    pub ground: [f64; COUNT],
    /// Rank the moves by votes instead of adding up.
    pub vote: bool,
    /// Moves to look one tile ahead from (0: none).
    pub top: usize,
    /// If any slow idea is wanted, only this many moves, the best without
    /// those, are judged by it (0: all).
    pub keep: usize,
    /// Values of the shapes a move makes and of the spots it leaves (see
    /// [`crate::shapes`]), and the file they came from.
    pub shapes: Option<(String, Arc<(Shapes, Spots)>)>,
}

impl Default for Ideas {
    /// No ideas: as many points as possible now.
    fn default() -> Self {
        Ideas {
            points: 1.0,
            weights: [0.0; COUNT],
            early: [0.0; COUNT],
            ground: [0.0; COUNT],
            vote: false,
            top: 0,
            keep: 24,
            shapes: None,
        }
    }
}

fn ones(rows: impl Iterator<Item = u32>) -> f64 {
    rows.map(|x| x.count_ones()).sum::<u32>() as f64
}

/// Empty cells of a level with three or four filled neighbours.
fn dents(rows: &[u32]) -> f64 {
    let at = |r: usize| rows.get(r).copied().unwrap_or(0);
    ones((0..rows.len()).map(|r| {
        let up = if r > 0 { rows[r - 1] } else { 0 };
        let (a, b, c, d) = (up, at(r + 1), rows[r] << 1, rows[r] >> 1);
        (a & b & (c | d) | c & d & (a | b)) & !rows[r]
    }))
}

/// First and last row and column with filled cells, as (rows, columns).
fn extent(rows: &[u32]) -> (f64, f64) {
    let all = rows.iter().fold(0, |a, b| a | b);
    if all == 0 {
        return (0.0, 0.0);
    }
    let lo = rows.iter().position(|&x| x != 0).unwrap();
    let hi = rows.iter().rposition(|&x| x != 0).unwrap();
    let width = 32 - all.leading_zeros() - all.trailing_zeros();
    ((hi - lo + 1) as f64, width as f64)
}

/// The middle of the filled cells, as (row, column).
fn middle(rows: &[u32]) -> (f64, f64) {
    let (mut n, mut r, mut c) = (0.0, 0.0, 0.0);
    for (i, &row) in rows.iter().enumerate() {
        let mut bits = row;
        while bits != 0 {
            n += 1.0;
            r += i as f64;
            c += bits.trailing_zeros() as f64;
            bits &= bits - 1;
        }
    }
    (r / f64::max(n, 1.0), c / f64::max(n, 1.0))
}

/// The points of the tiles `left` if each, from the highest down, took room
/// on the highest level where it has a spot and enough room is left.
fn hopes(scene: &Scene, left: &[u8; 10]) -> f64 {
    let mut room: [f64; LEVELS] = std::array::from_fn(|l| {
        if l == 0 {
            0.0
        } else {
            ones(scene.room(l).iter().copied())
        }
    });
    let mut points = 0.0;
    for v in (1..10u8).rev() {
        let size = shape(v, 0).tiles as f64;
        for _ in 0..left[v as usize] {
            let fits = |&l: &usize| scene.spots(l, v) > 0 && room[l] >= size;
            if let Some(l) = (1..LEVELS).rev().find(fits) {
                room[l] -= size;
                points += v as f64 * l as f64;
            }
        }
    }
    points
}

/// The points of the tiles to come from `lowest` up if each took the highest
/// spot that overlaps no other's.
fn pads(scene: &Scene, left: &[u8; 10], lowest: u8) -> f64 {
    let mut taken = [[0u32; SIDE]; LEVELS];
    let mut points = 0.0;
    for v in (lowest..10u8).rev() {
        for _ in 0..left[v as usize] {
            let spot = (1..LEVELS)
                .rev()
                .filter(|&l| scene.spots(l, v) > 0)
                .find_map(|l| scene.free_spot(l, v, &taken[l]).map(|s| (l, s)));
            if let Some((l, (i, cells))) = spot {
                for (r, row) in cells.into_iter().enumerate() {
                    taken[l][(i + r).min(SIDE - 1)] |= row;
                }
                points += v as f64 * l as f64;
            }
        }
    }
    points
}

/// The points of the tiles to come, on average, if the first spot each could
/// take were gone.
fn spare(scene: &Scene, left: &[u8; 10]) -> f64 {
    let mut points = 0.0;
    for v in (1..10u8).filter(|&v| left[v as usize] > 0) {
        let on = |l: &usize| scene.spots(*l, v) > 0;
        let Some(best) = (1..LEVELS).rev().find(on) else {
            continue;
        };
        let (i, cells) = scene.free_spot(best, v, &[0; SIDE]).expect("a spot");
        let mut taken = [0u32; SIDE];
        for (r, row) in cells.into_iter().enumerate() {
            taken[(i + r).min(SIDE - 1)] |= row;
        }
        let level = match scene.free_spot(best, v, &taken) {
            Some(_) => Some(best),
            None => (1..best).rev().find(on),
        };
        points += left[v as usize] as f64 * v as f64 * level.unwrap_or(0) as f64;
    }
    points / left.iter().sum::<u8>() as f64
}

/// The corners of the outline of the filled cells.
fn corners(rows: &[u32]) -> f64 {
    let around = |r: usize| {
        let a = if r > 0 { rows[r - 1] } else { 0 };
        let b = rows.get(r).copied().unwrap_or(0);
        // The corner left of each cell: the four cells that meet there.
        let (c, d) = (a << 1, b << 1);
        let one = a ^ b ^ c ^ d;
        let across = a & d & !b & !c | b & c & !a & !d;
        one.count_ones() + 2 * across.count_ones()
    };
    (0..=rows.len()).map(around).sum::<u32>() as f64
}

/// The size of the largest connected part of the cells.
fn largest(mut rows: [u32; SIDE]) -> f64 {
    let mut most = 0;
    while let Some(r) = rows.iter().position(|&x| x != 0) {
        let mut part = [0u32; SIDE];
        part[r] = 1 << rows[r].trailing_zeros();
        loop {
            let mut grew = false;
            for r in 0..SIDE {
                let up = if r > 0 { part[r - 1] } else { 0 };
                let down = if r + 1 < SIDE { part[r + 1] } else { 0 };
                let x = part[r];
                let more = (x | x << 1 | x >> 1 | up | down) & rows[r];
                grew |= more != x;
                part[r] = more;
            }
            if !grew {
                break;
            }
        }
        for r in 0..SIDE {
            rows[r] &= !part[r];
        }
        most = most.max(part.iter().map(|x| x.count_ones()).sum::<u32>());
    }
    most as f64
}

/// The cells of level `l` that nothing covers.
fn open(scene: &Scene, l: usize) -> [u32; SIDE] {
    let (level, above) = (scene.filled(l), scene.filled(l + 1));
    std::array::from_fn(|r| level[r] & !above[r])
}

/// The sides of filled cells that face empty ones.
fn outline(rows: &[u32]) -> f64 {
    let sides = (0..rows.len()).map(|r| {
        let (up, x) = (if r > 0 { rows[r - 1] } else { 0 }, rows[r]);
        let across = (x ^ (x << 1)).count_ones() + (x >> 31);
        across + (up ^ x).count_ones()
    });
    let last = rows.last().map_or(0, |x| x.count_ones());
    (sides.sum::<u32>() + last) as f64
}

/// What stays the same whatever the move: worked out once a turn.
struct Before<'a> {
    board: &'a Board,
    value: u8,
    scene: Scene,
    left: [u8; 10],
    /// How high each tile to come could go before this one is placed.
    highest: [usize; 10],
    /// Tiles still to come after this one, and their share of all of them.
    to_come: f64,
    fade: f64,
    middle: (f64, f64),
}

impl<'a> Before<'a> {
    fn new(board: &'a Board, value: u8) -> Before<'a> {
        let left = left_after(board, value);
        let scene = Scene::new(board, &left);
        let to_come = left.iter().sum::<u8>() as f64;
        Before {
            board,
            value,
            middle: middle(scene.filled(0)),
            highest: std::array::from_fn(|v| match left[v] {
                0 => 0,
                _ => scene.highest(v as u8),
            }),
            scene,
            left,
            to_come,
            fade: to_come / 19.0,
        }
    }

    /// The ideas' numbers for the move that led to `after`; 0 for those
    /// not `wanted`.
    fn notes(&self, after: &Scene, mv: Move, wanted: impl Fn(usize) -> bool) -> [f64; COUNT] {
        let mut x = [0.0; COUNT];
        if self.to_come == 0.0 {
            return x;
        }
        let (l, level) = (mv.layer, mv.layer as f64);
        let (was, now) = (self.scene.filled(l), after.filled(l));
        let tile = || was.iter().zip(now).map(|(a, b)| b & !a);
        let edges = self.board.num_edges_touching(self.value, mv) as f64;
        if wanted(PATIENCE) {
            x[PATIENCE] = -level * self.fade;
        }
        if wanted(EDGES) {
            x[EDGES] = edges * self.fade;
        }
        if wanted(SEAMS) {
            let mut covered = 0.0;
            if l > 0 {
                let (right, down) = self.scene.seams(l - 1);
                let tile: Vec<u32> = tile().collect();
                covered = ones((0..SIDE).map(|r| tile[r] & (tile[r] >> 1) & right[r]))
                    + ones((0..SIDE - 1).map(|r| tile[r] & tile[r + 1] & down[r]));
            }
            x[SEAMS] = (edges * (level + 1.0) - covered * level) * self.fade / 5.0;
        }
        if wanted(LAND) {
            let cells = |s: &Scene, l: usize| ones(s.room(l).iter().copied());
            // Only these two levels' room changes.
            for k in l.max(1)..(l + 2).min(LEVELS) {
                x[LAND] += k as f64 * (cells(after, k) - cells(&self.scene, k));
            }
            x[LAND] *= self.fade / 10.0;
        }
        if wanted(STRAND) && l > 0 {
            let (old, new) = (self.scene.room(l), after.room(l));
            x[STRAND] = -ones((0..SIDE).map(|r| old[r] & !new[r] & !now[r])) * self.fade;
        }
        if wanted(NEXT) || wanted(CHAIRS) || wanted(CALM) {
            let level: [f64; 10] = std::array::from_fn(|v| match self.left[v] {
                0 => 0.0,
                _ => after.highest(v as u8) as f64,
            });
            let share = |v: usize| self.left[v] as f64 / self.to_come;
            let mean = (0..10).map(|v| share(v) * level[v]).sum::<f64>();
            x[NEXT] = (0..10).map(|v| share(v) * v as f64 * level[v]).sum();
            let apart = (0..10).map(|v| share(v) * (level[v] - mean).powi(2));
            x[CALM] = -apart.sum::<f64>().sqrt();
            for v in self.value as usize + 1..10 {
                let lost = (self.highest[v] as f64 - level[v]).max(0.0);
                x[CHAIRS] -= self.left[v] as f64 * (v as f64 - self.value as f64) * lost;
            }
            x[CHAIRS] *= self.fade / 5.0;
        }
        if wanted(CHOICE) {
            for v in (1..10u8).filter(|&v| self.left[v as usize] > 0) {
                let best = (1..LEVELS)
                    .rev()
                    .map(|l| after.spots(l, v))
                    .find(|&n| n > 0);
                let choice = f64::from(best.unwrap_or(0)).ln_1p();
                x[CHOICE] += self.left[v as usize] as f64 * v as f64 * choice / self.to_come;
            }
        }
        if wanted(CORNERS) {
            x[CORNERS] = (corners(was) - corners(now)) * self.fade;
        }
        if (wanted(TIDY) || wanted(NOOKS)) && l > 0 {
            let (old, new) = (open(&self.scene, l - 1), open(after, l - 1));
            x[TIDY] = (outline(&old) - outline(&new)) * self.fade / 4.0;
            x[NOOKS] = (corners(&old) - corners(&new)) * self.fade;
        }
        if wanted(WHOLE) {
            for k in l.max(1)..(l + 2).min(LEVELS) {
                let gained = largest(open(after, k - 1)) - largest(open(&self.scene, k - 1));
                x[WHOLE] += k as f64 * gained * self.fade / 10.0;
            }
        }
        let share = |v: u8| self.left[v as usize] as f64 * v as f64 / self.to_come;
        let coming = || (1..10u8).filter(|&v| self.left[v as usize] > 0);
        if wanted(FLEX) {
            for v in coming() {
                let spots = after.spots_now(after.highest(v), v);
                x[FLEX] += share(v) * f64::from(spots).ln_1p();
            }
        }
        if wanted(EVERY) {
            for v in coming() {
                let levels = 1..LEVELS;
                let some = levels.map(|l| l as f64 * f64::from(after.spots(l, v)).ln_1p());
                x[EVERY] += share(v) * some.sum::<f64>() / 4.0;
            }
        }
        if wanted(PACK) {
            x[PACK] = pads(after, &self.left, 1);
        }
        if wanted(SPARE) {
            x[SPARE] = spare(after, &self.left);
        }
        if wanted(PADS) {
            x[PADS] = pads(after, &self.left, 7);
        }
        if wanted(TERRACE) {
            let cells = |s: &Scene, l: usize| ones(s.filled(l).iter().copied());
            let off = |s: &Scene| -> f64 {
                let steps = (1..LEVELS).map(|k| (cells(s, k) - cells(s, k - 1) * 2.0 / 3.0).abs());
                steps.sum()
            };
            x[TERRACE] = (off(&self.scene) - off(after)) * self.fade / 10.0;
        }
        if wanted(ROUND) {
            // A square's outline is four times the root of its area.
            let excess = |rows: &[u32]| {
                let area = ones(rows.iter().copied());
                outline(rows) / f64::max(4.0 * area.sqrt(), 1.0)
            };
            x[ROUND] = (excess(was) - excess(now)) * self.fade;
        }
        if wanted(HOPES) {
            x[HOPES] = hopes(after, &self.left);
        }
        if wanted(COMPACT) {
            let ((a, b), (c, d)) = (extent(was), extent(now));
            let grown = if a == 0.0 { 0.0 } else { c * d - a * b };
            x[COMPACT] = -grown * self.fade / 5.0;
        }
        if wanted(SQUARE) {
            let (h, w) = extent(now);
            x[SQUARE] = -(h - w).abs() * self.fade;
        }
        if wanted(DENTS) {
            x[DENTS] = (dents(was) - dents(now)) * self.fade;
        }
        if wanted(CENTRE) && self.board.pieces().len() > 1 {
            let tile: Vec<u32> = tile().collect();
            let (a, b) = middle(&tile);
            x[CENTRE] = -(a - self.middle.0).hypot(b - self.middle.1) * self.fade;
        }
        if wanted(SPAN) && l > 0 {
            let s = shape(self.value, mv.rot);
            let mine = |r: usize, c: usize| r < s.h && c < s.w && s.rows[r] >> c & 1 == 1;
            let under = self.board.pieces().iter().filter(|p| p.mv.layer + 1 == l);
            let rests = under.filter(|p| {
                let mut cells = shape(p.value, p.mv.rot).cells();
                cells.any(|(r, c)| {
                    let at = (
                        (p.mv.i + r).checked_sub(mv.i),
                        (p.mv.j + c).checked_sub(mv.j),
                    );
                    matches!(at, (Some(r), Some(c)) if mine(r, c))
                })
            });
            x[SPAN] = (rests.count() as f64 - 2.0) * self.fade;
        }
        x
    }
}

/// The number each idea gives each of the `moves`, in the order of
/// [`NAMES`]; ideas not `wanted` may be left at 0.
pub fn notes(
    board: &Board,
    value: u8,
    moves: &[Move],
    wanted: impl Fn(usize) -> bool,
) -> Vec<[f64; COUNT]> {
    notes_from(&Before::new(board, value), moves, wanted, |_| 0.0).0
}

/// The ideas' numbers for each move, and what `also` makes of the stack
/// after it.
fn notes_from(
    before: &Before,
    moves: &[Move],
    wanted: impl Fn(usize) -> bool,
    also: impl Fn(&Scene) -> f64,
) -> (Vec<[f64; COUNT]>, Vec<f64>) {
    let value = before.value;
    let mut after = before.scene.clone();
    let mut last = None;
    let notes = moves.iter().map(|&mv| {
        // A level too high for the window: only its points count.
        if mv.layer >= LEVELS {
            return ([0.0; COUNT], 0.0);
        }
        after.after(&before.scene, last, value, mv);
        last = Some(mv.layer);
        (before.notes(&after, mv, &wanted), also(&after))
    });
    notes.unzip()
}

impl Ideas {
    /// The mix that `bin/tune` found, rounded, less the ideas that made no
    /// difference to it. By far the most comes from `next`.
    pub fn mix() -> Ideas {
        let mut ideas = Ideas::default();
        for (k, weight) in [
            (NEXT, 1.0),
            (EDGES, 0.7),
            (CHOICE, 0.14),
            (HOPES, 0.12),
            (STRAND, 0.4),
            (DENTS, 1.0),
            (CENTRE, 0.2),
            (SEAMS, 0.5),
            (SPAN, 0.9),
            (LAND, 0.13),
        ] {
            ideas.weights[k] = weight;
        }
        ideas
    }

    /// What each of the `moves` is worth.
    pub fn worths(&self, board: &Board, value: u8, moves: &[Move]) -> Vec<f64> {
        self.rate(board, value, moves).0
    }

    /// The same, and what of it is the move's own rather than the
    /// position's (see [`OF_POSITION`]).
    fn rate(&self, board: &Board, value: u8, moves: &[Move]) -> (Vec<f64>, Vec<f64>) {
        let slow = SLOW.iter().any(|&k| self.wants(k));
        if !slow || self.vote || self.keep == 0 || moves.len() <= self.keep {
            return self.rate_all(board, value, moves, |_| true);
        }
        let (quick, _) = self.rate_all(board, value, moves, |k| !SLOW.contains(&k));
        let mut order: Vec<usize> = (0..moves.len()).collect();
        order.sort_by(|&a, &b| quick[b].total_cmp(&quick[a]));
        order.truncate(self.keep);
        let some: Vec<Move> = order.iter().map(|&k| moves[k]).collect();
        let (all, mine) = self.rate_all(board, value, &some, |_| true);
        let mut out = (vec![f64::MIN; moves.len()], vec![f64::MIN; moves.len()]);
        for (n, k) in order.into_iter().enumerate() {
            (out.0[k], out.1[k]) = (all[n], mine[n]);
        }
        out
    }

    fn wants(&self, k: usize) -> bool {
        self.weights[k] != 0.0 || self.early[k] != 0.0 || self.ground[k] != 0.0
    }

    fn rate_all(
        &self,
        board: &Board,
        value: u8,
        moves: &[Move],
        these: impl Fn(usize) -> bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let points = |mv: Move| value as f64 * mv.layer as f64;
        let before = Before::new(board, value);
        let tables = self.shapes.as_ref().map(|(_, tables)| tables);
        let spots =
            |after: &Scene| tables.map_or(0.0, |t| t.1.worth(after, &before.left, before.fade));
        let wanted = |k| self.wants(k) && these(k);
        let (notes, spots) = notes_from(&before, moves, wanted, spots);
        let shapes = tables.map(|t| t.0.at(before.fade));
        let fade = 1.0 - board.pieces().len() as f64 / 19.0;
        let weight = |k: usize, mv: &Move| {
            let ground = if mv.layer == 0 { self.ground[k] } else { 0.0 };
            self.weights[k] + self.early[k] * fade + ground
        };
        if self.vote {
            let mut votes = vec![0.0; moves.len()];
            let mut cast = |weight: f64, liked: Vec<f64>| {
                if weight == 0.0 {
                    return;
                }
                // Its share of the moves an idea likes less, ties halved.
                let mut sorted = liked.clone();
                sorted.sort_by(f64::total_cmp);
                for (vote, x) in votes.iter_mut().zip(liked) {
                    let less = sorted.partition_point(|&y| y < x);
                    let same = sorted.partition_point(|&y| y <= x) - less;
                    *vote += weight * (less as f64 + same as f64 / 2.0) / moves.len() as f64;
                }
            };
            cast(self.points, moves.iter().map(|&m| points(m)).collect());
            for k in 0..COUNT {
                cast(
                    weight(k, &Move::new(1, 0, 0, 0)),
                    notes.iter().map(|x| x[k]).collect(),
                );
            }
            return (votes.clone(), votes);
        }
        let sum = |(mv, x): (&Move, &[f64; COUNT]), position: bool| {
            let some = (0..COUNT).filter(|k| x[*k] != 0.0 && OF_POSITION.contains(k) == position);
            some.map(|k| weight(k, mv) * x[k]).sum::<f64>()
        };
        let each = || moves.iter().zip(&notes);
        let mine: Vec<f64> = each()
            .map(|(m, x)| {
                let shapes = shapes.as_ref().filter(|_| m.layer < LEVELS);
                let shapes = shapes.map_or(0.0, |s| s.worth(&before.scene, value, *m));
                self.points * points(*m) + sum((m, x), false) + shapes
            })
            .collect();
        let rest = mine.iter().zip(&spots);
        let all = each()
            .zip(rest)
            .map(|(x, (mine, spots))| mine + spots + sum(x, true));
        (all.collect(), mine)
    }

    /// The best moves, by index.
    pub fn best(&self, board: &Board, value: u8, moves: &[Move]) -> Vec<usize> {
        let (mut worths, mine) = self.rate(board, value, moves);
        let left = left_after(board, value);
        let to_come: u8 = left.iter().sum();
        if self.top > 0 && to_come > 0 && !self.vote {
            let mut order: Vec<usize> = (0..moves.len()).collect();
            order.sort_by(|&a, &b| worths[b].total_cmp(&worths[a]));
            worths.fill(f64::MIN);
            let mut board = board.clone();
            for &k in order.iter().take(self.top) {
                board.place(value, moves[k]).expect("a legal move");
                worths[k] = mine[k];
                for u in (0..10u8).filter(|&u| left[u as usize] > 0) {
                    let replies = self.worths(&board, u, &board.find_valid_moves(u));
                    let best = replies.into_iter().fold(f64::MIN, f64::max);
                    worths[k] += best * left[u as usize] as f64 / to_come as f64;
                }
                board.undo();
            }
        }
        let best = worths.iter().copied().fold(f64::MIN, f64::max);
        // Sums in another order can differ in the last digits.
        let enough = best - 1e-9 * best.abs().max(1.0);
        (0..moves.len()).filter(|&k| worths[k] >= enough).collect()
    }

    /// Weights and tables from a file: a spec without `ideas:` on the first
    /// line, then the values of shapes, and those of spots on the last. The
    /// tables may be left out.
    pub fn from_file(path: &str) -> Result<Ideas, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let bad = || format!("{path}: not ideas");
        let (first, rest) = text
            .trim_end()
            .split_once('\n')
            .unwrap_or((text.trim_end(), ""));
        let mut ideas = Ideas::default();
        for setting in first.split(',').filter(|s| !s.is_empty()) {
            let (key, value) = setting.split_once('=').ok_or_else(bad)?;
            if !ideas.set(key, value.parse().map_err(|_| bad())?) {
                return Err(bad());
            }
        }
        if rest.is_empty() {
            return Ok(ideas);
        }
        let (shapes, spots) = rest.rsplit_once('\n').ok_or_else(bad)?;
        let shapes = Shapes::from_text(shapes).ok_or_else(bad)?;
        let spots = Spots::from_text(spots).ok_or_else(bad)?;
        ideas.shapes = Some((path.to_string(), Arc::new((shapes, spots))));
        Ok(ideas)
    }

    /// Change the setting `key` of a spec; false if there is none.
    pub fn set(&mut self, key: &str, value: f64) -> bool {
        match key {
            "points" => self.points = value,
            "vote" => self.vote = value != 0.0,
            "top" => self.top = value as usize,
            "keep" => self.keep = value as usize,
            _ => {
                let (weights, name) = match key.split_once('_') {
                    Some(("early", name)) => (&mut self.early, name),
                    Some(("ground", name)) => (&mut self.ground, name),
                    _ => (&mut self.weights, key),
                };
                match NAMES.iter().position(|&n| n == name) {
                    Some(k) => weights[k] = value,
                    None => return false,
                }
            }
        }
        true
    }

    /// The spec that makes this.
    pub fn spec(&self) -> String {
        let mut out = vec![];
        if let Some((path, _)) = &self.shapes {
            out.push(format!("file={path}"));
        }
        if self.points != 1.0 {
            out.push(format!("points={}", self.points));
        }
        for (when, weights) in [
            ("", self.weights),
            ("early_", self.early),
            ("ground_", self.ground),
        ] {
            let set = NAMES.iter().zip(weights).filter(|w| w.1 != 0.0);
            out.extend(set.map(|(name, w)| format!("{when}{name}={w}")));
        }
        if self.vote {
            out.push("vote=1".into());
        }
        if self.top > 0 {
            out.push(format!("top={}", self.top));
        }
        if self.keep != Ideas::default().keep {
            out.push(format!("keep={}", self.keep));
        }
        match out.is_empty() {
            true => "ideas".into(),
            false => format!("ideas:{}", out.join(",")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::shuffled_tiles;
    use crate::rng::Rng;
    use crate::strategies::Strategy;
    use crate::support::{stranded, values_to_come};

    fn all() -> Ideas {
        Ideas {
            weights: [1.0; COUNT],
            ..Ideas::default()
        }
    }

    /// Positions of games with random moves among the best few levels.
    fn each_position(games: u64, mut f: impl FnMut(&Board, u8, &[Move])) {
        for seed in 0..games {
            let mut rng = Rng::new(seed);
            let mut board = Board::new();
            for v in shuffled_tiles(&mut rng) {
                let moves = board.find_valid_moves(v);
                f(&board, v, &moves);
                let top = moves.iter().map(|m| m.layer).max().unwrap();
                let up = rng.below(3) > 0;
                let some: Vec<Move> = moves
                    .into_iter()
                    .filter(|m| m.layer == if up { top } else { 0 })
                    .collect();
                board.place(v, some[rng.below(some.len())]).unwrap();
            }
        }
    }

    #[test]
    fn the_numbers_are_what_they_say() {
        let mut stranding = 0;
        each_position(6, |board, value, moves| {
            let before = Before::new(board, value);
            for &mv in moves.iter().step_by(7).filter(|m| m.layer < LEVELS) {
                let mut after = before.scene.clone();
                after.after(&before.scene, None, value, mv);
                let x = before.notes(&after, mv, |_| true);
                if before.to_come == 0.0 {
                    assert_eq!(x, [0.0; COUNT]);
                    continue;
                }
                let mut there = board.clone();
                there.place(value, mv).unwrap();
                // Random play can sprawl out of the window; good play doesn't.
                let (a, b, c, d) = there.layer_bbox(0).unwrap();
                if (b - a).max(d - c) >= 22 {
                    continue;
                }
                let fade = before.fade;
                let near = |k: usize, y: f64| assert!((x[k] - y).abs() < 1e-9, "{}", NAMES[k]);
                near(PATIENCE, -(mv.layer as f64) * fade);
                near(EDGES, board.num_edges_touching(value, mv) as f64 * fade);
                // The next tile's average, going as high as it can.
                let next = (0..10u8).map(|v| {
                    let top = there.find_valid_moves(v).iter().map(|m| m.layer).max();
                    before.left[v as usize] as f64 * v as f64 * top.unwrap() as f64
                });
                near(NEXT, next.sum::<f64>() / before.to_come);
                // Placing from scratch leaves the same room and seams.
                let fresh = Scene::new(&there, &before.left);
                let land = |s: &Scene| -> f64 {
                    let cells = (1..LEVELS).map(|l| l as f64 * ones(s.room(l).iter().copied()));
                    cells.sum()
                };
                let spots = (1..10u8).map(|v| {
                    let moves = there.find_valid_moves(v);
                    let top = moves.iter().map(|m| m.layer).max().unwrap();
                    let n = moves.iter().filter(|m| m.layer == top && top > 0).count();
                    // An 8 looks the same upside down: both turns are one spot.
                    let n = if v == 8 { n / 2 } else { n };
                    let share = before.left[v as usize] as f64 * v as f64 / before.to_come;
                    share * (n as f64).ln_1p()
                });
                near(FLEX, spots.sum());
                near(LAND, (land(&fresh) - land(&before.scene)) * fade / 10.0);
                let s = stranded(board, value, mv, &values_to_come(board, value));
                near(STRAND, -(s as f64) * fade);
                stranding += s;
                let (a, b) = there
                    .layer_bbox(mv.layer)
                    .map(|(a, b, c, d)| (b - a, d - c))
                    .unwrap();
                near(SQUARE, -(a as f64 - b as f64).abs() * fade);
                // Chairs: what bigger tiles could reach before and can't now.
                let reach = |b: &Board, v: u8| {
                    let moves = b.find_valid_moves(v);
                    moves.iter().map(|m| m.layer).max().unwrap() as f64
                };
                let chairs = (value + 1..10).map(|v| {
                    let lost = (reach(board, v) - reach(&there, v)).max(0.0);
                    before.left[v as usize] as f64 * (v - value) as f64 * lost
                });
                near(CHAIRS, -chairs.sum::<f64>() * fade / 5.0);
                if mv.layer > 0 {
                    assert!(x[SPAN] >= 0.0, "a raised tile rests on two");
                }
            }
        });
        assert!(stranding > 0);
    }

    #[test]
    fn dents_are_cells_nearly_closed_in() {
        // ##.#   the gap has three filled neighbours; the hole in the
        // #.##   second row has four, and the corner cells two or fewer.
        // ####
        let rows = [0b1011u32, 0b1101, 0b1111];
        assert_eq!(dents(&rows), 2.0);
        assert_eq!(dents(&[0b11, 0b01]), 0.0);
    }

    #[test]
    fn corners_and_connected_parts_are_counted() {
        assert_eq!(corners(&[0b11]), 4.0); // a bar
        assert_eq!(corners(&[0b11, 0b01]), 6.0); // an L
        assert_eq!(corners(&[0b01, 0b10]), 8.0); // two meeting at a corner
        assert_eq!(corners(&[0b111, 0b101, 0b111]), 8.0); // a ring
        let mut rows = [0u32; SIDE];
        (rows[3], rows[4], rows[5]) = (0b1011, 0b0010, 0b1110);
        assert_eq!(largest(rows), 6.0); // the lone cell in the first row is not
        assert_eq!(largest([0; SIDE]), 0.0);
    }

    #[test]
    fn outlines_count_the_sides_that_show() {
        // Two cells side by side, and one alone in the last column.
        assert_eq!(outline(&[0b11, 0]), 6.0);
        assert_eq!(outline(&[0, 1 << 31]), 4.0);
        // A ring around a hole: twelve outside, four inside.
        assert_eq!(outline(&[0b111, 0b101, 0b111]), 16.0);
    }

    #[test]
    fn pads_are_free_spots_of_their_own() {
        let mut shared = 0;
        each_position(6, |board, value, _| {
            let left = left_after(board, value);
            let scene = Scene::new(board, &left);
            let (mut one_each, mut any) = (0.0, 0.0);
            for v in (7..10u8).filter(|&v| left[v as usize] > 0) {
                let Some(l) = (1..LEVELS).rev().find(|&l| scene.spots(l, v) > 0) else {
                    continue;
                };
                // The spot found is a real one: filled below, empty here.
                let (i, cells) = scene.free_spot(l, v, &[0; SIDE]).unwrap();
                for (r, row) in cells.into_iter().enumerate() {
                    assert_eq!(row & !scene.filled(l - 1)[i + r], 0);
                    assert_eq!(row & scene.filled(l)[i + r], 0);
                }
                assert_eq!(ones(cells.into_iter()), shape(v, 0).tiles as f64);
                // With everything taken there is none.
                assert!(scene.free_spot(l, v, &[u32::MAX; SIDE]).is_none());
                one_each = f64::max(one_each, v as f64 * l as f64);
                any += (left[v as usize] as usize * v as usize * l) as f64;
            }
            let p = pads(&scene, &left, 7);
            assert!(p <= any);
            assert!(any == 0.0 || p > 0.0);
            shared += (p < any) as usize;
        });
        assert!(shared > 0, "tiles do compete for spots");
    }

    #[test]
    fn weights_can_differ_early_and_on_the_ground() {
        let set = |spec: &str| match Strategy::from_spec(spec) {
            Ok(Strategy::Ideas(ideas)) => ideas,
            other => panic!("{other:?}"),
        };
        let plain = set("ideas:edges=1,next=1");
        let timed = set("ideas:edges=1,next=1,early_edges=2,ground_edges=4");
        let notes_of = |k: usize| move |wanted: usize| wanted == k;
        each_position(3, |board, value, moves| {
            let edges = notes(board, value, moves, notes_of(EDGES));
            let (a, b) = (
                plain.worths(board, value, moves),
                timed.worths(board, value, moves),
            );
            let fade = 1.0 - board.pieces().len() as f64 / 19.0;
            for (k, mv) in moves.iter().enumerate() {
                let more = 2.0 * fade + if mv.layer == 0 { 4.0 } else { 0.0 };
                assert!((b[k] - a[k] - more * edges[k][EDGES]).abs() < 1e-9);
            }
        });
    }

    #[test]
    fn no_ideas_means_going_up() {
        let greedy = Ideas::default();
        each_position(4, |board, value, moves| {
            let top = moves.iter().map(|m| m.layer).max().unwrap();
            for k in greedy.best(board, value, moves) {
                assert!(value == 0 || moves[k].layer == top);
            }
        });
    }

    #[test]
    fn every_way_of_deciding_plays_whole_games() {
        let ways = [
            all(),
            Ideas {
                vote: true,
                ..all()
            },
            Ideas { top: 2, ..all() },
            Ideas { keep: 5, ..all() },
            Ideas {
                early: [0.5; COUNT],
                ground: [-0.5; COUNT],
                ..all()
            },
        ];
        for ideas in ways {
            let spec = ideas.spec();
            assert_eq!(
                Strategy::from_spec(&spec),
                Ok(Strategy::Ideas(ideas.clone()))
            );
            let player = Strategy::Ideas(ideas);
            let mut rng = Rng::new(3);
            let mut board = Board::new();
            for v in shuffled_tiles(&mut rng) {
                let mv = player.choose(&board, v, &mut rng);
                board.place(v, mv).unwrap();
            }
            assert_eq!(board.pieces().len(), 20);
        }
        assert!(Strategy::from_spec("ideas:luck=1").is_err());
    }

    #[test]
    fn a_file_holds_weights_and_shapes() {
        // Tables of the right sizes: outlines, seams and fits.
        let table = |classes: usize| vec!["0.25"; 2 * classes].join(" ") + "\n";
        let tables = [
            table(140).repeat(8),
            table(70).repeat(4),
            table(378).repeat(3),
        ]
        .concat();
        let tables = tables + &table(100);
        let path = std::env::temp_dir().join(format!("num9-ideas-{}.txt", std::process::id()));
        let path = path.to_str().unwrap();
        std::fs::write(path, format!("next=1,early_dents=2\n{tables}")).unwrap();
        let ideas = Ideas::from_file(path).unwrap();
        std::fs::write(path, format!("next=1\n{tables}0\n")).unwrap();
        let too_long = Ideas::from_file(path);
        std::fs::write(path, format!("nonsense=1\n{tables}")).unwrap();
        let unknown = Ideas::from_file(path);
        std::fs::write(path, "next=1,early_dents=2\n").unwrap();
        let plain = Ideas::from_file(path);
        std::fs::remove_file(path).unwrap();
        assert!(too_long.is_err() && unknown.is_err());

        let (name, shapes) = ideas.shapes.clone().unwrap();
        let text = shapes.0.to_text() + &shapes.1.to_text();
        assert_eq!((name.as_str(), text), (path, tables));
        let weights = |spec: &str| match Strategy::from_spec(spec) {
            Ok(Strategy::Ideas(ideas)) => ideas,
            other => panic!("{other:?}"),
        };
        let same = weights("ideas:next=1,early_dents=2");
        assert_eq!(
            Ideas {
                shapes: None,
                ..ideas
            },
            same.clone()
        );
        assert_eq!(plain, Ok(same));
    }

    /// With the right values the table of spots is the idea `levels`.
    #[test]
    fn spots_can_say_what_levels_does() {
        let mut values = vec!["0".to_string(); 200];
        for v in 0..10 {
            for l in 1..=5 {
                values[v * 5 + l - 1] = (v as f64 * l as f64 / 4.0).to_string();
            }
        }
        let spots = Spots::from_text(&values.join(" ")).unwrap();
        each_position(6, |board, value, moves| {
            // Not so high that a tile could go on a level it has no values for.
            if board.pieces().iter().any(|p| p.mv.layer > 3) {
                return;
            }
            let before = Before::new(board, value);
            let worth = |s: &Scene| spots.worth(s, &before.left, before.fade);
            let (notes, worths) = notes_from(&before, moves, |k| k == EVERY, worth);
            for (x, worth) in notes.iter().zip(worths) {
                assert!((x[EVERY] - worth).abs() < 1e-4, "{} {worth}", x[EVERY]);
            }
        });
    }
}
