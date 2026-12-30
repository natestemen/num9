//! What the fast evaluator ([`crate::brain`]) sees of a position, worked out
//! quickly for every move of a decision.
//!
//! A decision rates about 150 moves, and most of what the evaluator looks at
//! is the same after each of them: a tile placed on level L only changes
//! where tiles could rest on L and on L + 1. [`Scene`] holds the position
//! before the move, in a small window of 32-bit rows, with the room on every
//! level worked out; [`Scene::after`] derives the position after a move,
//! recomputing those two levels only.
//!
//! The picture has, per cell: whether each of the lowest levels is filled,
//! whether a border between two tiles runs along the cell's right or bottom
//! side there (a tile above must rest on two), and, for each value still to
//! come and each level above the ground, whether that tile could cover the
//! cell. The summary numbers are those of [`crate::learn::features`].

#![allow(clippy::needless_range_loop)] // lanes and rows go side by side

use std::sync::OnceLock;

use crate::board::{Board, Move};
use crate::learn::FEATURES;
use crate::piece::shape;

/// Rows (and columns) of the window; the ground is centred in it. Any stack
/// up to 22 cells across fits whatever is placed next (good play has stayed
/// within 18); cells of a longer one that fall outside aren't seen.
pub const SIDE: usize = 32;
/// Rows stored: a group of eight rows, shifted by up to three, can start on
/// the window's last row.
const ROWS: usize = SIDE + 12;
/// Levels a stack can have: no play of the twenty tiles gets past level 6.
pub const LEVELS: usize = 7;
/// Levels whose filled cells and borders are pictured (0 to 4).
pub const FILLED: usize = 5;
/// Levels whose room is pictured for each value (1 to 4).
pub const ROOMS: usize = 4;
/// Picture channels: filled, right border and bottom border per level, then
/// ten values per level of room.
pub const CHANNELS: usize = 3 * FILLED + 10 * ROOMS;

type Rows = [u32; ROWS];

/// One distinct rotation of a tile, as lists of cells and of neighbouring
/// pairs, for shifting whole rows at a time.
pub(crate) struct Mask {
    pub cells: Vec<(usize, u32)>,
    pub h_pairs: Vec<(usize, u32)>,
    pub v_pairs: Vec<(usize, u32)>,
}

/// The distinct rotations of every tile.
pub(crate) fn masks() -> &'static [Vec<Mask>; 10] {
    static MASKS: OnceLock<[Vec<Mask>; 10]> = OnceLock::new();
    MASKS.get_or_init(|| {
        std::array::from_fn(|v| {
            let v = v as u8;
            let turns = if half_turn(v) { 2 } else { 4 };
            (0..turns)
                .map(|rot| {
                    let s = shape(v, rot);
                    let list = |rows: &[u8; 4]| {
                        (0..4)
                            .flat_map(|r| (0..4u32).map(move |c| (r, c)))
                            .filter(|&(r, c)| rows[r] >> c & 1 == 1)
                            .collect()
                    };
                    Mask {
                        cells: list(&s.rows),
                        h_pairs: list(&s.h_pairs),
                        v_pairs: list(&s.v_pairs),
                    }
                })
                .collect()
        })
    })
}

/// Whether a tile looks the same after a half turn (0 and 8).
pub fn half_turn(value: u8) -> bool {
    shape(value, 0).rows == shape(value, 2).rows
}

/// One level: its filled cells, and the borders between its tiles.
#[derive(Clone, Copy)]
pub(crate) struct Level {
    pub filled: Rows,
    pub right: Rows,
    pub down: Rows,
    pub tiles: u32,
    cells: u32,
    /// Rows with filled cells, `lo..hi`.
    pub lo: usize,
    pub hi: usize,
}

pub(crate) const EMPTY: Level = Level {
    filled: [0; ROWS],
    right: [0; ROWS],
    down: [0; ROWS],
    tiles: 0,
    cells: 0,
    lo: ROWS,
    hi: 0,
};

impl Level {
    /// Add a tile whose top-left corner is at (`i`, `j`) in the window.
    /// Cells outside the window are dropped.
    pub(crate) fn add(&mut self, value: u8, rot: usize, i: isize, j: isize) {
        let s = shape(value, rot);
        let mut mine = [0u32; 6]; // rows i - 1 ..= i + 4
        for r in 0..s.h {
            let bits = s.rows[r] as u64;
            mine[r + 1] = if j >= 0 {
                (bits << j.min(40)) as u32
            } else {
                (bits >> (-j).min(8)) as u32
            };
        }
        for k in 0..5 {
            let row = i + k as isize - 1;
            if !(0..SIDE as isize).contains(&row) {
                continue;
            }
            let row = row as usize;
            let (m, below) = (mine[k], mine[k + 1]);
            let others = self.filled[row];
            let others_below = self.filled[row + 1];
            self.right[row] |= m & (others >> 1) | others & (m >> 1);
            self.down[row] |= m & others_below | others & below;
        }
        for r in 0..s.h {
            let row = i + r as isize;
            if (0..SIDE as isize).contains(&row) {
                let row = row as usize;
                self.filled[row] |= mine[r + 1];
                self.lo = self.lo.min(row);
                self.hi = self.hi.max(row + 1);
            }
        }
        self.tiles += 1;
        self.cells += s.tiles;
    }
}

/// Where the tiles still to come could rest on one level.
#[derive(Clone, Copy)]
struct Room {
    /// Spots per value (0 and 8 count each twice, once per equal rotation,
    /// as [`crate::learn::features`] does).
    spots: [u32; 10],
    /// Cells each value could cover.
    of: [Rows; 10],
    /// Cells any value could cover.
    any: Rows,
}

const NO_ROOM: Room = Room {
    spots: [0; 10],
    of: [[0; ROWS]; 10],
    any: [0; ROWS],
};

/// Rows handled at once; the compiler turns each group into one operation.
const LANE: usize = 8;
type Group = [u32; LANE];

#[inline(always)]
fn group(rows: &Rows, at: usize) -> &Group {
    rows[at..at + LANE].try_into().unwrap()
}

#[inline(always)]
fn none(g: &Group) -> bool {
    g.iter().fold(0, |a, b| a | b) == 0
}

/// For each of the eight rows from `at`, the columns where a tile shaped
/// `mask` with its corner there could rest on `below` with `level` on top.
#[inline(always)]
fn spots_at(below: &Level, level: &Level, mask: &Mask, at: usize) -> Group {
    let mut ok = [u32::MAX; LANE];
    for &(r, c) in &mask.cells {
        let x = group(&below.filled, at + r);
        for n in 0..LANE {
            ok[n] &= x[n] >> c;
        }
    }
    if none(&ok) {
        return ok;
    }
    let mut two = [0u32; LANE];
    for &(r, c) in &mask.h_pairs {
        let x = group(&below.right, at + r);
        for n in 0..LANE {
            two[n] |= x[n] >> c;
        }
    }
    for &(r, c) in &mask.v_pairs {
        let x = group(&below.down, at + r);
        for n in 0..LANE {
            two[n] |= x[n] >> c;
        }
    }
    for n in 0..LANE {
        ok[n] &= two[n];
    }
    if level.tiles > 0 && !none(&ok) {
        for &(r, c) in &mask.cells {
            let x = group(&level.filled, at + r);
            for n in 0..LANE {
                ok[n] &= !(x[n] >> c);
            }
        }
    }
    ok
}

/// The room on `level`, resting on `below`, for the values `left`. With
/// `fresh`, `out` is the room there was before those cells of `below` (in
/// rows `from..from + 4`) were filled: only spots using them are added.
#[inline(always)]
fn room_body(
    below: &Level,
    level: &Level,
    left: &[u8; 10],
    fresh: Option<(&Rows, usize)>,
    out: &mut Room,
) {
    if fresh.is_none() {
        *out = NO_ROOM;
    }
    if below.tiles < 2 {
        return; // a tile must rest on two
    }
    let (lo, hi) = match fresh {
        // Every corner whose tile reaches the fresh rows.
        Some((_, from)) => (from.saturating_sub(3), from + 4),
        None => (below.lo, below.hi),
    };
    for v in 0..10 {
        if left[v] == 0 {
            continue;
        }
        let twice = if v == 0 || v == 8 { 2 } else { 1 };
        for mask in &masks()[v] {
            let mut at = lo;
            while at < hi {
                let mut ok = spots_at(below, level, mask, at);
                if let Some((cells, _)) = fresh {
                    if !none(&ok) {
                        let mut uses = [0u32; LANE];
                        for &(r, c) in &mask.cells {
                            let x = group(cells, at + r);
                            for n in 0..LANE {
                                uses[n] |= x[n] >> c;
                            }
                        }
                        for n in 0..LANE {
                            ok[n] &= uses[n];
                        }
                    }
                }
                if !none(&ok) {
                    out.spots[v] += twice * ok.iter().map(|x| x.count_ones()).sum::<u32>();
                    for &(r, c) in &mask.cells {
                        let to: &mut Group =
                            (&mut out.of[v][at + r..at + r + LANE]).try_into().unwrap();
                        for n in 0..LANE {
                            to[n] |= ok[n] << c;
                        }
                    }
                }
                at += LANE;
            }
        }
        for (any, of) in out.any.iter_mut().zip(&out.of[v]) {
            *any |= of;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn room_avx2(
    below: &Level,
    level: &Level,
    left: &[u8; 10],
    fresh: Option<(&Rows, usize)>,
    out: &mut Room,
) {
    room_body(below, level, left, fresh, out)
}

fn room(
    below: &Level,
    level: &Level,
    left: &[u8; 10],
    fresh: Option<(&Rows, usize)>,
    out: &mut Room,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
        // SAFETY: the processor has the features.
        return unsafe { room_avx2(below, level, left, fresh, out) };
    }
    room_body(below, level, left, fresh, out)
}

/// A position, with the room for the tiles `left` to come worked out.
#[derive(Clone)]
pub struct Scene {
    levels: [Level; LEVELS],
    /// `rooms[l]`: the room on level `l` (nothing for the ground).
    rooms: [Room; LEVELS],
    left: [u8; 10],
    /// The window's corner on the board.
    top: isize,
    edge: isize,
    placed: usize,
}

impl Scene {
    /// The position on `board`, with room worked out for the tiles `left`.
    pub fn new(board: &Board, left: &[u8; 10]) -> Scene {
        let (top, edge) = match board.layer_bbox(0) {
            Some((a, b, c, d)) => (
                ((a + b) / 2) as isize - (SIDE / 2) as isize,
                ((c + d) / 2) as isize - (SIDE / 2) as isize,
            ),
            None => {
                let m = Board::center_move();
                (
                    m.i as isize - (SIDE / 2) as isize,
                    m.j as isize - (SIDE / 2) as isize,
                )
            }
        };
        let mut s = Scene {
            levels: [EMPTY; LEVELS],
            rooms: [NO_ROOM; LEVELS],
            left: *left,
            top,
            edge,
            placed: board.pieces().len(),
        };
        for p in board.pieces() {
            s.add(p.value, p.mv);
        }
        for l in 1..LEVELS {
            s.work_out(l);
        }
        s
    }

    fn add(&mut self, value: u8, mv: Move) {
        self.levels[mv.layer.min(LEVELS - 1)].add(
            value,
            mv.rot,
            mv.i as isize - self.top,
            mv.j as isize - self.edge,
        );
    }

    fn work_out(&mut self, l: usize) {
        let (below, level) = (&self.levels[l - 1], &self.levels[l]);
        room(below, level, &self.left, None, &mut self.rooms[l]);
    }

    /// Change `self`, a copy of `before`, into the position after placing
    /// `value` at `mv` there. `self` must hold `before` or an earlier result
    /// of `after` with the same `before`, whose move was on level `last`
    /// (so only what that move changed is copied back).
    pub fn after(&mut self, before: &Scene, last: Option<usize>, value: u8, mv: Move) {
        if let Some(l) = last {
            self.levels[l] = before.levels[l];
            for r in l.max(1)..(l + 2).min(LEVELS) {
                self.rooms[r] = before.rooms[r];
            }
            self.placed = before.placed;
        }
        self.add(value, mv);
        self.placed += 1;
        let l = mv.layer;
        // Room on its own level only shrinks: work that out again. On the
        // level above, the cells it filled add some.
        if l > 0 {
            self.work_out(l);
        }
        if l + 1 < LEVELS {
            let (now, was) = (&self.levels[l].filled, &before.levels[l].filled);
            let fresh: Rows = std::array::from_fn(|r| now[r] & !was[r]);
            let from = fresh.iter().position(|&x| x != 0).unwrap_or(0);
            let (below, level) = (&self.levels[l], &self.levels[l + 1]);
            let room_above = &mut self.rooms[l + 1];
            room(below, level, &self.left, Some((&fresh, from)), room_above);
        }
    }

    /// The tiles still to come.
    pub fn left(&self) -> &[u8; 10] {
        &self.left
    }

    /// The highest level a tile of `value` could go on now, by the full
    /// rules (touching a tile on its level unless it is the first there).
    pub fn highest(&self, value: u8) -> usize {
        for l in (1..LEVELS).rev() {
            if self.levels[l - 1].tiles < 2 {
                continue;
            }
            // For tiles to come it is known where they could rest.
            let known = self.left[value as usize] > 0;
            if known && self.rooms[l].spots[value as usize] == 0 {
                continue;
            }
            if known && self.levels[l].tiles == 0 {
                return l;
            }
            if self.levels[l].tiles == 0 {
                // Room there means a spot: nothing to touch.
                let mut r = NO_ROOM;
                let mut only = [0; 10];
                only[value as usize] = 1;
                room(&self.levels[l - 1], &self.levels[l], &only, None, &mut r);
                if r.spots[value as usize] > 0 {
                    return l;
                }
            } else if self.touching_spot(l, value) {
                return l;
            }
        }
        0
    }

    fn touching_spot(&self, l: usize, value: u8) -> bool {
        self.touching_spots(l, value).any(|spots| spots != 0)
    }

    /// The spots where a tile of `value` to come could go on level `l` right
    /// now, by the full rules; 0 for the ground.
    pub(crate) fn spots_now(&self, l: usize, value: u8) -> u32 {
        match l {
            0 => 0,
            _ if self.levels[l].tiles == 0 => {
                self.spots(l, value) / if value == 0 || value == 8 { 2 } else { 1 }
            }
            _ => {
                let spots = self.touching_spots(l, value);
                spots.map(|spots| spots.count_ones()).sum()
            }
        }
    }

    /// The columns of the corners of `value`'s spots on level `l` that touch
    /// a tile there, for each rotation and row.
    fn touching_spots(&self, l: usize, value: u8) -> impl Iterator<Item = u32> + '_ {
        let (below, level) = (&self.levels[l - 1], &self.levels[l]);
        masks()[value as usize].iter().flat_map(move |mask| {
            (below.lo..below.hi).map(move |i| {
                let (mut ok, mut two, mut touch) = (u32::MAX, 0u32, 0u32);
                for &(r, c) in &mask.cells {
                    let at = i + r;
                    let f = &level.filled;
                    ok &= (below.filled[at] >> c) & !(f[at] >> c);
                    let up = if at > 0 { f[at - 1] } else { 0 };
                    touch |= (up | f[at + 1] | (f[at] << 1) | (f[at] >> 1)) >> c;
                }
                for &(r, c) in &mask.h_pairs {
                    two |= below.right[i + r] >> c;
                }
                for &(r, c) in &mask.v_pairs {
                    two |= below.down[i + r] >> c;
                }
                ok & two & touch
            })
        })
    }

    /// Level `l`'s filled cells, one word per row of the window.
    pub fn filled(&self, l: usize) -> &[u32] {
        &self.levels[l].filled[..SIDE]
    }

    /// The borders between tiles on level `l`: along the right and along the
    /// bottom side of the cells set.
    pub fn seams(&self, l: usize) -> (&[u32], &[u32]) {
        let level = &self.levels[l];
        (&level.right[..SIDE], &level.down[..SIDE])
    }

    /// The row and column of the window that `mv`'s corner is in.
    pub fn window(&self, mv: Move) -> (isize, isize) {
        (mv.i as isize - self.top, mv.j as isize - self.edge)
    }

    /// The cells of level `l`, above the ground, that some tile to come
    /// could cover.
    pub fn room(&self, l: usize) -> &[u32] {
        &self.rooms[l].any[..SIDE]
    }

    /// A spot for `value` on level `l` that uses no cell of `taken`: its
    /// first row and the cells of its four rows.
    pub(crate) fn free_spot(
        &self,
        l: usize,
        value: u8,
        taken: &[u32; SIDE],
    ) -> Option<(usize, [u32; 4])> {
        let (below, level) = (&self.levels[l - 1], &self.levels[l]);
        masks()[value as usize].iter().find_map(|mask| {
            (below.lo..below.hi.min(SIDE - 3)).find_map(|i| {
                let (mut ok, mut two) = (u32::MAX, 0u32);
                for &(r, c) in &mask.cells {
                    let at = i + r;
                    ok &= (below.filled[at] & !level.filled[at] & !taken[at]) >> c;
                }
                for &(r, c) in &mask.h_pairs {
                    two |= below.right[i + r] >> c;
                }
                for &(r, c) in &mask.v_pairs {
                    two |= below.down[i + r] >> c;
                }
                let spots = ok & two;
                (spots != 0).then(|| {
                    let j = spots.trailing_zeros();
                    let mut cells = [0u32; 4];
                    mask.cells
                        .iter()
                        .for_each(|&(r, c)| cells[r] |= 1 << (c + j));
                    (i, cells)
                })
            })
        })
    }

    /// The spots a tile of `value` to come has on level `l`.
    pub fn spots(&self, l: usize, value: u8) -> u32 {
        self.rooms[l].spots[value as usize]
    }

    /// The summary numbers (see the module's description).
    pub fn summary(&self) -> [f32; FEATURES] {
        const SUMMED: usize = 6; // levels described, higher ones folded in
        let mut x = [0.0f32; FEATURES];
        for v in 0..10 {
            x[v] = self.left[v] as f32 / 2.0;
        }
        for l in 0..SUMMED {
            let (mut tiles, mut cells) = (self.levels[l].tiles, self.levels[l].cells);
            if l + 1 == SUMMED {
                for level in &self.levels[SUMMED..] {
                    tiles += level.tiles;
                    cells += level.cells;
                }
            }
            x[10 + 2 * l] = tiles as f32 / 5.0;
            x[11 + 2 * l] = cells as f32 / 40.0;
        }
        let base = 10 + 2 * SUMMED;
        for l in 1..SUMMED {
            let last = if l + 1 == SUMMED { LEVELS } else { l + 1 };
            let at = base + 11 * (l - 1);
            for v in 0..10 {
                let n: u32 = self.rooms[l..last].iter().map(|r| r.spots[v]).sum();
                x[at + v] = log1p(n);
            }
            let cells: u32 = self.rooms[l..last]
                .iter()
                .map(|r| r.any.iter().map(|x| x.count_ones()).sum::<u32>())
                .sum();
            x[at + 10] = cells as f32 / 40.0;
        }
        x[FEATURES - 1] = self.placed as f32 / 20.0;
        x
    }

    /// The part of the window the evaluator looks at: the ground and one
    /// cell around it, as (first row, rows, first column, columns).
    pub fn frame(&self) -> (usize, usize, usize, usize) {
        let g = &self.levels[0];
        if g.tiles == 0 {
            return (SIDE / 2, 1, SIDE / 2, 1);
        }
        let all = g.filled.iter().fold(0, |a, b| a | b);
        let (l, r) = (all.trailing_zeros(), 31 - all.leading_zeros());
        let (r0, r1) = (g.lo.saturating_sub(1), (g.hi + 1).min(SIDE));
        let (c0, c1) = (l.saturating_sub(1) as usize, (r as usize + 2).min(SIDE));
        (r0, r1 - r0, c0, c1 - c0)
    }

    /// Channel `ch` of the picture, one word per row of the window.
    pub fn channel(&self, ch: usize) -> &[u32] {
        let rows = if ch < 3 * FILLED {
            let level = &self.levels[ch / 3];
            match ch % 3 {
                0 => &level.filled,
                1 => &level.right,
                _ => &level.down,
            }
        } else {
            let k = ch - 3 * FILLED;
            &self.rooms[k / 10 + 1].of[k % 10]
        };
        &rows[..SIDE]
    }

    /// Whether channel `ch` can have any cell set.
    pub fn has(&self, ch: usize) -> bool {
        if ch < 3 * FILLED {
            self.levels[ch / 3].tiles > 0
        } else {
            let k = ch - 3 * FILLED;
            self.rooms[k / 10 + 1].spots[k % 10] > 0
        }
    }
}

/// `ln(1 + n) / 4`, from a table for the counts that come up.
fn log1p(n: u32) -> f32 {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    let t = TABLE.get_or_init(|| (0..1024).map(|n| (n as f32).ln_1p() / 4.0).collect());
    t.get(n as usize)
        .copied()
        .unwrap_or_else(|| (n as f32).ln_1p() / 4.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::shuffled_tiles;
    use crate::learn::{features, left_after};
    use crate::rng::Rng;
    use crate::strategies::Strategy;

    /// Positions from quick games: (board, tile to place).
    fn positions(games: u64) -> Vec<(Board, u8)> {
        let low = Strategy::from_name("low_to_base").unwrap();
        let up = Strategy::from_name("go_up_randomly").unwrap();
        let mut out = Vec::new();
        for g in 0..games {
            let mut rng = Rng::new(40 + g);
            let mut board = Board::new();
            let player = if g % 3 == 0 { &up } else { &low };
            for v in shuffled_tiles(&mut rng) {
                let (a, b, c, d) = board.layer_bbox(0).unwrap_or_default();
                if (b - a).max(d - c) >= 22 {
                    break; // too long for the window
                }
                out.push((board.clone(), v));
                let mv = player.choose(&board, v, &mut rng);
                board.place(v, mv).unwrap();
            }
        }
        out
    }

    /// Spots per level and value, and cells with room per level, by trying
    /// every position against the rules.
    fn by_the_rules(board: &Board, left: &[u8; 10]) -> ([[u32; 10]; LEVELS], [u32; LEVELS]) {
        let mut owner = std::collections::HashMap::new();
        for (k, p) in board.pieces().iter().enumerate() {
            for (r, c) in shape(p.value, p.mv.rot).cells() {
                owner.insert((p.mv.layer, p.mv.i + r, p.mv.j + c), k);
            }
        }
        let mut spots = [[0; 10]; LEVELS];
        let mut room = vec![std::collections::HashSet::new(); LEVELS];
        for l in 1..LEVELS {
            let Some((a, b, c, d)) = board.layer_bbox(l - 1) else {
                break;
            };
            for v in (0..10u8).filter(|&v| left[v as usize] > 0) {
                for rot in 0..4 {
                    for i in a..=b {
                        for j in c..=d {
                            let cells: Vec<_> =
                                shape(v, rot).cells().map(|(r, c)| (i + r, j + c)).collect();
                            let on: Option<Vec<_>> = cells
                                .iter()
                                .map(|&(i, j)| owner.get(&(l - 1, i, j)))
                                .collect();
                            let free = cells.iter().all(|&(i, j)| !owner.contains_key(&(l, i, j)));
                            if free && on.is_some_and(|o| o.iter().any(|k| k != &o[0])) {
                                spots[l][v as usize] += 1;
                                room[l].extend(cells);
                            }
                        }
                    }
                }
            }
        }
        (spots, std::array::from_fn(|l| room[l].len() as u32))
    }

    #[test]
    fn counts_every_spot_after_every_move() {
        for (mut board, v) in positions(6).into_iter().step_by(3) {
            let left = left_after(&board, v);
            let before = Scene::new(&board, &left);
            let mut scene = before.clone();
            let mut last = None;
            for mv in board.find_valid_moves(v).into_iter().step_by(5) {
                scene.after(&before, last, v, mv);
                last = Some(mv.layer);
                board.place(v, mv).unwrap();
                let (spots, room) = by_the_rules(&board, &left);
                for l in 1..LEVELS {
                    assert_eq!(scene.rooms[l].spots, spots[l], "{v} {mv:?} level {l}");
                    let any = scene.rooms[l]
                        .any
                        .iter()
                        .map(|x| x.count_ones())
                        .sum::<u32>();
                    assert_eq!(any, room[l]);
                }
                assert_eq!(scene.summary(), features(&board, &left).summary);
                board.undo();
            }
        }
    }

    #[test]
    fn an_updated_scene_pictures_what_a_fresh_one_does() {
        for (mut board, v) in positions(3) {
            let left = left_after(&board, v);
            let before = Scene::new(&board, &left);
            let mut scene = before.clone();
            let mut last = None;
            for mv in board.find_valid_moves(v).into_iter().step_by(7) {
                scene.after(&before, last, v, mv);
                last = Some(mv.layer);
                board.place(v, mv).unwrap();
                let fresh = Scene::new(&board, &left);
                let (a, h, c, w) = scene.frame();
                let (a2, h2, c2, w2) = fresh.frame();
                assert_eq!((h, w), (h2, w2));
                for ch in 0..CHANNELS {
                    for r in 0..h {
                        let bits = |s: &Scene, a: usize, c: usize| {
                            (s.channel(ch)[a + r] as u64 >> c) & ((1 << w) - 1)
                        };
                        assert_eq!(bits(&scene, a, c), bits(&fresh, a2, c2), "channel {ch}");
                    }
                    if !scene.has(ch) {
                        assert!(scene.channel(ch).iter().all(|&x| x == 0));
                    }
                }
                board.undo();
            }
        }
    }

    #[test]
    fn highest_is_the_highest_legal_level() {
        for (board, _) in positions(9) {
            if board.pieces().is_empty() {
                continue;
            }
            let scene = Scene::new(&board, &[1; 10]);
            for v in 0..10u8 {
                let moves = board.find_valid_moves(v);
                let top = moves.iter().map(|m| m.layer).max().unwrap();
                assert_eq!(scene.highest(v), top, "{v}\n{board}");
            }
        }
    }
}
