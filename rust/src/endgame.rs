//! Playing the last tiles perfectly: the best expected score over every spot
//! for every tile, in every order they can still come.
//!
//! Nothing is left out by judgement, only what provably can't be better. A
//! tile on level L can be of use to later ones on L (to touch) and on L + 1
//! (to rest on), and otherwise only be in their way. So the tiles to come do
//! no better after it than if it weren't there and, instead, any one of them
//! could go on L + 1 for free, and then the next on L + 2: a *floor* that
//! rises when it is used. That is worked out once per level, with one tile
//! fewer to place, and rules out most low spots, and then most draws after
//! the others.
//!
//! The one limit: tiles stay in a window 32 cells wide around the stack, so
//! the ground can't be built more than a tile or two further out.

use crate::board::{Board, Move};
use crate::sight::{masks, Level, Mask, EMPTY, LEVELS, SIDE};

/// Rounding in sums of averages.
const TINY: f64 = 1e-9;

/// The stack in a window, to place tiles on and take them back.
struct Stack {
    levels: [Level; LEVELS],
    top: isize,
    edge: isize,
}

impl Stack {
    /// The tiles of `board`; None if they reach too near the window's edge
    /// to put another tile anywhere around them.
    fn new(board: &Board) -> Option<Stack> {
        let (a, b, c, d) = board.layer_bbox(0)?;
        let half = (SIDE / 2) as isize;
        let mut stack = Stack {
            levels: [EMPTY; LEVELS],
            top: ((a + b) / 2) as isize - half,
            edge: ((c + d) / 2) as isize - half,
        };
        if (b - a).max(d - c) + 11 > SIDE {
            return None;
        }
        for p in board.pieces() {
            let (i, j) = (p.mv.i as isize, p.mv.j as isize);
            stack
                .levels
                .get_mut(p.mv.layer)?
                .add(p.value, p.mv.rot, i - stack.top, j - stack.edge);
        }
        Some(stack)
    }

    /// The columns where a tile shaped `mask` can go on level `l` with its
    /// first row on `i`.
    #[inline(always)]
    fn spots(&self, l: usize, mask: &Mask, i: usize) -> u32 {
        let level = &self.levels[l];
        let (mut ok, mut touch) = (u32::MAX, 0u32);
        for &(r, c) in &mask.cells {
            let (at, f) = (i + r, &level.filled);
            ok &= !(f[at] >> c);
            let up = if at > 0 { f[at - 1] } else { 0 };
            touch |= (up | f[at + 1] | (f[at] << 1) | (f[at] >> 1)) >> c;
        }
        if level.tiles > 0 {
            ok &= touch;
        }
        if l == 0 {
            // Inside the window: no tile is more than four across.
            ok &= u32::MAX >> 3;
        }
        if l > 0 && ok != 0 {
            let below = &self.levels[l - 1];
            for &(r, c) in &mask.cells {
                ok &= below.filled[i + r] >> c;
            }
            if ok != 0 {
                let mut two = 0;
                for &(r, c) in &mask.h_pairs {
                    two |= below.right[i + r] >> c;
                }
                for &(r, c) in &mask.v_pairs {
                    two |= below.down[i + r] >> c;
                }
                ok &= two;
            }
        }
        ok
    }

    /// The rows a tile on level `l` can have its first row on.
    fn rows(&self, l: usize) -> std::ops::Range<usize> {
        if l == 0 {
            self.levels[0].lo.saturating_sub(4)..(self.levels[0].hi + 1).min(SIDE - 3)
        } else if self.levels[l - 1].tiles < 2 {
            0..0
        } else {
            self.levels[l - 1].lo..self.levels[l - 1].hi
        }
    }

    /// Whether `value` has a spot on level `l`, with its first row in `rows`.
    fn fits(&self, l: usize, value: u8, rows: std::ops::Range<usize>) -> bool {
        let mut masks = masks()[value as usize].iter();
        masks.any(|mask| rows.clone().any(|i| self.spots(l, mask, i) != 0))
    }

    /// The highest level up to `from` that `value` can go on.
    fn highest(&self, value: u8, from: usize) -> usize {
        let mut levels = (1..=from).rev();
        levels
            .find(|&l| self.fits(l, value, self.rows(l)))
            .unwrap_or(0)
    }

    /// Call `f` with the stack after each way to put `value` on level `l`,
    /// and that spot's rotation, row and column, until it returns false.
    fn each(
        &mut self,
        l: usize,
        value: u8,
        mut f: impl FnMut(&mut Stack, (usize, usize, u32)) -> bool,
    ) {
        for (rot, mask) in masks()[value as usize].iter().enumerate() {
            for i in self.rows(l) {
                let mut spots = self.spots(l, mask, i);
                while spots != 0 {
                    let j = spots.trailing_zeros();
                    spots &= spots - 1;
                    let was = self.levels[l];
                    self.levels[l].add(value, rot, i as isize, j as isize);
                    let on = f(self, (rot, i, j));
                    self.levels[l] = was;
                    if !on {
                        return;
                    }
                }
            }
        }
    }

    /// The most points to expect from `value`, in hand, and the tiles
    /// `left` after it, if one of them could go on level `floor` for free
    /// and the next one level higher (0: none). If that is no more than
    /// `enough`, the result may be too high, but not above `enough`.
    fn most(&mut self, value: u8, left: &mut [u8; 10], floor: usize, enough: f64) -> f64 {
        let to_come: u8 = left.iter().sum();
        let v = value as f64;
        let highest = self.highest(value, LEVELS - 1);
        if to_come == 0 {
            return v * highest.max(floor) as f64;
        }
        if to_come == 1 {
            let last = left.iter().position(|&n| n > 0).unwrap() as u8;
            return self.last_two(value, last, highest, floor, enough);
        }
        let (mut best, mut other) = (f64::MIN, f64::MIN);
        if floor > 0 {
            best = v * floor as f64 + self.later(left, (floor + 1).min(LEVELS - 1));
        }
        self.search(value, left, (highest, floor), enough, |_, worth, sure| {
            let to = if sure { &mut best } else { &mut other };
            *to = to.max(worth);
            best
        });
        best.max(other)
    }

    /// The most to expect from the tiles `left`, none in hand.
    fn later(&mut self, left: &mut [u8; 10], floor: usize) -> f64 {
        let to_come: u8 = left.iter().sum();
        let mut sum = 0.0;
        for u in 0..10u8 {
            let copies = left[u as usize];
            if copies > 0 {
                left[u as usize] -= 1;
                let worth = self.most(u, left, floor, f64::MIN);
                left[u as usize] += 1;
                sum += copies as f64 / to_come as f64 * worth;
            }
        }
        sum
    }

    /// Look into every spot for `value` that could be worth more than
    /// `enough` and than the best so far, which `found` returns. It is told
    /// the level and spot (None: all others on this level and below), what
    /// it is worth, and whether that is sure or only no more than that.
    fn search(
        &mut self,
        value: u8,
        left: &mut [u8; 10],
        (highest, floor): (usize, usize),
        enough: f64,
        mut found: impl FnMut(Option<(usize, (usize, usize, u32))>, f64, bool) -> f64,
    ) {
        let mut best = found(None, f64::MIN, false);
        for l in (0..=highest).rev() {
            let limits = self.limits(l, value, left, floor);
            let all = limits.0;
            if all <= best.max(enough) + TINY {
                found(None, all, false);
                return; // lower levels can do no better
            }
            self.each(l, value, |after, spot| {
                let (worth, sure) = after.judge(left, floor, &limits, best.max(enough));
                best = found(Some((l, spot)), worth, sure);
                best + TINY < all // nothing on this level beats that
            });
        }
    }

    /// The most `value` can be worth on level `l`, whatever the spot, and
    /// what each tile that can be next is worth after it at most.
    fn limits(&mut self, l: usize, value: u8, left: &[u8; 10], floor: usize) -> (f64, [f64; 10]) {
        let to_come = left.iter().sum::<u8>() as f64;
        let mut most = [0.0; 10];
        let mut all = value as f64 * l as f64;
        for u in (0..10u8).filter(|&u| left[u as usize] > 0) {
            let share = left[u as usize] as f64 / to_come;
            let mut rest = *left;
            rest[u as usize] -= 1;
            let raised = floor.max(l + 1).min(LEVELS - 1);
            most[u as usize] = self.most(u, &mut rest, raised, f64::MIN);
            all += share * most[u as usize];
        }
        (all, most)
    }

    /// What the tile just placed is worth, with `limits` for its level, and
    /// true; or, if that is no more than `enough`, a limit on it and false.
    fn judge(
        &mut self,
        left: &[u8; 10],
        floor: usize,
        (all, most): &(f64, [f64; 10]),
        enough: f64,
    ) -> (f64, bool) {
        let to_come = left.iter().sum::<u8>() as f64;
        let mut worth = *all;
        for u in (0..10u8).rev().filter(|&u| left[u as usize] > 0) {
            let share = left[u as usize] as f64 / to_come;
            let others = worth - share * most[u as usize];
            let need = (enough - others) / share;
            let mut rest = *left;
            rest[u as usize] -= 1;
            let draw = self.most(u, &mut rest, floor, need);
            worth = others + share * draw.min(most[u as usize]);
            if worth <= enough + TINY {
                return (worth, false);
            }
        }
        (worth, true)
    }

    /// [`Stack::most`] with one tile to come after `value`.
    fn last_two(&mut self, value: u8, last: u8, highest: usize, floor: usize, enough: f64) -> f64 {
        let (v, u) = (value as usize, last as usize);
        let points = |a: usize, b: usize| (v * a + u * b) as f64;
        if u == 0 {
            return points(highest.max(floor), 0);
        }
        let free = self.highest(last, LEVELS - 1);
        let mut best = match floor {
            0 => f64::MIN,
            _ => points(floor, free.max((floor + 1).min(LEVELS - 1))),
        };
        for l in (0..=highest).rev() {
            let all = points(l, free.max(floor).max((l + 1).min(LEVELS - 1)));
            if all <= best.max(enough) {
                return best.max(all);
            }
            if l < free.max(floor) {
                // Neither of use to the last tile nor in its way.
                if self.fits(l, value, self.rows(l)) {
                    return best.max(all);
                }
                continue;
            }
            // Where it goes if the only spots it had on this level are gone.
            let mut under = None;
            self.each(l, value, |after, (_, i, _)| {
                let near =
                    |r: std::ops::Range<usize>| r.start.max(i.saturating_sub(3))..r.end.min(i + 4);
                let up = l + 1 < LEVELS && after.fits(l + 1, last, near(after.rows(l + 1)));
                let to = if up {
                    l + 1
                } else if l > 0 && after.fits(l, last, after.rows(l)) {
                    l
                } else if l > free {
                    free
                } else {
                    *under.get_or_insert_with(|| after.highest(last, l.saturating_sub(1)))
                };
                best = best.max(points(l, to.max(floor)));
                best < all
            });
        }
        best
    }
}

/// The best spot for `value` with the tiles `left` to come after it, and the
/// points to expect from there to the end of the game, playing perfectly.
/// None if the stack sprawls too far. The time it takes grows about a
/// hundredfold with every tile to come: on a laptop's core, two take a few
/// milliseconds, three a quarter of a second on average and seven at most,
/// and four from a second to minutes.
pub fn best(board: &Board, value: u8, left: &[u8; 10]) -> Option<(Move, f64)> {
    let mut stack = Stack::new(board)?;
    let (top, edge) = (stack.top, stack.edge);
    let highest = stack.highest(value, LEVELS - 1);
    let mut best: Option<(Move, f64)> = None;
    stack.search(
        value,
        &mut left.clone(),
        (highest, 0),
        f64::MIN,
        |spot, worth, sure| {
            if let (Some((l, (rot, i, j))), true) = (spot, sure) {
                let (i, j) = (i as isize + top, j as isize + edge);
                best = Some((Move::new(l, i as usize, j as usize, rot), worth));
            }
            best.map_or(f64::MIN, |b| b.1)
        },
    );
    best
}

/// What `value` is worth at each of `moves` (legal ones): the points to
/// expect from there to the end of the game, playing perfectly, with the
/// tiles `left` to come after it. For a move worth no more than `enough`,
/// only some number that is no more than that either, which takes far less
/// time. None if the stack sprawls too far.
///
/// So the work of [`best`] can be shared out: rate a few likely moves first,
/// and then all others, in parts, with the best of those as `enough`.
pub fn rate(
    board: &Board,
    value: u8,
    left: &[u8; 10],
    moves: &[Move],
    enough: f64,
) -> Option<Vec<f64>> {
    let mut stack = Stack::new(board)?;
    let mut limits = [None; LEVELS];
    let rated = moves.iter().map(|m| {
        let l = m.layer;
        let limits = limits[l].get_or_insert_with(|| stack.limits(l, value, left, 0));
        if limits.0 <= enough + TINY {
            return limits.0.min(enough);
        }
        let was = stack.levels[l];
        let (i, j) = (m.i as isize - stack.top, m.j as isize - stack.edge);
        stack.levels[l].add(value, m.rot, i, j);
        let (worth, sure) = stack.judge(left, 0, limits, enough);
        stack.levels[l] = was;
        if sure {
            worth
        } else {
            worth.min(enough)
        }
    });
    Some(rated.collect())
}

/// The points to expect from the tiles `left` on `board`, drawn at random
/// and played perfectly. None if the stack sprawls too far.
pub fn expected(board: &Board, left: &[u8; 10]) -> Option<f64> {
    let mut stack = Stack::new(board)?;
    Some(stack.later(&mut left.clone(), 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::{solve, Memo};
    use crate::game::shuffled_tiles;
    use crate::rng::Rng;

    /// Against the solver that tries everything, on the real board.
    fn check(board: &mut Board, value: u8, left: &[u8; 10]) {
        let memo = Memo::new();
        let score = board.score() as f64;
        let (mv, worth) = best(board, value, left).unwrap();
        assert!(board.is_valid_move(value, mv));
        let mut most = f64::MIN;
        let moves = board.find_valid_moves(value);
        let rated = rate(board, value, left, &moves, f64::MIN).unwrap();
        let enough = worth - 1.5;
        let limited = rate(board, value, left, &moves, enough).unwrap();
        for (k, m) in moves.into_iter().enumerate() {
            board.place(value, m).unwrap();
            let then = solve(&memo, board, &mut left.clone()).expected - score;
            most = most.max(then);
            assert!((then - rated[k]).abs() < 1e-6, "{then} {}", rated[k]);
            if then > enough + 1e-6 {
                assert!((then - limited[k]).abs() < 1e-6, "{then} {}", limited[k]);
            } else {
                assert!(limited[k] <= enough + 1e-6, "{then} {}", limited[k]);
            }
            if m == mv {
                assert!((then - worth).abs() < 1e-6, "{then} {worth}");
                let points = value as f64 * mv.layer as f64;
                let rest = expected(board, left).unwrap();
                assert!((then - points - rest).abs() < 1e-6, "{then} {rest}");
            }
            board.undo();
        }
        assert!(
            (most - worth).abs() < 1e-6,
            "{value} {left:?}: {most} {worth}"
        );
    }

    /// A position with `placed` tiles, up when `up` in 4 and else low.
    fn position(deal: &[u8], placed: usize, up: usize, rng: &mut Rng) -> Board {
        let mut board = Board::new();
        for &v in &deal[..placed] {
            let moves = board.find_valid_moves(v);
            let high = moves.iter().map(|m| m.layer).max().unwrap();
            let to = if rng.below(4) < up { high } else { 0 };
            let some = moves.iter().filter(|m| m.layer == to);
            // Compact, so there is something to rest on.
            let most = some.clone().map(|&m| board.num_edges_touching(v, m)).max();
            let mut some: Vec<_> = some.collect();
            some.retain(|&&m| Some(board.num_edges_touching(v, m)) == most);
            board.place(v, *some[rng.below(some.len())]).unwrap();
        }
        board
    }

    fn count(tiles: &[u8]) -> [u8; 10] {
        let mut left = [0; 10];
        tiles.iter().for_each(|&v| left[v as usize] += 1);
        left
    }

    #[test]
    fn the_last_tiles_are_played_perfectly() {
        let mut rng = Rng::new(1);
        for k in 0..12 {
            let deal = shuffled_tiles(&mut rng);
            for more in 0..2 {
                let mut board = position(&deal, 19 - more, k % 4 + 1, &mut rng);
                check(&mut board, deal[19 - more], &count(&deal[20 - more..]));
            }
        }
        let deal = shuffled_tiles(&mut rng);
        let mut board = position(&deal, 17, 3, &mut rng);
        check(&mut board, deal[17], &count(&deal[18..]));
    }

    /// Short games, where everything can be tried further from the end.
    #[test]
    fn short_games_are_played_perfectly() {
        let mut rng = Rng::new(2);
        for (placed, more, times) in [(3, 2, 4), (6, 2, 3), (2, 3, 2)] {
            for k in 0..times {
                let deal = shuffled_tiles(&mut rng);
                let mut board = position(&deal, placed, k % 4 + 1, &mut rng);
                let left = count(&deal[placed + 1..placed + 1 + more]);
                check(&mut board, deal[placed], &left);
            }
        }
    }
}
