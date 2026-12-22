//! Readiness: is there a home ready for each big tile still to come?
//!
//! Any tile still to come could be the next one drawn, so what matters about
//! a board is not only the stack it could become but how high each big tile
//! could go if it arrived now. Strong human players keep landing pads ready
//! for the 8s and 9s and keep small tiles off them; this is that idea as a
//! number.
//!
//! For each tile still to come worth at least `min_value`, highest first, it
//! reserves the highest spot where the tile could rest above the ground
//! ([`Board::for_each_spot_above_ground`]: fully supported, on at least two
//! tiles, on no occupied cell) that overlaps no spot already reserved, so
//! two tiles never count the same pad. Readiness is what the reserved tiles
//! would score there: the sum of value × level (0 for a tile with no pad).

use crate::board::{Board, Move, DEPTH, HEIGHT, WIDTH};
use crate::matching;
use crate::piece::shape;

/// A spot's cells: (level, row, bits of that row).
type Cells = Vec<(usize, usize, u128)>;

fn cells(value: u8, mv: Move) -> Cells {
    shape(value, mv.rot)
        .rows
        .iter()
        .enumerate()
        .filter(|(_, &row)| row != 0)
        .map(|(r, &row)| (mv.layer, mv.i + r, (row as u128) << mv.j))
        .collect()
}

fn overlaps(a: &Cells, taken: &[Cells]) -> bool {
    taken.iter().any(|t| {
        t.iter().any(|&(l, r, bits)| {
            a.iter()
                .any(|&(l2, r2, b2)| l == l2 && r == r2 && bits & b2 != 0)
        })
    })
}

/// The pads reserved for the tiles `left` worth at least `min_value`, as
/// (value, spot), highest value first (see the module).
pub fn pads(board: &Board, left: &[u8; 10], min_value: u8) -> Vec<(u8, Move)> {
    let mut taken: Vec<Cells> = Vec::new();
    let mut out = Vec::new();
    for v in (min_value..10).rev() {
        let copies = left[v as usize] as usize;
        if copies == 0 {
            continue;
        }
        let mut spots: Vec<Move> = Vec::new();
        board.for_each_spot_above_ground(v, |m| spots.push(m));
        // Highest first; among equals, the order found (deterministic).
        spots.sort_by_key(|m| std::cmp::Reverse(m.layer));
        let mut placed = 0;
        for &m in &spots {
            if placed == copies {
                break;
            }
            let c = cells(v, m);
            if !overlaps(&c, &taken) {
                out.push((v, m));
                taken.push(c);
                placed += 1;
            }
        }
    }
    out
}

/// Readiness of `board` for the tiles `left` worth at least `min_value`:
/// what they would score on their [`pads`].
pub fn readiness(board: &Board, left: &[u8; 10], min_value: u8) -> f64 {
    readiness_above(board, left, min_value, 0)
}

/// [`readiness`], counting only the levels above `base`: a pad on level L
/// is worth value × (L - base), so pads at or below `base` (level 1 is
/// easy to come by) count for nothing.
pub fn readiness_above(board: &Board, left: &[u8; 10], min_value: u8, base: usize) -> f64 {
    pads(board, left, min_value)
        .iter()
        .map(|&(v, m)| (v as usize * m.layer.saturating_sub(base)) as f64)
        .sum()
}

/// How close level `level` is to holding a tile `value`: over every place
/// its footprint could go there without covering an occupied cell, the
/// largest share of it the level below already supports (1 for a complete
/// platform, though resting on a single tile would still not do).
pub fn platform(board: &Board, value: u8, level: usize) -> f64 {
    if level == 0 || level >= DEPTH || board.layer_is_empty(level - 1) {
        return 0.0;
    }
    let below = board.layer_rows(level - 1);
    let here = board.layer_rows(level);
    let (a, b, c, d) = board.layer_bbox(level - 1).unwrap();
    let mut best = 0u32;
    let area = shape(value, 0).tiles;
    for rot in 0..4 {
        let s = shape(value, rot);
        for i in a.saturating_sub(s.h - 1)..=b.min(HEIGHT - s.h) {
            for j in c.saturating_sub(s.w - 1)..=d.min(WIDTH - s.w) {
                let mut covered = 0;
                let mut free = true;
                for (r, &row) in s.rows.iter().enumerate().take(s.h) {
                    let m = (row as u128) << j;
                    if here[i + r] & m != 0 {
                        free = false;
                        break;
                    }
                    covered += (below[i + r] & m).count_ones();
                }
                if free && covered > best {
                    best = covered;
                    if best == area {
                        return 1.0;
                    }
                }
            }
        }
    }
    best as f64 / area as f64
}

/// Progress toward the next pad up for each tile `left` worth at least
/// `min_value` that already has a pad: value × [`platform`] one level above
/// it.
pub fn progress(board: &Board, left: &[u8; 10], min_value: u8) -> f64 {
    let pads = pads(board, left, min_value);
    let mut total = 0.0;
    for v in min_value..10 {
        let mut levels: Vec<usize> = pads
            .iter()
            .filter(|p| p.0 == v)
            .map(|p| p.1.layer)
            .collect();
        levels.resize(left[v as usize] as usize, 0);
        // Level 1 is easy to reach, and a platform there can be a single
        // big tile on the ground (no pad at all): count only levels 2 up.
        for l in levels.into_iter().filter(|&l| l >= 1) {
            total += v as f64 * platform(board, v, l + 1);
        }
    }
    total
}

/// For each move of `value`: its points now, plus `weight` × the readiness
/// after it for tiles worth at least `min_value`, plus `room` × the
/// [`matching`] estimate of what all the tiles still to come could earn.
pub fn worths(
    board: &Board,
    value: u8,
    moves: &[Move],
    weight: f64,
    min_value: u8,
    base: usize,
    room: f64,
    toward: f64,
) -> Vec<f64> {
    let mut left = matching::to_come(board);
    left[value as usize] = left[value as usize].saturating_sub(1);
    let mut b = board.clone();
    moves
        .iter()
        .map(|&mv| {
            b.place(value, mv).expect("a legal move");
            let mut worth = (value as usize * mv.layer) as f64;
            if weight != 0.0 {
                worth += weight * readiness_above(&b, &left, min_value, base);
            }
            if toward != 0.0 {
                worth += toward * progress(&b, &left, min_value);
            }
            if room != 0.0 {
                worth += room * matching::estimate(&b, &left);
            }
            b.undo();
            worth
        })
        .collect()
}

/// Settings for [`worths`].
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub weight: f64,
    pub min_value: u8,
    pub base: usize,
    pub room: f64,
    pub toward: f64,
}

/// One tile of lookahead over [`worths`]: the `top` moves it rates best are
/// each worth their points now plus, averaged over every value the next
/// tile could be (weighted by how many are left), the best worth of a reply
/// to it. Returns the indices of the best moves (ties broken as `worths`
/// would, by its order) and their lookahead worths.
pub fn lookahead(board: &Board, value: u8, moves: &[Move], w: Weights, top: usize) -> Vec<usize> {
    let now = worths(
        board,
        value,
        moves,
        w.weight,
        w.min_value,
        w.base,
        w.room,
        w.toward,
    );
    let mut order: Vec<usize> = (0..moves.len()).collect();
    order.sort_by(|&a, &b| now[b].total_cmp(&now[a]));
    order.truncate(top.max(1));
    let mut left = matching::to_come(board);
    left[value as usize] = left[value as usize].saturating_sub(1);
    let n: u32 = left.iter().map(|&c| c as u32).sum();
    if n == 0 || order.len() == 1 {
        return order[..1].to_vec();
    }
    let mut b = board.clone();
    let mut best = (f64::MIN, Vec::new());
    for &k in &order {
        b.place(value, moves[k]).expect("a legal move");
        let mut later = 0.0;
        for u in (0..10u8).filter(|&u| left[u as usize] > 0) {
            let replies = b.find_valid_moves(u);
            let r = worths(
                &b,
                u,
                &replies,
                w.weight,
                w.min_value,
                w.base,
                w.room,
                w.toward,
            );
            later +=
                left[u as usize] as f64 / n as f64 * r.iter().cloned().fold(f64::MIN, f64::max);
        }
        b.undo();
        let worth = (value as usize * moves[k].layer) as f64 + later;
        if worth > best.0 {
            best = (worth, vec![k]);
        } else if worth == best.0 {
            best.1.push(k);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_pads_on_a_lone_tile() {
        let mut b = Board::new();
        b.place(0, Board::center_move()).unwrap();
        assert_eq!(readiness(&b, &matching::to_come(&b), 8), 0.0);
    }

    #[test]
    fn two_tiles_wanting_one_pad_get_one() {
        // Two 0s side by side hold up an 8 or a 9 on level 1, but not both.
        let mut b = Board::new();
        let c = Board::center_move();
        b.place(0, c).unwrap();
        b.place(0, Move::new(0, c.i, c.j + 3, 0)).unwrap();
        let mut spots9 = 0;
        b.for_each_spot_above_ground(9, |_| spots9 += 1);
        let mut left = [0u8; 10];
        left[9] = 1;
        let one = readiness(&b, &left, 8);
        left[9] = 2;
        let two = readiness(&b, &left, 8);
        if spots9 > 0 {
            assert_eq!(one, 9.0);
            // The second 9 needs a pad that doesn't overlap the first.
            assert!(two == 9.0 || two == 18.0);
        } else {
            assert_eq!(one, 0.0);
        }
        // Readiness only counts the values asked for.
        assert_eq!(readiness(&b, &left, 10), 0.0);
    }

    #[test]
    fn a_platform_fills_up_as_tiles_go_down() {
        let mut b = Board::new();
        let c = Board::center_move();
        b.place(0, c).unwrap();
        let one = platform(&b, 9, 1);
        assert!(one > 0.0 && one <= 1.0);
        b.place(0, Move::new(0, c.i, c.j + 3, 0)).unwrap();
        assert!(platform(&b, 9, 1) >= one);
        // Nothing to build on above an empty level.
        assert_eq!(platform(&b, 9, 2), 0.0);
        assert_eq!(platform(&b, 9, 0), 0.0);
    }

    #[test]
    fn pads_never_overlap() {
        let mut rng = crate::Rng::new(11);
        let s = crate::Strategy::from_name("low_to_base").unwrap();
        for _ in 0..10 {
            let mut b = Board::new();
            for v in crate::game::shuffled_tiles(&mut rng).into_iter().take(12) {
                let mv = s.choose(&b, v, &mut rng);
                b.place(v, mv).unwrap();
            }
            let left = [2u8; 10];
            let p = pads(&b, &left, 6);
            assert!(p.len() <= 8);
            for (k, &(v, m)) in p.iter().enumerate() {
                // Each pad is a real spot, and shares no cell with another.
                let mut real = false;
                b.for_each_spot_above_ground(v, |s| real |= s == m);
                assert!(real);
                let others: Vec<Cells> = p
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != k)
                    .map(|(_, &(w, n))| cells(w, n))
                    .collect();
                assert!(!overlaps(&cells(v, m), &others));
            }
        }
    }
}
