//! How many points the tiles still to come can still earn, estimated from
//! the room the stack offers them: an evaluation for the game with the order
//! unknown.
//!
//! Which tiles are still to come is known exactly (two of each value, minus
//! those placed); only their order isn't. So the estimate assigns each of
//! them to a level, worth `value × level`:
//!
//! - **Room on each level.** A spot for a tile above the ground is one where
//!   it would be fully supported, rest on at least two tiles and cover
//!   nothing on its level ([`Board::for_each_spot_above_ground`]; it needn't
//!   touch a tile on its level yet, since tiles still to come can). A level's
//!   room is the cells some spot of a tile still to come covers, and a tile
//!   can go on a level only if it has a spot there.
//! - **The assignment.** Highest values first, each to the highest level
//!   with room for it (using up its area there), or else the ground.
//!
//! It ignores the order of the tiles (a 9 may come before there is room for
//! it), so it is optimistic, and [`crate::strategies::Strategy::Matching`]
//! counts it at less than face value. Tiles on the same level compete for
//! the same cells only through their area. Counting room that tiles still
//! to come would make for the level above them (a fraction of their area,
//! open to any tile) did worse in `arena` at every fraction tried, so only
//! room that exists now counts.

use crate::board::{Board, Move, DEPTH, HEIGHT};
use crate::piece::shape;

/// Tiles still to come after `board`'s: counts of each value.
pub fn to_come(board: &Board) -> [u8; 10] {
    let mut left = [2u8; 10];
    for p in board.pieces() {
        left[p.value as usize] = left[p.value as usize].saturating_sub(1);
    }
    left
}

/// Points the tiles `left` could still earn on `board` (see the module).
pub fn estimate(board: &Board, left: &[u8; 10]) -> f64 {
    // Which values have a spot on each level, and the cells those spots cover.
    let mut fits = [[false; 10]; DEPTH];
    let mut room = [[0u128; HEIGHT]; DEPTH];
    for v in (0..10u8).filter(|&v| left[v as usize] > 0) {
        board.for_each_spot_above_ground(v, |m| {
            fits[m.layer][v as usize] = true;
            for (r, row) in shape(v, m.rot).rows.iter().enumerate() {
                room[m.layer][m.i + r] |= (*row as u128) << m.j;
            }
        });
    }
    let mut free: Vec<u32> = room
        .iter()
        .map(|rows| rows.iter().map(|r| r.count_ones()).sum())
        .collect();
    // Highest values first, each to the highest level with room for it.
    let mut points = 0;
    for v in (0..10u8).rev() {
        let area = shape(v, 0).tiles;
        for _ in 0..left[v as usize] {
            if let Some(level) = (1..DEPTH)
                .rev()
                .find(|&l| fits[l][v as usize] && free[l] >= area)
            {
                free[level] -= area;
                points += v as usize * level;
            }
        }
    }
    points as f64
}

/// For each move of `value`, its points now plus `weight` × the estimate of
/// what the tiles still to come can earn after it.
pub fn worths(board: &Board, value: u8, moves: &[Move], weight: f64) -> Vec<f64> {
    let mut left = to_come(board);
    left[value as usize] = left[value as usize].saturating_sub(1);
    let mut b = board.clone();
    moves
        .iter()
        .map(|&mv| {
            b.place(value, mv).expect("a legal move");
            let worth = (value as usize * mv.layer) as f64 + weight * estimate(&b, &left);
            b.undo();
            worth
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_left_is_worth_nothing() {
        let mut b = Board::new();
        b.place(5, Board::center_move()).unwrap();
        assert_eq!(estimate(&b, &[0; 10]), 0.0);
    }

    #[test]
    fn room_above_two_tiles_is_worth_points() {
        let mut b = Board::new();
        b.place(0, Board::center_move()).unwrap();
        let c = Board::center_move();
        b.place(0, Move::new(0, c.i, c.j + 3, 0)).unwrap();
        let left = to_come(&b);
        assert_eq!(left[0], 0);
        // Tiles that fit across the two 0s score on level 1, at most all
        // of them there.
        let worth = estimate(&b, &left);
        assert!(worth > 0.0);
        let all: usize = (0..10).map(|v| v * left[v] as usize).sum();
        assert!(worth <= all as f64);
        // A lone tile on the ground holds nothing up.
        let mut one = Board::new();
        one.place(0, Board::center_move()).unwrap();
        assert_eq!(estimate(&one, &to_come(&one)), 0.0);
    }
}
