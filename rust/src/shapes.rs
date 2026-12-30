//! Learned values for small shapes, as Othello and Go programs have.
//!
//! What a level's outline is worth is hard to put in a rule, but it is made
//! of small pieces that come back in every game. So every small window of
//! the stack is looked up in a table that says what its shape is worth, and
//! a move is worth the shapes it makes less those it ends. There are three
//! kinds of window:
//!
//! - **Outlines**: 3x3 cells of a level, filled or not; and of its open
//!   part, the cells that nothing covers yet, where the next level goes.
//! - **Seams**: 2x2 open cells and the borders between tiles among them, as
//!   a tile above must rest on two.
//! - **Fits**: 2x3 cells of a level over the one below: nothing below, open,
//!   or filled.
//!
//! The levels have tables of their own, the highest sharing the last. A
//! shape and the same shape turned are one (tiles can't be flipped, so
//! mirrored shapes are not). Each has two values, which count in proportion
//! to the share of the tiles still to come and to its square.
//!
//! [`Spots`] is one more table, not of shapes but of what they are for: what
//! it is worth that a tile still to come has spots on a level.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::board::Move;
use crate::piece::shape;
use crate::sight::{Scene, LEVELS, SIDE};

/// Tables per kind: filled and open outlines on levels 0 to 3 and up; seams
/// on open levels 0 to 3 and up; fits on levels 1 to 3 and up.
const TABLES: [usize; 3] = [8, 4, 3];
/// Patterns of each kind, before turns are taken as one.
const PATTERNS: [usize; 3] = [512, 256, 729];

/// The number of each pattern's class, by kind, and how many classes.
struct Classes {
    of: [Vec<u16>; 3],
    count: [usize; 3],
}

/// A quarter turn of a 3x3 window (bit 3 × row + column).
fn turn_outline(p: usize) -> usize {
    (0..9)
        .filter(|b| p >> b & 1 == 1)
        .map(|b| 1 << (b % 3 * 3 + 2 - b / 3))
        .sum()
}

/// A quarter turn of a 2x2 window: cells a b / c d are bits 0 to 3, the
/// borders between ab, cd, ac and bd bits 4 to 7.
fn turn_seams(p: usize) -> usize {
    const TO: [usize; 8] = [1, 3, 0, 2, 7, 6, 4, 5];
    (0..8).filter(|b| p >> b & 1 == 1).map(|b| 1 << TO[b]).sum()
}

/// A half turn of a 2x3 window of base 3 digits; quarter turns are looked up
/// as windows standing up.
fn turn_fits(p: usize) -> usize {
    let mut digits = [0; 6];
    let mut rest = p;
    for d in &mut digits {
        (*d, rest) = (rest % 3, rest / 3);
    }
    digits.iter().fold(0, |v, d| v * 3 + d)
}

fn classes() -> &'static Classes {
    static CLASSES: OnceLock<Classes> = OnceLock::new();
    CLASSES.get_or_init(|| {
        let turns: [fn(usize) -> usize; 3] = [turn_outline, turn_seams, turn_fits];
        let mut count = [0; 3];
        let of = std::array::from_fn(|kind| {
            // By the smallest of its turns, numbered as they come up.
            let mut numbers = HashMap::new();
            let class = |p: usize| {
                let turned = std::iter::successors(Some(p), |&q| Some(turns[kind](q)));
                let least = turned.take(4).min().unwrap();
                let next = numbers.len() as u16;
                *numbers.entry(least).or_insert(next)
            };
            let of: Vec<u16> = (0..PATTERNS[kind]).map(class).collect();
            count[kind] = numbers.len();
            of
        });
        Classes { of, count }
    })
}

/// The values of all shapes.
#[derive(Clone, Debug, PartialEq)]
pub struct Shapes {
    /// By kind, then table and pattern: the two values.
    values: [Vec<[f32; 2]>; 3],
}

/// The values at one point of the game, for looking up.
pub struct Now {
    values: [Vec<f32>; 3],
}

impl Shapes {
    /// Values as [`Shapes::to_text`] writes them.
    pub fn from_text(text: &str) -> Option<Shapes> {
        let classes = classes();
        let mut lines = text.lines();
        let mut values: [Vec<[f32; 2]>; 3] = Default::default();
        for kind in 0..3 {
            for _ in 0..TABLES[kind] {
                let line = lines.next()?;
                let x: Option<Vec<f32>> = line.split_whitespace().map(|x| x.parse().ok()).collect();
                let x = x.filter(|x| x.len() == 2 * classes.count[kind])?;
                let of = classes.of[kind].iter().map(|&c| c as usize);
                values[kind].extend(of.map(|c| [x[2 * c], x[2 * c + 1]]));
            }
        }
        lines.next().is_none().then_some(Shapes { values })
    }

    /// A line per table, with the two values of every class of shapes.
    pub fn to_text(&self) -> String {
        let classes = classes();
        let mut out = String::new();
        for kind in 0..3 {
            for table in self.values[kind].chunks_exact(PATTERNS[kind]) {
                let mut x = vec![[0.0; 2]; classes.count[kind]];
                for (value, &class) in table.iter().zip(&classes.of[kind]) {
                    x[class as usize] = *value;
                }
                let words: Vec<String> = x.iter().flatten().map(|x| x.to_string()).collect();
                out += &(words.join(" ") + "\n");
            }
        }
        out
    }

    /// The values with `fade`, the share of the tiles still to come.
    pub fn at(&self, fade: f64) -> Now {
        let (a, b) = (fade as f32, (fade * fade) as f32);
        let at = |x: &Vec<[f32; 2]>| x.iter().map(|v| v[0] * a + v[1] * b).collect();
        Now {
            values: std::array::from_fn(|kind| at(&self.values[kind])),
        }
    }
}

/// Values of having spots, for each tile on levels 1 to [`HIGH`]: for the
/// logarithm of how many there are, and for any at all; then the same again
/// in proportion to the share of the tiles still to come. A tile counts by
/// how likely it is to be the next.
#[derive(Clone, Debug, PartialEq)]
pub struct Spots {
    /// Four tables by tile and level.
    values: Vec<f32>,
}

/// The highest level [`Spots`] has values for.
const HIGH: usize = 5;

impl Spots {
    /// Values as [`Spots::to_text`] writes them.
    pub fn from_text(line: &str) -> Option<Spots> {
        let values: Option<Vec<f32>> = line.split_whitespace().map(|x| x.parse().ok()).collect();
        let values = values.filter(|x| x.len() == 4 * 10 * HIGH)?;
        Some(Spots { values })
    }

    /// All values on one line.
    pub fn to_text(&self) -> String {
        let words: Vec<String> = self.values.iter().map(|x| x.to_string()).collect();
        words.join(" ") + "\n"
    }

    /// What the spots of the tiles to come, `left` of each, are worth in
    /// `scene`, with `fade` the share of the tiles still to come.
    pub fn worth(&self, scene: &Scene, left: &[u8; 10], fade: f64) -> f64 {
        let to_come: u8 = left.iter().sum();
        let size = 10 * HIGH;
        let mut sum = 0.0;
        for v in (0..10).filter(|&v| left[v] > 0) {
            let mut each = 0.0;
            for l in 1..=HIGH {
                let spots = scene.spots(l, v as u8);
                if spots == 0 {
                    continue;
                }
                let at = v * HIGH + l - 1;
                let value = |table: usize| {
                    self.values[table * size + at] as f64
                        + self.values[(table + 2) * size + at] as f64 * fade
                };
                each += f64::from(spots).ln_1p() * value(0) + value(1);
            }
            sum += each * left[v] as f64 / to_come as f64;
        }
        sum
    }
}

/// Up to five rows of a level around a tile, with a border.
type Part = [u64; 8];

/// Rows `top - 2 ..` of `rows`, shifted so that column `edge - 2` is bit 0.
fn part(rows: &[u32], top: isize, edge: isize) -> Part {
    std::array::from_fn(|r| {
        let row = top - 2 + r as isize;
        let x = match usize::try_from(row) {
            Ok(row) if row < SIDE => rows[row] as u64,
            _ => 0,
        };
        match edge - 2 {
            e if e >= 0 => x >> e & 0xff,
            e => x << -e & 0xff,
        }
    })
}

impl Now {
    /// The shapes that placing `value` at `mv` makes of `scene`, less those
    /// it ends. `mv` is on a level below [`LEVELS`].
    pub fn worth(&self, scene: &Scene, value: u8, mv: Move) -> f64 {
        let mut sum = 0.0;
        changes(scene, value, mv, |kind, was, now| {
            sum += self.values[kind][now] - self.values[kind][was];
        });
        sum as f64
    }
}

/// Call `each` for every window that placing `value` at `mv` changes, with
/// its kind and what it was and is now: its table's start plus the pattern.
#[inline(always)]
fn changes(scene: &Scene, value: u8, mv: Move, mut each: impl FnMut(usize, usize, usize)) {
    let l = mv.layer;
    let (i, j) = scene.window(mv);
    let s = shape(value, mv.rot);
    let mut tile: Part = [0; 8];
    for r in 0..s.h {
        tile[r + 2] = (s.rows[r] as u64) << 2;
    }
    // Rows and columns 2.. of the part hold the tile, 2 around it.
    let (h, w) = (s.h + 2, s.w + 2);
    let get = |l: usize| part(scene.filled(l), i, j);
    let level = get(l);
    let above = if l + 1 < LEVELS { get(l + 1) } else { [0; 8] };
    let or = |a: &Part, b: &Part| -> Part { std::array::from_fn(|r| a[r] | b[r]) };
    let less = |a: &Part, b: &Part| -> Part { std::array::from_fn(|r| a[r] & !b[r]) };
    let mut outlines = |group: usize, was: &Part, now: &Part| {
        let start = group * PATTERNS[0];
        for r in 1..=h {
            for c in 0..w {
                let at = |x: &Part| {
                    let row = |r: usize| (x[r] >> c & 7) as usize;
                    row(r - 1) | row(r) << 3 | row(r + 1) << 6
                };
                let (a, b) = (at(was), at(now));
                if a != b {
                    each(0, start + a, start + b);
                }
            }
        }
    };
    let level_now = or(&level, &tile);
    let open = less(&level, &above);
    let open_now = or(&open, &tile);
    outlines(l.min(3), &level, &level_now);
    outlines(4 + l.min(3), &open, &open_now);
    // The level below, and what is open of it before and after.
    let under = (l > 0).then(|| {
        let below = get(l - 1);
        (below, less(&below, &level), less(&below, &level_now))
    });
    if let Some((_, open, open_now)) = &under {
        outlines(4 + (l - 1).min(3), open, open_now);
    }

    let mut seams = |l: usize, was: &Part, now: &Part, fresh: bool| {
        let start = l.min(3) * PATTERNS[1];
        let (right, down) = scene.seams(l);
        let (right, down) = (part(right, i, j), part(down, i, j));
        // The tile's own borders with its neighbours are new.
        let (mut right_now, mut down_now) = (right, down);
        if fresh {
            for r in 0..8 {
                let (t, o) = (tile[r], level[r]);
                right_now[r] |= t & (o >> 1) | o & (t >> 1);
                if r + 1 < 8 {
                    down_now[r] |= t & level[r + 1] | o & tile[r + 1];
                }
            }
        }
        for r in 1..=h {
            for c in 1..=w {
                let at = |x: &Part, right: &Part, down: &Part| {
                    let (a, b) = ((x[r] >> c & 3) as usize, (x[r + 1] >> c & 3) as usize);
                    let mut p = a | b << 2;
                    p |= ((right[r] >> c & 1) as usize & a & a >> 1) << 4;
                    p |= ((right[r + 1] >> c & 1) as usize & b & b >> 1) << 5;
                    p | ((down[r] >> c & 3) as usize & a & b) << 6
                };
                let (a, b) = (at(was, &right, &down), at(now, &right_now, &down_now));
                if a != b {
                    each(1, start + a, start + b);
                }
            }
        }
    };
    seams(l, &open, &open_now, true);
    if let Some((_, open, open_now)) = &under {
        seams(l - 1, open, open_now, false);
    }

    // Two rows of digits: 1 where it is open, 2 where it is filled.
    let mut fits = |l: usize, below: (&Part, &Part), level: (&Part, &Part)| {
        let start = (l - 1).min(2) * PATTERNS[2];
        let at = |below: &Part, level: &Part, r: usize, c: usize| match (
            level[r] >> c & 1,
            below[r] >> c & 1,
        ) {
            (1, _) => 2usize,
            (_, b) => b as usize,
        };
        let mut digits = [[[0usize; 8]; 8]; 2];
        for r in 0..8 {
            for c in 0..8 {
                digits[0][r][c] = at(below.0, level.0, r, c);
                digits[1][r][c] = at(below.1, level.1, r, c);
            }
        }
        // Lying down, then standing up; only those that touch the tile.
        for r in 1..=h {
            for c in 0..w {
                let at = |d: &[[usize; 8]; 8]| {
                    let row = |r: usize| d[r][c] + 3 * d[r][c + 1] + 9 * d[r][c + 2];
                    row(r) + 27 * row(r + 1)
                };
                let (a, b) = (at(&digits[0]), at(&digits[1]));
                if a != b {
                    each(2, start + a, start + b);
                }
            }
        }
        for r in 0..h {
            for c in 1..=w {
                let at = |d: &[[usize; 8]; 8]| {
                    let col = |c: usize| d[r + 2][c] + 3 * d[r + 1][c] + 9 * d[r][c];
                    col(c) + 27 * col(c + 1)
                };
                let (a, b) = (at(&digits[0]), at(&digits[1]));
                if a != b {
                    each(2, start + a, start + b);
                }
            }
        }
    };
    if l + 1 < LEVELS {
        fits(l + 1, (&level, &level_now), (&above, &above));
    }
    if let Some((below, ..)) = &under {
        fits(l, (below, below), (&level, &level_now));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::game::shuffled_tiles;
    use crate::learn::left_after;
    use crate::rng::Rng;

    fn random(rng: &mut Rng) -> Shapes {
        let mut value = || rng.below(2001) as f32 / 1000.0 - 1.0;
        let classes = classes();
        let mut text = String::new();
        for kind in 0..3 {
            for _ in 0..TABLES[kind] {
                // Empty windows, class 0, are worth nothing.
                let x: Vec<String> = (0..2 * classes.count[kind])
                    .map(|k| if k < 2 { 0.0 } else { value() }.to_string())
                    .collect();
                text += &(x.join(" ") + "\n");
            }
        }
        let shapes = Shapes::from_text(&text).unwrap();
        assert_eq!(shapes.to_text(), text);
        shapes
    }

    /// Every window of the whole stack looked up, one cell at a time.
    fn whole(now: &Now, scene: &Scene) -> f64 {
        let filled = |l: usize, r: isize, c: isize| {
            let inside = (0..32).contains(&r) && (0..32).contains(&c) && l < LEVELS;
            inside && scene.filled(l)[r as usize] >> c & 1 == 1
        };
        let open = |l: usize, r: isize, c: isize| filled(l, r, c) && !filled(l + 1, r, c);
        let mut sum = 0.0;
        for l in 0..LEVELS {
            for r in -3..33 {
                for c in -3..33 {
                    let (mut a, mut b) = (0, 0);
                    for k in 0..9 {
                        let (y, x) = (r + k / 3, c + k % 3);
                        a |= (filled(l, y, x) as usize) << k;
                        b |= (open(l, y, x) as usize) << k;
                    }
                    sum += now.values[0][l.min(3) * 512 + a] as f64;
                    sum += now.values[0][(4 + l.min(3)) * 512 + b] as f64;
                    let o = |y: isize, x: isize| open(l, r + y, c + x);
                    let seam = |of: usize, y: isize, x: isize| {
                        let rows = [scene.seams(l).0, scene.seams(l).1][of];
                        rows[(r + y) as usize] >> (c + x) & 1 == 1
                    };
                    let both = |of: usize, a: (isize, isize), b: (isize, isize)| {
                        o(a.0, a.1) && o(b.0, b.1) && seam(of, a.0, a.1)
                    };
                    let bits = [
                        o(0, 0),
                        o(0, 1),
                        o(1, 0),
                        o(1, 1),
                        both(0, (0, 0), (0, 1)),
                        both(0, (1, 0), (1, 1)),
                        both(1, (0, 0), (1, 0)),
                        both(1, (0, 1), (1, 1)),
                    ];
                    let p: usize = (0..8).map(|k| (bits[k] as usize) << k).sum();
                    sum += now.values[1][l.min(3) * 256 + p] as f64;
                    if l > 0 {
                        let at = |y: isize, x: isize| match filled(l, r + y, c + x) {
                            true => 2,
                            false => filled(l - 1, r + y, c + x) as usize,
                        };
                        let lying = [at(0, 0), at(0, 1), at(0, 2), at(1, 0), at(1, 1), at(1, 2)];
                        let standing = [at(2, 0), at(1, 0), at(0, 0), at(2, 1), at(1, 1), at(0, 1)];
                        for window in [lying, standing] {
                            let p = window.iter().rev().fold(0, |v, d| v * 3 + d);
                            sum += now.values[2][(l - 1).min(2) * 729 + p] as f64;
                        }
                    }
                }
            }
        }
        sum
    }

    #[test]
    fn turned_shapes_are_one() {
        let c = classes();
        assert_eq!(c.count, [140, 70, 378]);
        for p in 0..512 {
            assert_eq!(c.of[0][p], c.of[0][turn_outline(p)]);
        }
        for p in 0..256 {
            assert_eq!(c.of[1][p], c.of[1][turn_seams(p)]);
        }
        // Three cells in one corner of the window or in the next; and an S
        // of four, which isn't its mirror image turned.
        assert_eq!(c.of[0][0b001_011], c.of[0][0b100_110]);
        assert_ne!(c.of[0][0b011_110], c.of[0][0b110_011]);
    }

    #[test]
    fn a_move_is_worth_what_it_changes() {
        let mut rng = Rng::new(5);
        let shapes = random(&mut rng);
        for _ in 0..4 {
            let mut board = Board::new();
            for v in shuffled_tiles(&mut rng) {
                let left = left_after(&board, v);
                let now = shapes.at(0.6);
                let before = Scene::new(&board, &left);
                let was = whole(&now, &before);
                let moves = board.find_valid_moves(v);
                for _ in 0..4 {
                    let mv = moves[rng.below(moves.len())];
                    let mut after = before.clone();
                    after.after(&before, None, v, mv);
                    let (a, b) = (now.worth(&before, v, mv), whole(&now, &after) - was);
                    assert!((a - b).abs() < 1e-3, "{v} at {mv:?}: {a} {b}");
                }
                // Compact play, going up when it can.
                let up = moves
                    .iter()
                    .max_by_key(|&&m| (m.layer, board.num_edges_touching(v, m), rng.below(100)));
                board.place(v, *up.unwrap()).unwrap();
            }
        }
    }
}
