//! The num9 engine for the website, as a WebAssembly module with a plain C
//! interface (no bindings generator): numbers go in and out as arguments,
//! anything longer through two byte buffers. JavaScript writes inputs into
//! the buffer `io_input(len)` returns, and reads outputs from `io_output()`
//! (`io_output_len()` bytes).
//!
//! Each instance (the page, and every web worker) holds one board. Moves are
//! passed as four bytes: level, row, column, rotation.
//!
//! ```text
//! cargo build --release --target wasm32-unknown-unknown -p num9-web
//! ```

use std::cell::RefCell;
use std::sync::atomic::AtomicBool;
use std::sync::OnceLock;

use num9_core::brain::{Brain, Search, Thinker};
use num9_core::endgame;
use num9_core::exact::{self, Memo};
use num9_core::learn::left_after as left_to_come;
use num9_core::piece::shape;
use num9_core::sight::half_turn;
use num9_core::solver::Nested;
use num9_core::{Board, Move, Rng};

/// The trained network that chooses the engine's moves.
const WEIGHTS: &str = include_str!("../../../weights/brain-2172k.txt");
static BRAIN: OnceLock<Brain> = OnceLock::new();

thread_local! {
    static BOARD: RefCell<Board> = RefCell::new(Board::new());
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// The exact solver for a puzzle: its deck and what it has solved.
    static EXACT: RefCell<Option<([u8; 10], Memo)>> = const { RefCell::new(None) };
    /// The network at work. Its weights are read on first use, so the page,
    /// which leaves the thinking to its workers, never does.
    static THINKER: RefCell<Thinker<'static>> = RefCell::new(Thinker::new(
        BRAIN.get_or_init(|| Brain::from_text(WEIGHTS).expect("good weights")),
    ));
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    /// Called by `analyze` with every better play found (moves as bytes).
    fn improved(score: i32, moves: *const u8, len: usize);
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn improved(_score: i32, _moves: *const u8, _len: usize) {}

fn input() -> Vec<u8> {
    INPUT.with(|b| b.borrow().clone())
}

fn output(bytes: Vec<u8>) -> usize {
    let n = bytes.len();
    OUTPUT.with(|b| *b.borrow_mut() = bytes);
    n
}

fn encode(moves: &[Move]) -> Vec<u8> {
    moves
        .iter()
        .flat_map(|m| [m.layer as u8, m.i as u8, m.j as u8, m.rot as u8])
        .collect()
}

fn decode(bytes: &[u8]) -> Vec<Move> {
    bytes
        .chunks_exact(4)
        .map(|b| Move::new(b[0] as usize, b[1] as usize, b[2] as usize, b[3] as usize))
        .collect()
}

/// Room for `len` bytes of input; returns where to write them.
#[no_mangle]
pub extern "C" fn io_input(len: usize) -> *mut u8 {
    INPUT.with(|b| {
        let mut b = b.borrow_mut();
        b.resize(len, 0);
        b.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn io_output() -> *const u8 {
    OUTPUT.with(|b| b.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn io_output_len() -> usize {
    OUTPUT.with(|b| b.borrow().len())
}

/// Every tile's cells: for each value and rotation, the cell count and then
/// (row, column) pairs.
#[no_mangle]
pub extern "C" fn shapes() -> usize {
    let mut out = Vec::new();
    for v in 0..10u8 {
        for rot in 0..4 {
            let cells: Vec<(usize, usize)> = shape(v, rot).cells().collect();
            out.push(cells.len() as u8);
            out.extend(cells.iter().flat_map(|&(r, c)| [r as u8, c as u8]));
        }
    }
    output(out)
}

/// The board's size: rows × 1000 + columns.
#[no_mangle]
pub extern "C" fn board_size() -> u32 {
    (num9_core::HEIGHT * 1000 + num9_core::WIDTH) as u32
}

/// The deal for `seed`, the same as the terminal game's `--seed` (twenty
/// values in the output).
#[no_mangle]
pub extern "C" fn deal(seed: u32) -> usize {
    output(num9_core::game::shuffled_tiles(&mut Rng::new(seed as u64)))
}

/// Where the first tile goes (as a move in the output).
#[no_mangle]
pub extern "C" fn center_move() -> usize {
    output(encode(&[Board::center_move()]))
}

#[no_mangle]
pub extern "C" fn board_reset() {
    BOARD.with(|b| *b.borrow_mut() = Board::new());
}

fn place(board: &mut Board, value: u8, mv: Move) -> bool {
    let legal = if board.pieces().is_empty() {
        mv == Board::center_move()
    } else {
        board.is_valid_move(value, mv)
    };
    legal && board.place(value, mv).is_ok()
}

/// Place a tile if the move is legal; returns 1 if it was.
#[no_mangle]
pub extern "C" fn board_place(value: u8, layer: u8, i: u8, j: u8, rot: u8) -> i32 {
    let mv = Move::new(layer as usize, i as usize, j as usize, rot as usize);
    BOARD.with(|b| place(&mut b.borrow_mut(), value, mv)) as i32
}

/// Set the board to the tiles in the input (five bytes each: value, then
/// the move); returns 1 if every move was legal.
#[no_mangle]
pub extern "C" fn board_load() -> i32 {
    let bytes = input();
    BOARD.with(|b| {
        let mut b = b.borrow_mut();
        *b = Board::new();
        bytes
            .chunks_exact(5)
            .all(|t| place(&mut b, t[0], decode(&t[1..])[0])) as i32
    })
}

#[no_mangle]
pub extern "C" fn board_undo() {
    BOARD.with(|b| {
        b.borrow_mut().undo();
    });
}

#[no_mangle]
pub extern "C" fn board_score() -> i32 {
    BOARD.with(|b| b.borrow().score() as i32)
}

/// Every legal move of `value`; returns how many.
#[no_mangle]
pub extern "C" fn valid_moves(value: u8) -> usize {
    let moves = BOARD.with(|b| b.borrow().find_valid_moves(value));
    output(encode(&moves)) / 4
}

/// Every different way to place `value`, highest level first (in the
/// output): tiles that look the same turned half round are listed once.
#[no_mangle]
pub extern "C" fn ways(value: u8) -> usize {
    let mut moves = BOARD.with(|b| b.borrow().find_valid_moves(value));
    moves.retain(|m| m.rot < 2 || !half_turn(value));
    moves.sort_by_key(|m| std::cmp::Reverse(m.layer));
    output(encode(&moves)) / 4
}

/// The points to expect from putting `value` at each of the moves in the
/// input to the end of the game, playing the tiles after it perfectly, as
/// little-endian f64s. For a move worth no more than `enough`, only some
/// number that is no more than that either, which is far quicker. Meant for
/// the last four tiles or so. Returns how many were rated: none if the
/// stack sprawls too far.
#[no_mangle]
pub extern "C" fn perfect_worths(value: u8, enough: f64) -> usize {
    let moves = decode(&input());
    let worths = BOARD.with(|b| {
        let b = b.borrow();
        endgame::rate(&b, value, &left_to_come(&b, value), &moves, enough)
    });
    let worths = worths.unwrap_or_default();
    output(worths.iter().flat_map(|w| w.to_le_bytes()).collect()) / 8
}

/// The `top` moves for `value` that the network likes best, best first (in
/// the output); returns how many different ways there are to place it.
#[no_mangle]
pub extern "C" fn brain_moves(value: u8, top: usize) -> usize {
    BOARD.with(|b| {
        let b = b.borrow();
        let left = left_to_come(&b, value);
        let keep = Search::default().keep;
        let rated = THINKER.with(|t| t.borrow_mut().rate(&b, value, &left, keep));
        let picks: Vec<Move> = rated.iter().take(top).map(|r| r.0).collect();
        let n = ways(value);
        output(encode(&picks));
        n
    })
}

/// The points expected after putting `value` at a move, for each tile that
/// may come next (the input), as little-endian f32s: those of the best reply.
/// With `finish` tiles to come or fewer the reply is found by looking on to
/// the end of the game, otherwise by looking a tile further ahead from the
/// `replies` likeliest, or if that is 0 by the network alone (see
/// `Thinker::reply`).
#[no_mangle]
pub extern "C" fn brain_replies(
    value: u8,
    layer: u8,
    i: u8,
    j: u8,
    rot: u8,
    replies: usize,
    finish: usize,
) -> usize {
    let mv = Move::new(layer as usize, i as usize, j as usize, rot as usize);
    let search = Search {
        top2: replies,
        finish,
        ..Search::default()
    };
    let worths = BOARD.with(|b| {
        let mut b = b.borrow_mut();
        THINKER.with(|t| {
            let mut t = t.borrow_mut();
            // Every tile is looked at, none drawn, so chance plays no part.
            let mut rng = Rng::new(0);
            input()
                .iter()
                .map(|&next| t.reply(&mut b, value, mv, next, search, &mut rng))
                .collect::<Vec<f32>>()
        })
    });
    output(worths.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// Search for the best play of the tiles in the input (nested Monte Carlo
/// search), reporting each improvement through `improved`; returns the best
/// score, with its moves in the output.
#[no_mangle]
pub extern "C" fn analyze(level: usize, per_layer: usize, seed: u32) -> i32 {
    let tiles = input();
    let nested = Nested {
        level,
        per_layer,
        threads: 1,
        ..Nested::default()
    };
    let mut best = i64::MIN;
    let sol = nested.solve(
        &tiles,
        seed as u64,
        &AtomicBool::new(false),
        |_, partial| {
            if partial.score > best {
                best = partial.score;
                let bytes = encode(&partial.moves);
                unsafe { improved(partial.score as i32, bytes.as_ptr(), bytes.len()) };
            }
        },
    );
    output(encode(&sol.moves));
    sol.score as i32
}

/// Start a puzzle: the input is the deck (ten counts) followed by positions
/// solved in advance (see `Memo::export`), possibly none.
#[no_mangle]
pub extern "C" fn exact_init() {
    let bytes = input();
    let mut deck = [0u8; 10];
    deck.copy_from_slice(&bytes[..10]);
    let memo = Memo::new();
    memo.import(&bytes[10..]);
    EXACT.with(|e| *e.borrow_mut() = Some((deck, memo)));
}

/// The deck minus what is on the board (and minus `drawn`, if below 10).
fn left_after(deck: &[u8; 10], board: &Board, drawn: u8) -> [u8; 10] {
    let mut left = *deck;
    for p in board.pieces() {
        left[p.value as usize] -= 1;
    }
    if drawn < 10 {
        left[drawn as usize] -= 1;
    }
    left
}

/// The best expected final score from the board as it is, before the next
/// tile is drawn.
#[no_mangle]
pub extern "C" fn exact_value() -> f64 {
    EXACT.with(|e| {
        let e = e.borrow();
        let (deck, memo) = e.as_ref().expect("exact_init first");
        BOARD.with(|b| {
            let mut b = b.borrow_mut();
            let mut left = left_after(deck, &b, 10);
            exact::solve(memo, &mut b, &mut left).expected
        })
    })
}

/// Each distinct placement of `value` (just drawn) and the best expected
/// final score after it: twelve bytes each, the move then an f64.
#[no_mangle]
pub extern "C" fn exact_placements(value: u8) -> usize {
    let rated = EXACT.with(|e| {
        let e = e.borrow();
        let (deck, memo) = e.as_ref().expect("exact_init first");
        BOARD.with(|b| {
            let mut b = b.borrow_mut();
            let mut left = left_after(deck, &b, value);
            exact::placements(memo, &mut b, value, &mut left)
        })
    });
    let mut out = Vec::with_capacity(rated.len() * 12);
    for (m, node) in &rated {
        out.extend(encode(&[*m]));
        out.extend(node.expected.to_le_bytes());
    }
    output(out) / 12
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out() -> Vec<u8> {
        OUTPUT.with(|b| b.borrow().clone())
    }

    fn write(bytes: &[u8]) {
        let p = io_input(bytes.len());
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
    }

    #[test]
    fn plays_a_game_through_the_interface() {
        board_reset();
        center_move();
        let c = out();
        assert_eq!(board_place(5, c[0], c[1], c[2], c[3]), 1);
        assert_eq!(board_place(5, c[0], c[1], c[2], c[3]), 0, "occupied");
        let n = valid_moves(7);
        let moves = out();
        assert_eq!(moves.len(), n * 4);
        let m = &moves[..4];
        assert_eq!(board_place(7, m[0], m[1], m[2], m[3]), 1);
        // Reload the same position from bytes.
        let mut pieces = vec![5];
        pieces.extend(&c);
        pieces.push(7);
        pieces.extend(m);
        write(&pieces);
        assert_eq!(board_load(), 1);
        assert_eq!(BOARD.with(|b| b.borrow().pieces().len()), 2);
        board_undo();
        assert_eq!(BOARD.with(|b| b.borrow().pieces().len()), 1);
    }

    /// The moves for `value`, best first, with their worth, put together as
    /// the site does (site/js/hint.js) from what the network likes and the
    /// replies to it.
    fn think(value: u8, top: usize, replies: usize, finish: usize) -> Vec<(Move, f32)> {
        let left = BOARD.with(|b| left_to_come(&b.borrow(), value));
        let to_come: u8 = left.iter().sum();
        let next: Vec<u8> = (0..10).filter(|&v| left[v as usize] > 0).collect();
        brain_moves(value, top);
        let mut rated: Vec<(Move, f32)> = decode(&out())
            .into_iter()
            .map(|m| {
                write(&next);
                let (l, i, j, rot) = (m.layer as u8, m.i as u8, m.j as u8, m.rot as u8);
                let n = brain_replies(value, l, i, j, rot, replies, finish);
                assert_eq!(n, 4 * next.len());
                let later: f32 = next
                    .iter()
                    .zip(out().chunks_exact(4))
                    .map(|(&v, w)| {
                        let worth = f32::from_le_bytes(w.try_into().unwrap());
                        worth * left[v as usize] as f32 / to_come as f32
                    })
                    .sum();
                (m, value as f32 * m.layer as f32 + later)
            })
            .collect();
        rated.sort_by(|a, b| b.1.total_cmp(&a.1));
        rated
    }

    #[test]
    fn thinking_in_parts_agrees_with_thinking_at_once() {
        let tiles = num9_core::game::shuffled_tiles(&mut Rng::new(1));
        let brain = Brain::from_text(WEIGHTS).unwrap();
        let mut thinker = Thinker::new(&brain);
        board_reset();
        for (k, &v) in tiles.iter().enumerate() {
            let mut board = BOARD.with(|b| b.borrow().clone());
            let mut best = None;
            // One tile ahead, two (now and then), and to the end.
            for (replies, finish) in [(0, 0), (2, 0), (2, 3)] {
                if replies > 0 && k % 5 != 3 && k < 16 {
                    continue;
                }
                let search = Search {
                    top: 3,
                    top2: replies,
                    finish,
                    ..Search::default()
                };
                let whole = thinker.consider(&mut board, v, search, &mut Rng::new(0));
                let parts = think(v, 3, replies, finish);
                assert!(brain_moves(v, 3) >= parts.len());
                // A move there's no choice about isn't looked into, and next
                // to the end `consider` says more than it was asked.
                if whole.len() > 1 {
                    for (a, b) in whole.iter().zip(&parts) {
                        assert!((a.1 - b.1).abs() < 1e-3, "{k}: {whole:?} {parts:?}");
                    }
                }
                best = Some(parts[0].0);
            }
            let m = best.unwrap();
            assert_eq!(
                board_place(v, m.layer as u8, m.i as u8, m.j as u8, m.rot as u8),
                1
            );
        }
        assert!(board_score() > 60);
    }

    #[test]
    fn the_last_tiles_are_rated_perfectly() {
        let tiles = num9_core::game::shuffled_tiles(&mut Rng::new(2));
        board_reset();
        for (k, &v) in tiles.iter().enumerate() {
            if k > 0 {
                brain_moves(v, 1);
            } else {
                center_move();
            }
            let pick = decode(&out())[0];
            if k >= 17 {
                let board = BOARD.with(|b| b.borrow().clone());
                let (best, worth) = endgame::best(&board, v, &left_to_come(&board, v)).unwrap();
                let rate = |moves: &[Move], enough: f64| {
                    write(&encode(moves));
                    assert_eq!(perfect_worths(v, enough), moves.len());
                    let worths = out();
                    let worths = worths.chunks_exact(8);
                    worths
                        .map(|w| f64::from_le_bytes(w.try_into().unwrap()))
                        .collect::<Vec<f64>>()
                };
                let n = ways(v);
                let all = decode(&out());
                assert!(n == all.len() && all.is_sorted_by(|a, b| a.layer >= b.layer));
                let known = rate(&[pick], f64::NEG_INFINITY)[0];
                assert!(known <= worth + 1e-9);
                // In parts, given the pick's worth, as the site does it.
                let others = all.chunks(8).flat_map(|part| rate(part, known));
                let most = others.fold(known, f64::max);
                assert!((most - worth).abs() < 1e-9, "{most} {worth}");
                assert!((rate(&[best], f64::NEG_INFINITY)[0] - worth).abs() < 1e-9);
            }
            let (l, i, j, rot) = (pick.layer, pick.i, pick.j, pick.rot);
            assert_eq!(board_place(v, l as u8, i as u8, j as u8, rot as u8), 1);
        }
    }

    #[test]
    fn analysis_plays_legal_games() {
        let tiles = num9_core::game::shuffled_tiles(&mut Rng::new(1));
        write(&tiles);
        let score = analyze(1, 2, 0);
        let moves = decode(&out());
        assert_eq!(num9_core::solver::verify(&tiles, &moves), Ok(score as i64));
    }

    #[test]
    fn exact_values_match_the_solver() {
        let deck = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0];
        write(&deck);
        exact_init();
        board_reset();
        assert!((exact_value() - 7.0 / 3.0).abs() < 1e-9);
        center_move();
        let c = out();
        board_place(2, c[0], c[1], c[2], c[3]);
        // Before a draw, a position is worth the average over the tiles
        // that could come of their best placement.
        let before = exact_value();
        let mut sum = 0.0;
        for v in [0, 1, 3] {
            let n = exact_placements(v);
            let rated = out();
            assert_eq!(rated.len(), n * 12);
            sum += rated
                .chunks_exact(12)
                .map(|r| f64::from_le_bytes(r[4..].try_into().unwrap()))
                .fold(f64::MIN, f64::max);
        }
        assert!(
            (before - sum / 3.0).abs() < 1e-9,
            "{before} vs {}",
            sum / 3.0
        );
    }
}
