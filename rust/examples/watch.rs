//! Print one game of a strategy, move by move: cargo run --release --example watch -- SPEC SEED
use num9_core::game::shuffled_tiles;
use num9_core::{Board, Rng, Strategy};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let s = Strategy::from_spec(&a[1]).unwrap();
    let mut rng = Rng::new(a[2].parse().unwrap());
    let tiles = shuffled_tiles(&mut rng);
    let mut b = Board::new();
    for v in tiles {
        let mv = s.choose(&b, v, &mut rng);
        b.place(v, mv).unwrap();
        print!("{v}@L{} ", mv.layer);
    }
    println!("\nscore {}\n{b}", b.score());
}
