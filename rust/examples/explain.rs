//! What the learned network sees at one position, and how it rates moves.
use num9_core::game::shuffled_tiles;
use num9_core::learn::{features, Net, SCALE};
use num9_core::piece::shape;
use num9_core::{Board, Rng, Strategy};

fn left_after(board: &Board, value: u8) -> [u8; 10] {
    let mut left = [2u8; 10];
    for p in board.pieces() {
        left[p.value as usize] -= 1;
    }
    left[value as usize] -= 1;
    left
}

fn draw(board: &Board) {
    let top = board.pieces().iter().map(|p| p.mv.layer).max().unwrap();
    let (a, b, c, d) = board.layer_bbox(0).unwrap();
    for l in (0..=top).rev() {
        println!("level {l}:");
        for i in a..=b {
            let row: String = (c..=d)
                .map(|j| {
                    board
                        .pieces()
                        .iter()
                        .find(|p| {
                            p.mv.layer == l
                                && shape(p.value, p.mv.rot)
                                    .cells()
                                    .any(|(r, cc)| p.mv.i + r == i && p.mv.j + cc == j)
                        })
                        .map_or('.', |p| (b'0' + p.value) as char)
                })
                .collect();
            println!("  {row}");
        }
    }
}

fn main() {
    let net =
        Net::from_text(&std::fs::read_to_string("runs/selfplay-ei/latest.txt").unwrap()).unwrap();
    let player = Strategy::from_spec("learned:file=runs/selfplay-ei/latest.txt").unwrap();
    let tiles = shuffled_tiles(&mut Rng::new(42));
    let mut board = Board::new();
    let mut rng = Rng::new(0);
    let k = 8;
    for &v in &tiles[..k] {
        let mv = player.choose(&board, v, &mut rng);
        board.place(v, mv).unwrap();
    }
    let value = tiles[k];
    println!(
        "tiles so far: {:?}, score {}; in hand: a {value}\n",
        &tiles[..k],
        board.score()
    );
    draw(&board);

    let left = left_after(&board, value);
    let x = features(&board, &left).summary;
    println!("\nwhat the network sees now (before placing the {value}):");
    println!("  tiles to come (/2):      {:?}", &x[0..10]);
    for l in 0..6 {
        println!(
            "  level {l}: tiles/5 {:.2}, cells/40 {:.2}",
            x[10 + 2 * l],
            x[11 + 2 * l]
        );
    }
    for l in 1..6 {
        let base = 22 + 11 * (l - 1);
        let spots: Vec<String> = (0..10)
            .map(|v| format!("{:>3.0}", (x[base + v] * 4.0).exp_m1()))
            .collect();
        println!(
            "  level {l}: spots per value 0-9 [{}], room cells {:.0}",
            spots.join(""),
            x[base + 10] * 40.0
        );
    }
    println!("  tiles placed/20: {:.2}", x[77]);

    // Every legal move for the tile in hand, rated as the network plays.
    let mut moves = board.find_valid_moves(value);
    if shape(value, 0).rows == shape(value, 2).rows {
        moves.retain(|m| m.rot < 2);
    }
    let mut rated: Vec<(f32, f32, f32, _)> = moves
        .iter()
        .map(|&mv| {
            let mut b = board.clone();
            b.place(value, mv).unwrap();
            let now = (value as usize * mv.layer) as f32;
            let later = SCALE * net.value(&features(&b, &left));
            (now + later, now, later, mv)
        })
        .collect();
    rated.sort_by(|a, b| b.0.total_cmp(&a.0));
    let per_level = |l: usize| moves.iter().filter(|m| m.layer == l).count();
    println!(
        "\n{} legal moves for the {value} ({} on the ground, {} on level 1, {} on level 2, {} on level 3)",
        moves.len(), per_level(0), per_level(1), per_level(2), per_level(3)
    );
    println!("  rank  level  points now  predicted later  total");
    for (k, (total, now, later, mv)) in rated.iter().enumerate() {
        if k < 5 || k + 3 >= rated.len() {
            println!(
                "  {:>4}  {:>5}  {:>10.0}  {:>15.1}  {:>5.1}",
                k + 1,
                mv.layer,
                now,
                later,
                total
            );
        } else if k == 5 {
            println!("   ...");
        }
    }
    let best = rated[0].3;
    board.place(value, best).unwrap();
    println!("\nafter its pick:");
    draw(&board);
}
