//! How much of a score was luck, to compare players with fewer games.
//!
//! Scores swing by a dozen points with the order the tiles come in, which
//! drowns the point or less that sets two good players apart. But luck can
//! be worked out: before each draw a [`Brain`](crate::brain::Brain) says
//! what the position is worth with every tile that may come, and the luck of
//! the draw is the worth with the one that did, less the average. Backgammon
//! programs judge matches this way.
//!
//! Every draw's luck averages out to nothing, whatever the network believes,
//! so taking it off a score leaves the average alone. The better the network
//! knows what positions are worth, the less is left to chance.

use crate::board::{Board, Placed};
use crate::brain::{Search, Thinker};
use crate::rng::Rng;

/// The luck in the draws of a game (its tiles, in order) after its first
/// `before`: the points they brought beyond what the average draw would have.
/// `search` is how the best move for a tile is judged.
pub fn luck(thinker: &mut Thinker, game: &[Placed], before: usize, search: Search) -> f64 {
    let mut board = Board::new();
    let mut bag = [2u8; 10];
    let mut luck = 0.0;
    for (k, p) in game.iter().enumerate() {
        let to_come: u8 = bag.iter().sum();
        // With one kind of tile left, there's no luck in what comes.
        if k >= before && bag.iter().filter(|&&n| n > 0).count() > 1 {
            for v in (0..10u8).filter(|&v| bag[v as usize] > 0) {
                // Every tile is looked at, none drawn: no chance in this.
                let rated = thinker.consider(&mut board, v, search, &mut Rng::new(0));
                let chance = bag[v as usize] as f64 / to_come as f64;
                let came = (v == p.value) as u8 as f64;
                luck += (came - chance) * rated[0].1 as f64;
            }
        }
        board.place(p.value, p.mv).expect("a game that was played");
        bag[p.value as usize] -= 1;
    }
    luck
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::Brain;
    use crate::game::{play_tiles, shuffled_tiles};
    use crate::strategies::Strategy;

    #[test]
    fn luck_averages_out() {
        // Over every order the last four tiles can come in, the luck of
        // their draws cancels, whatever a (random) network believes.
        let mut rng = Rng::new(5);
        let net = Brain::random(16, 1, [16, 8, 16, 8], &mut rng);
        let mut thinker = Thinker::new(&net);
        let player = Strategy::from_name("low_to_base").unwrap();
        let deal = shuffled_tiles(&mut rng);
        let mut lucks = Vec::new();
        for order in 0..24 {
            let (mut tiles, mut rest) = (deal[..16].to_vec(), deal[16..].to_vec());
            let mut o = order;
            while !rest.is_empty() {
                let n = rest.len();
                tiles.push(rest.remove(o % n));
                o /= n;
            }
            let board = play_tiles(&player, &tiles, &mut Rng::new(9));
            let l = luck(&mut thinker, board.pieces(), 16, Search::default());
            lucks.push(l);
        }
        let size = lucks.iter().map(|l| l.abs()).sum::<f64>() / 24.0;
        let mean = lucks.iter().sum::<f64>() / 24.0;
        assert!(size > 0.5, "some luck in the draws: {lucks:?}");
        assert!(mean.abs() < 1e-4 * size, "{mean}: {lucks:?}");
    }
}
