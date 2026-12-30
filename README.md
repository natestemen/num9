# [NMBR 9](https://boardgamegeek.com/boardgame/217449/nmbr-9)

but in rust, driven from python

The engine (board, move generation, scoring) and all strategies live in
`rust/` and are exposed to Python as `num9_core`. They started as a Python
package; the Rust port reproduces it exactly and is roughly 2,000–3,000×
faster.

## setup

```sh
pip install maturin pytest numpy tqdm
maturin develop --release -m rust/Cargo.toml   # builds and installs num9_core
```

## usage

```python
import num9_core

board = num9_core.Board()
moves = board.find_valid_moves(7)              # [(layer, i, j, rotation), ...]
board.place(7, moves[0][:3], moves[0][3])
print(board)                                   # emoji rendering of each layer
board.score()
board.undo()                                   # take back the last piece (cheaper than copy())

num9_core.STRATEGIES                           # names of the built-in strategies
num9_core.choose_move("solid_base_high_top", board, 3, seed=1)
num9_core.decide("edges_then_up", board, 3)    # (moves, indices of tied best moves)
num9_core.play_game("edges_then_up", seed=0)   # -> finished Board
num9_core.play_games("solid_base_high_top", 10_000, seed=0, threads=8)  # -> scores
num9_core.play_games("solid_base_high_top", 100, weights={"height_weight": 12.0})
```

Scripts:

- `test.py`: play and print one game
- `many.py`: play 100 games, print the good ones
- `benchmark_strategies.py`: benchmark every strategy (`--update-readme` refreshes the table below)
- `optimize_params.py`: random-search the `solid_base_high_top` weights
- `cargo run --release --manifest-path rust/Cargo.toml --bin bench`: the same benchmark without Python

## play

```sh
cargo run --release --manifest-path rust/Cargo.toml -p num9-cli
# or install it as `num9`:
cargo install --path rust/cli
num9                 # a random deal
num9 --seed 42       # the same deal every time
num9 --tiles 8,3,7,9,8,6,3,2,5,0,6,1,9,2,5,1,4,7,0,4
```

Slide the tile around with the arrow keys (or the mouse); it lands on
whatever is underneath, shows the level it would sit on and the points it
would score, and turns red with the reason when it can't go there. Space
rotates, enter places, u undoes.

Press **h** to ask the engine for a move: it plays the rest of the
game out hundreds of times from each candidate (Monte Carlo rollouts) and
ranks them by expected final score, also rating the spot you're on. **g**
moves your tile through its top picks. At the end, the engine plays the same
deal so you can compare, and searches that exact deal with hindsight (now
that the order is known); press **b** to step through it next to your own
game. **?** shows all the keys.

To search a deal on its own: `cargo run --release --manifest-path
rust/Cargo.toml --bin solve -- --seed 42 --level 3 --per-layer 8`.

## website

**[natestemen.github.io/num9](https://natestemen.github.io/num9/)**: the
terminal game in the browser, running the same engine compiled to
WebAssembly (`rust/web`). Play with hints, compare your game with the
engine's on the same deal move by move, try the exactly solved small-deck
puzzles, and step through the optimal 262-point play. Its moves come from
`brain`, the strongest strategy here (see below), with each decision shared
out among web workers. To build it locally (needs
`rustup target add wasm32-unknown-unknown`):

```sh
site/build.sh                                  # into site/_site
python3 -m http.server -d site/_site 8000      # then open localhost:8000
```

Pushes to `main` rebuild it and publish it to the `gh-pages` branch
(`.github/workflows/website.yml`).

## records

**262 points is the maximum possible score** with two copies of each digit
and the freedom to choose the order. The [262-point play](records/free-order-262.txt)
also reaches the highest possible level, 6. The two 7s on level 5 and the
8 on top score 118 points between them.

[View all seven levels](records/proof/NMBR9-262.pdf) or read the
[computer-assisted proof](records/proof/README.md). The search first
enumerates the upper levels exactly and relaxes the geometry below them.
That leaves 110,603 ways to assign tiles to levels for 263 points or more.
A top-down search for legal supports rules out every one.

```sh
# Check the 20 moves with the Python standard library.
python3 records/check_play.py records/free-order-262.txt

# Step through the play in the terminal.
cargo run --release --manifest-path rust/Cargo.toml -p num9-cli -- --replay records/free-order-262.txt

# Reproduce the upper bound with Python 3 and a C++17 compiler.
python3 records/proof/check.py
```

Earlier searches found [236](records/free-order-236.txt) with `tower`
and [241](records/free-order-241.txt) with `lns`, which repeatedly rebuilt
the top of a good stack. The [collection of plays above 200](records/above-200/INDEX.md)
and the [earlier integer-programming bound of 354](records/bound/upper_bound.py)
are available for comparison.

## testing

```sh
cargo test --release --manifest-path rust/Cargo.toml --workspace  # engine, golden and CLI tests
pytest tests                                           # Python bindings
```

`rust/tests/golden/` holds fixtures recorded from the original Python
engine: for 27 games (including rare ones reaching layer 4), the legal moves
of all ten pieces at every position, the edge counts of every legal move, and
the board after every placement; and for 55 strategy games, every decision's
legal moves, tie set and pick. `rust/tests/golden.rs` replays them, so the
engine still matches the Python behaviour it replaced (`generate.py` there
documents how they were made).

## strategies

Each strategy picks where the tile in hand goes, knowing which tiles are
still to come but not their order (`num9_core.STRATEGIES`; results under
[stats](#stats)).

- `place_randomly`: any legal spot, uniformly at random. The baseline for
  how much thinking helps.
- `go_up_randomly`: a random spot on the highest level the tile can reach.
- `edges_then_up`: 0s and 1s on the ground, everything else as high as it
  can go; among those spots, the one touching the most edges, which keeps
  the stack compact.
- `solid_base_high_top`: scores every spot by a weighted mix of how full and
  hole-free its level is, the support under it, edges touching, points
  scored and the stack's shape (weights tuned by `optimize_params.py`), and
  picks among the best.
- `maximize_lookahead`: looks one tile ahead, scoring each spot by its
  points plus how high the tiles still to come could then go on average
  (weighted by their values and how many of each are left).
- `low_to_base`: `edges_then_up` with a higher cut-off: tiles worth 4 or
  less go on the ground and the rest go up, except for the last four tiles,
  which all go as high as they can.
- `monte_carlo`: shortlists the eight snuggest spots on each level and plays
  the rest of the game out from them, shuffling the tiles still to come and
  finishing with `low_to_base`; the best average final score wins. The
  simulations (64 per spot on average) go out by successive halving: in
  rounds, each dropping the weaker half of the spots still in, so the
  contenders get most of them. The terminal game's hints use the same
  simulations, spread evenly so every spot gets an estimate.
- `brain:file=weights/brain-2172k.txt`: a small neural network, trained on
  games it played by itself (`teach`), estimates the points still to come
  after a move, and a search looks one or two tiles ahead from the most
  promising ones. At its strongest it averages 100.4, against 87.9 for
  `monte_carlo` on the same 1,000 deals; [weights](weights/README.md) has the
  settings and their scores.
- `keep_support`: `low_to_base`, but a tile going up also avoids stranding
  support: cells of the level below that no tile still to come could ever
  rest on (`num9_core::support`). Spots score `edges touching - 0.15 × cells
  stranded`; on the same 10,000 deals it beats `low_to_base` by 2.41 ± 0.13
  points a game.

- `matching`: the points for the tile now plus 0.4 × what the tiles still to
  come would score if each, from the highest down, took room on the highest
  level that has some left.
- `ideas`: rates each spot by its points plus a weighted mix of simple ideas,
  any of which can be tried alone or with others:
  `ideas:next=1,edges=0.7`. The [26 ideas](rust/src/ideas.rs) range from
  `next` (what the next tile would score, on average, as high as it can go)
  to `dents` (no gaps that nothing fits). `early_edges` and `ground_edges`
  count more at the start of the game and on the ground. `top=8` judges the
  best eight spots by the best replies to every tile that can come next.
- `ideas:file=weights/shapes.txt`: ideas along with learned values for
  [small shapes](rust/src/shapes.rs), as Othello and Go programs have: every
  3x3 outline of a level, 2x2 seam between tiles and 2x3 piece of a level's
  edge over the one below.
- `mix`: `ideas` with the best weights found by trial and selection
  (`tune`). `mix:top=8` beats `monte_carlo`.
- `committee:members=A+B+...` plays the spot most of its members like, and
  `relay:first=A,then=B,at=10` changes strategy after ten tiles.

Any strategy takes `perfect=N`: it then plays the last N tiles, the one in
hand among them, as well as they can be played, whatever order they come in
(`num9_core::endgame`). `mix:perfect=4` takes a quarter of a second more a
game; five take from a second to minutes a move.

Three searches look for the best play outright instead, once the order is
known or when it is free to choose:

- `solve` (nested Monte Carlo search, `num9_core::solver`): finds a
  high-scoring play of a known deal by trying every candidate at each step,
  judging each with a smaller search from there, and following the best
  complete game found. The terminal game runs it after a game.
- `maxscore` (Nested Rollout Policy Adaptation, `num9_core::nrpa`): learns
  a weight for each move from its own best games, steering its random
  playouts towards them; for a fixed deal or with the order free.
- `tower` (`num9_core::tower`): designs stacks from the top down for the
  highest possible score: chooses what goes on top, covers it as cheaply as
  possible level by level with a beam search, then turns the design into a
  legal play. It found 236 and the stacks `lns` improves.

## head to head

`cargo run --release --bin arena -- [--games N] [--baseline SPEC] SPEC...`
plays strategies on the same deals, so differences are measured on matched
games: far more precisely than comparing separate averages. A SPEC is a
strategy with optional settings, e.g. `monte_carlo:policy=keep_support`.

Strong strategies take long to tell apart, as most of a score is the luck of
the draws. Two things help:

- `--luck brain:file=weights/brain-2172k.txt` takes that luck off the
  scores: at each draw, a network's estimate with the tile that came, less
  its average over all that could have. That is zero on average whatever the
  network thinks, so the comparison stays fair, and the uncertainty falls by
  a third or more; `top=3,samples=0` after the weights halves it.
- `exam FILE SPEC...` asks strategies for one move in each of many saved
  positions and compares with a deeper search, along with the time they take;
  with `--games R` it also plays on from the moves they disagree about.

How Monte Carlo spends its simulations matters as much as how many it
runs. Spreading them evenly over four candidates (the old default) loses
about 2 points a game to successive halving over eight, for about 1.7 times
the time. With five times the time to spare, more simulations and smarter
ones (played out by `keep_support` instead of `low_to_base`) help about as
much as each other:

<!-- arena:start -->
`arena --games 1000 --seed 1`: 1000 deals, the same for every strategy; ± is one standard error.

| strategy | avg | vs monte_carlo on the same deals | wins / ties / losses | games/s (8 threads) |
| --- | --- | --- | --- | --- |
| `monte_carlo` | 88.41 ± 0.35 |  |  | 2.7 |
| `monte_carlo:halving=0,per_layer=4` | 86.41 ± 0.36 | -1.99 ± 0.41 | 420 / 34 / 546 | 4.5 |
| `monte_carlo:policy=keep_support` | 90.02 ± 0.35 | +1.62 ± 0.41 | 505 / 37 / 458 | 0.5 |
| `monte_carlo:rollouts=320` | 90.12 ± 0.34 | +1.71 ± 0.39 | 533 / 45 / 422 | 0.5 |
<!-- arena:end -->

## ladder

What one player does changes nothing for another, so strategies that have
played the same deals have all met, and `arena --elo` rates them by every
pair's wins. Here `low_to_base` is 1000, and 100 points more means winning
about 64% of the time. The deals are `--games 500 --seed 1001` (the weights of
`mix` and in the files were found on others); `brain` is
`brain:file=weights/brain-2172k.txt` and `shapes` is
`ideas:file=weights/shapes.txt`.

| | strategy | Elo | avg |
| --- | --- | --- | --- |
| 1 | `brain`, two tiles ahead | 1772 ± 15 | 100.2 |
| 2 | `brain`, one tile ahead, `perfect=4` | 1747 ± 16 | 98.9 |
| 3 | `brain`, one tile ahead | 1737 ± 16 | 98.5 |
| 4 | `shapes`, `top=5,perfect=4` | 1645 ± 16 | 94.9 |
| 5 | `brain`, not looking ahead | 1635 ± 15 | 94.3 |
| 6 | `shapes`, `top=12` | 1629 ± 16 | 94.4 |
| 7 | `shapes`, `top=5` | 1625 ± 16 | 94.2 |
| 8 | `mix:top=20` | 1566 ± 14 | 91.3 |
| 9 | `ideas:levels=0.9,edges=1.4,next=0.9,tidy=1.7,top=12` | 1548 ± 14 | 90.4 |
| 10 | `mix:top=8` | 1543 ± 15 | 90.3 |
| 11 | `shapes`, `perfect=4` | 1540 ± 16 | 89.9 |
| 12 | `learned`, an older network, not looking ahead | 1519 ± 14 | 88.5 |
| 13 | `shapes` | 1500 ± 16 | 88.3 |
| 14 | `monte_carlo` | 1497 ± 16 | 88.2 |
| 15 | `ideas:next=1,edges=0.7,top=8` | 1455 ± 16 | 85.9 |
| 16 | `ideas:file=weights/ideas.txt,keep=60` | 1419 ± 16 | 84.2 |
| 17 | `mix` | 1353 ± 15 | 81.0 |
| 18 | `ideas:levels=0.9,edges=1.4,next=0.9,tidy=1.7` | 1340 ± 16 | 80.5 |
| 19 | `ideas:next=1,edges=0.7` | 1234 ± 13 | 74.5 |
| 20 | `relay:first=low_to_base,then=matching,at=6` | 1213 ± 14 | 72.8 |
| 21 | `matching` | 1180 ± 17 | 71.2 |
| 22 | `ideas:levels=2.6` | 1177 ± 16 | 71.0 |
| 23 | `keep_support` | 1059 ± 12 | 64.8 |
| 24 | `ready` | 1039 ± 13 | 63.7 |
| 25 | `ideas:next=1` | 1024 ± 16 | 62.5 |
| 26 | `climb` | 1001 ± 8 | 61.6 |
| 27 | `low_to_base` | 1000 ± 0 | 61.9 |
| 28 | `maximize_lookahead` | 985 ± 15 | 60.1 |
| 29 | `edges_then_up` | 925 ± 16 | 56.8 |
| 30 | `solid_base_high_top` | 787 ± 14 | 48.9 |
| 31 | `go_up_randomly` | 229 ± 24 | 14.6 |
| 32 | `mix:vote=1` | 138 ± 31 | 11.7 |
| 33 | `ideas:calm=1` | 60 ± 35 | 7.4 |
| 34 | `place_randomly` | -259 ± 35 | 1.3 |

What the simple ideas taught:

- Keep options open, high up. The best idea by itself is `levels`: for every
  tile to come and every level, the points it would make there times the
  logarithm of how many spots it has. Alone it scores 71, as much as
  `matching`; the next best idea alone, `next`, scores 62.5.
- Four ideas are enough. On 1,000 other deals `levels` scores 71.5, with
  `edges` (touch many tiles) 77.6, with `next` 79.8 and with `tidy` (leave
  what is open of the level below in one compact piece) 81.0. On 3,000 more
  the four tie with the ten of `mix` (81.2), and with every weight set to 1,
  `ideas:levels=1,edges=1,next=1,tidy=1`, they lose half a point.
- When an idea counts matters more than another idea. The same ideas with
  weights of their own for the start of the game and for the ground
  (`weights/ideas.txt`) gain 3 to 4 points over `mix`; the best of the last
  eight ideas added about one.
- Shapes hold what the ideas miss: their values add 2.3 ± 0.3 points to the
  best formula (2,000 fresh deals). What they like is a level with a straight
  edge along a strip of open cells two wide. What they don't is a corner that
  juts out over the open part, and arms one cell wide.
- One tile of look-ahead adds 6 points to `shapes` and 10 to the four ideas:
  the simpler the judgement, the more it helps.
- The last four tiles can be played perfectly, and few play them well.
  `perfect=4` adds 2.2 points a game to the four ideas, 1.6 to `shapes` and
  0.25 ± 0.03 even to `brain` at its strongest, which looks on to the end of
  the game but not at every spot. Nearly all of it is in the fourth and third
  tile from the end, next to nothing in the last two. A perfect fifth would
  add `brain` 0.12 ± 0.06 more.
- Adding up numbers stops at about 88 without looking ahead. More positions,
  a table of spots by tile and level, and averaging three fits all ended
  there. `brain`, which can weigh things together, gets 94.
- Saving high spots for high tiles, the rule behind `low_to_base`, adds
  nothing once `next` is there: it follows from it.
- How much better a spot is matters. The same ideas voting instead of adding
  up score 12.
- Depending less on luck is easy and useless: `calm` wants every tile to
  reach the same level, which is easiest when none can go up.
- Openings matter: with `low_to_base` for the first six tiles, `brain` loses
  6 points, but `matching` gains a point or two.
- Committees and relays with `brain` all did worse than `brain` alone, and
  the ideas explain only 2% of what it gets wrong.

## stats

`python benchmark_strategies.py --games 1000 --seed 1 --update-readme` (one thread):

<!-- benchmarks:start -->
| strategy | games | avg | median | min | max | time (s) | games/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| place_randomly | 1000 | 1.10 | 0.00 | 0 | 15 | 0.09 | 10737.16 |
| go_up_randomly | 1000 | 14.90 | 13.00 | 1 | 57 | 0.10 | 10129.40 |
| edges_then_up | 1000 | 56.78 | 55.00 | 23 | 97 | 0.12 | 8046.98 |
| solid_base_high_top | 1000 | 48.93 | 47.00 | 14 | 107 | 0.16 | 6111.65 |
| maximize_lookahead | 1000 | 60.21 | 59.00 | 30 | 113 | 51.36 | 19.47 |
| low_to_base | 1000 | 62.74 | 61.00 | 33 | 115 | 0.12 | 8029.16 |
| monte_carlo | 1000 | 88.41 | 89.00 | 55 | 132 | 883.73 | 1.13 |
| keep_support | 1000 | 64.78 | 63.00 | 35 | 125 | 0.70 | 1419.30 |
<!-- benchmarks:end -->
