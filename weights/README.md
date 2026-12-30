# Trained networks

`brain-2172k.txt`: the bigger evaluator (`brain`) after 2,172,000 self-play games, 12 hours of `teach` on a laptop. Use as `brain:file=weights/brain-2172k.txt,top=5,samples=0`, or at its strongest so far with `,top2=4,samples2=0,finish=4,margin=1` as well: about half a second a move on one core of a laptop, or a quarter with `,threads=8`. Adding `,perfect=4` plays the last four tiles perfectly, which is worth 0.25 ± 0.03 points a game more (1,000 games, by the exact worth of every move).

`arena --games 1000 --seed 1001`, the same deals as below; `samples=0` averages over every tile that can come next.

| strategy | avg | games/s (8 threads) |
| --- | --- | --- |
| `brain:file=weights/brain-2172k.txt` | 94.76 ± 0.37 | 142.7 |
| `brain:file=weights/brain-2172k.txt,top=5,samples=4` | 97.71 ± 0.37 | 6.6 |
| `brain:file=weights/brain-2172k.txt,top=5,samples=0` | 98.62 ± 0.37 | 3.3 |
| `brain:file=weights/brain-2172k.txt,top=10,samples=0` | 98.89 ± 0.37 | 1.7 |
| `brain:file=weights/brain-2172k.txt,top=5,samples=0,finish=4` | 98.89 ± 0.37 | 1.9 |
| `brain:file=weights/brain-2172k.txt,top=5,samples=0,top2=3,samples2=3` | 99.43 ± 0.38 | 0.4 |
| `brain:file=weights/brain-2172k.txt,top=5,samples=0,top2=3,samples2=3,finish=4` | 99.61 ± 0.38 | 0.3 |
| `brain:file=weights/brain-2172k.txt,top=5,samples=0,top2=3,samples2=3,finish=4,margin=1` | 99.96 ± 0.37 | 0.7 |
| `brain:file=weights/brain-2172k.txt,top=5,samples=0,top2=4,samples2=0,finish=4,margin=1` | 100.42 ± 0.37 | 0.3 |

## Formulas

Weights for `ideas`, fitted so that the moves they choose lose the least by the judgement of `brain-2172k.txt`, in positions from its games and from games of earlier fits.

- `ideas.txt`: 41 weights, for the ideas in general, at the start of the game and on the ground. Use as `ideas:file=weights/ideas.txt,keep=60`.
- `shapes.txt`: 20 weights, then a table a line with the values of small shapes (8 of outlines, 4 of seams, 3 of fits; two values a shape), and a last line for spots, all zero. Use as `ideas:file=weights/shapes.txt,top=5`.

`arena --games 500 --seed 1001`:

| strategy | avg | games/s (8 threads) |
| --- | --- | --- |
| `ideas:file=weights/ideas.txt,keep=60` | 84.20 ± 0.54 | 99.8 |
| `ideas:file=weights/shapes.txt` | 88.30 ± 0.51 | 300.4 |
| `ideas:file=weights/shapes.txt,top=5` | 94.22 ± 0.53 | 4.0 |
| `ideas:file=weights/shapes.txt,top=12` | 94.43 ± 0.53 | 1.8 |

## Older

`conv-239k.txt`: convolutional evaluator after 239,000 self-play games. Use as `learned:file=weights/conv-239k.txt,top=5,samples=4`.

`arena --games 1000 --seed 1001`: 1000 deals, the same for every strategy; ± is one standard error.

| strategy | avg | vs monte_carlo on the same deals | wins / ties / losses | games/s (8 threads) |
| --- | --- | --- | --- | --- |
| `monte_carlo` | 87.90 ± 0.35 |  |  | 2.4 |
| `learned:file=runs/selfplay-conv2/latest.txt` | 88.82 ± 0.35 | +0.92 ± 0.42 | 510 / 36 / 454 | 17.3 |
| `learned:file=runs/selfplay-conv2/best.txt` | 88.71 ± 0.37 | +0.81 ± 0.44 | 518 / 29 / 453 | 15.9 |
| `learned:file=runs/selfplay-conv2/latest.txt,top=5,samples=4` | 93.34 ± 0.35 | +5.44 ± 0.41 | 661 / 29 / 310 | 0.8 |
| `learned:file=runs/selfplay-pic/latest.txt,top=5,samples=4` | 90.65 ± 0.36 | +2.75 ± 0.42 | 572 / 36 / 392 | 1.4 |

These were measured (and the network trained) before `for_each_spot_above_ground` was fixed to list spots far from the tiles already on their level. With the fix, on the same 1000 deals, `conv-239k.txt` without lookahead scores 88.74 ± 0.38, against 88.82 ± 0.35 before; with lookahead it hasn't been measured again.
