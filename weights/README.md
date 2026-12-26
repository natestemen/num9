# Trained networks

`conv-239k.txt`: convolutional evaluator after 239,000 self-play games. Use as `learned:file=weights/conv-239k.txt,top=5,samples=4`.

`arena --games 1000 --seed 1001`: 1000 deals, the same for every strategy; ± is one standard error.

| strategy | avg | vs monte_carlo on the same deals | wins / ties / losses | games/s (8 threads) |
| --- | --- | --- | --- | --- |
| `monte_carlo` | 87.90 ± 0.35 |  |  | 2.4 |
| `learned:file=runs/selfplay-conv2/latest.txt` | 88.82 ± 0.35 | +0.92 ± 0.42 | 510 / 36 / 454 | 17.3 |
| `learned:file=runs/selfplay-conv2/best.txt` | 88.71 ± 0.37 | +0.81 ± 0.44 | 518 / 29 / 453 | 15.9 |
| `learned:file=runs/selfplay-conv2/latest.txt,top=5,samples=4` | 93.34 ± 0.35 | +5.44 ± 0.41 | 661 / 29 / 310 | 0.8 |
| `learned:file=runs/selfplay-pic/latest.txt,top=5,samples=4` | 90.65 ± 0.36 | +2.75 ± 0.42 | 572 / 36 / 392 | 1.4 |
