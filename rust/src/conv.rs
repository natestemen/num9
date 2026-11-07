//! A convolutional evaluator: small filters slid over the picture of the
//! stack (see [`crate::learn`]), so a pattern learned in one place is seen
//! everywhere.
//!
//! The picture (filled cells of the lowest levels, and cells a tile still
//! to come could rest on) goes through two 3×3 convolutions with ReLU, which
//! together see a 5×5 neighbourhood: enough for the gaps, ledges and seams
//! a tile fills or bridges. Each filter's response is then pooled over the
//! board, its mean (how much of the pattern there is) and its maximum
//! (whether there's at least one good instance), and those go with the
//! summary numbers into a small fully connected head ([`Net`]) that predicts
//! the points still to come.

use crate::learn::{Adam, Net, Seen, FEATURES, PICTURED, WINDOW};
use crate::rng::Rng;

/// Picture channels in (filled and room for each pictured level).
const C0: usize = 2 * PICTURED;
const W: usize = WINDOW;
/// The padded side: a one-cell border of zeros around the window.
const P: usize = W + 2;

/// A convolutional network: two 3×3 layers of `c1` and `c2` filters, pooled
/// to 2 × `c2` numbers that join the summary as the head's input.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvNet {
    c1: usize,
    c2: usize,
    k1: Vec<f32>,
    b1: Vec<f32>,
    k2: Vec<f32>,
    b2: Vec<f32>,
    head: Net,
    adam: Adam,
    /// A fast network that sees only the summary, frozen, for shortlisting
    /// moves before the filters judge them: the one the filters were added
    /// to, when made by [`ConvNet::from_summary_net`].
    screen: Option<Net>,
}

/// Activations kept for back-propagation.
struct Forward {
    /// Layer outputs after ReLU, padded (`P` × `P` per channel).
    a1: Vec<f32>,
    a2: Vec<f32>,
    /// For each filter of the second layer, where its maximum is.
    argmax: Vec<usize>,
    /// The head's input: the summary, then the pooled responses.
    head_in: Vec<f32>,
}

fn he(n: usize, fan_in: usize, rng: &mut Rng) -> Vec<f32> {
    let scale = (2.0 / fan_in as f32).sqrt();
    (0..n).map(|_| scale * crate::learn::normal(rng)).collect()
}

impl ConvNet {
    /// Random filters in front of `head`, a network taking the summary (the
    /// first `FEATURES` inputs) and the pooled responses, 2 × `c2` more.
    pub fn new(c1: usize, c2: usize, head: Net, rng: &mut Rng) -> ConvNet {
        assert_eq!(head.inputs(), FEATURES + 2 * c2, "the head's inputs");
        let n = c1 * C0 * 9 + c1 + c2 * c1 * 9 + c2;
        ConvNet {
            c1,
            c2,
            k1: he(c1 * C0 * 9, C0 * 9, rng),
            b1: vec![0.0; c1],
            k2: he(c2 * c1 * 9, c1 * 9, rng),
            b2: vec![0.0; c2],
            head,
            adam: Adam::new(n),
            screen: None,
        }
    }

    /// The fast network that shortlists moves for this one, if any.
    pub fn screen(&self) -> Option<&Net> {
        self.screen.as_ref()
    }

    /// Filters in front of `net` (a network that sees only the summary),
    /// weighted zero in the head: it predicts exactly as `net` does to begin
    /// with, and training brings the filters in as they become useful.
    pub fn from_summary_net(net: &Net, c1: usize, c2: usize, rng: &mut Rng) -> ConvNet {
        assert_eq!(
            net.inputs(),
            FEATURES,
            "a network that sees only the summary"
        );
        let mut conv = ConvNet::new(c1, c2, net.widened(FEATURES + 2 * c2), rng);
        conv.screen = Some(net.clone());
        conv
    }

    fn forward(&self, seen: &Seen) -> Forward {
        let (c1, c2) = (self.c1, self.c2);
        // Layer 1, from the picture's set cells only: each adds its 3×3
        // filter weights around itself.
        let mut z1 = vec![0.0f32; c1 * P * P];
        for o in 0..c1 {
            z1[o * P * P..(o + 1) * P * P].fill(self.b1[o]);
        }
        for &k in &seen.picture {
            let k = k as usize;
            let (i, r, c) = (k / (W * W), k / W % W, k % W);
            for o in 0..c1 {
                let kern = &self.k1[(o * C0 + i) * 9..(o * C0 + i + 1) * 9];
                for dy in 0..3 {
                    for dx in 0..3 {
                        // Output (y, x) reads input (y + dy - 1, x + dx - 1):
                        // in padded coordinates, output (r + 2 - dy, c + 2 - dx).
                        z1[o * P * P + (r + 2 - dy) * P + (c + 2 - dx)] += kern[dy * 3 + dx];
                    }
                }
            }
        }
        let mut a1 = z1;
        for o in 0..c1 {
            for y in 0..P {
                for x in 0..P {
                    let at = o * P * P + y * P + x;
                    // The border stays zero: it is padding, not board.
                    a1[at] = if y == 0 || x == 0 || y == P - 1 || x == P - 1 {
                        0.0
                    } else {
                        a1[at].max(0.0)
                    };
                }
            }
        }
        // Layer 2, dense.
        let mut a2 = vec![0.0f32; c2 * P * P];
        for o in 0..c2 {
            let out = &mut a2[o * P * P..(o + 1) * P * P];
            for y in 1..=W {
                out[y * P + 1..y * P + 1 + W].fill(self.b2[o]);
            }
            for i in 0..c1 {
                let input = &a1[i * P * P..(i + 1) * P * P];
                let kern = &self.k2[(o * c1 + i) * 9..(o * c1 + i + 1) * 9];
                for dy in 0..3 {
                    for dx in 0..3 {
                        let w = kern[dy * 3 + dx];
                        for y in 1..=W {
                            let src = &input[(y + dy - 1) * P + dx..(y + dy - 1) * P + dx + W];
                            let dst = &mut out[y * P + 1..y * P + 1 + W];
                            for (d, s) in dst.iter_mut().zip(src) {
                                *d += w * s;
                            }
                        }
                    }
                }
            }
            for y in 1..=W {
                for v in &mut out[y * P + 1..y * P + 1 + W] {
                    *v = v.max(0.0);
                }
            }
        }
        // Pool each filter over the window: mean and max.
        let mut head_in = seen.summary.to_vec();
        let mut argmax = vec![0; c2];
        let mut maxes = vec![0.0f32; c2];
        for o in 0..c2 {
            let mut sum = 0.0;
            let mut best = (f32::MIN, 0);
            for y in 1..=W {
                for x in 1..=W {
                    let at = o * P * P + y * P + x;
                    sum += a2[at];
                    if a2[at] > best.0 {
                        best = (a2[at], at);
                    }
                }
            }
            head_in.push(sum / (W * W) as f32);
            maxes[o] = best.0;
            argmax[o] = best.1;
        }
        head_in.extend(maxes);
        Forward {
            a1,
            a2,
            argmax,
            head_in,
        }
    }

    /// The predicted points still to come (÷ `SCALE`) after a position.
    pub fn value(&self, seen: &Seen) -> f32 {
        self.head.predict(&self.forward(seen).head_in, &[])
    }

    /// Filter parameters, in the order their gradient lists them.
    fn filter_params(&self) -> usize {
        self.k1.len() + self.b1.len() + self.k2.len() + self.b2.len()
    }

    /// One Adam step on the mean squared error over a batch; returns it.
    pub fn train(&mut self, xs: &[&Seen], ys: &[f32], rate: f32) -> f32 {
        let mut head_grad = vec![0.0f32; self.head.params()];
        let mut grad = vec![0.0f32; self.filter_params()];
        let loss: f32 = xs
            .iter()
            .zip(ys)
            .map(|(seen, &y)| self.gradient(seen, y, &mut head_grad, &mut grad))
            .sum();
        let batch = xs.len() as f32;
        self.head.apply(&head_grad, batch, rate);
        let params = self
            .k1
            .iter_mut()
            .chain(self.b1.iter_mut())
            .chain(self.k2.iter_mut())
            .chain(self.b2.iter_mut());
        self.adam.step(params, &grad, batch, rate);
        loss / batch
    }

    /// The squared error for one position against `y`; adds its gradient to
    /// `head_grad` (the head's parameters) and `grad` (the filters': layer
    /// 1's weights and biases, then layer 2's).
    fn gradient(&self, seen: &Seen, y: f32, head_grad: &mut [f32], grad: &mut [f32]) -> f32 {
        let (c1, c2) = (self.c1, self.c2);
        let (gk1, rest) = grad.split_at_mut(self.k1.len());
        let (gb1, rest) = rest.split_at_mut(c1);
        let (gk2, gb2) = rest.split_at_mut(self.k2.len());
        {
            let f = self.forward(seen);
            let (loss, dhead) = self.head.backward(&f.head_in, &[], y, head_grad, true);
            // Back through the pooling: the mean spreads evenly, the max
            // goes to where it was.
            let mut d2 = vec![0.0f32; c2 * P * P];
            for o in 0..c2 {
                let dmean = dhead[FEATURES + o] / (W * W) as f32;
                let dmax = dhead[FEATURES + c2 + o];
                for yy in 1..=W {
                    for xx in 1..=W {
                        let at = o * P * P + yy * P + xx;
                        if f.a2[at] > 0.0 {
                            d2[at] = dmean + if at == f.argmax[o] { dmax } else { 0.0 };
                        }
                    }
                }
            }
            // Back through layer 2.
            let mut d1 = vec![0.0f32; c1 * P * P];
            for o in 0..c2 {
                let dout = &d2[o * P * P..(o + 1) * P * P];
                for yy in 1..=W {
                    gb2[o] += dout[yy * P + 1..yy * P + 1 + W].iter().sum::<f32>();
                }
                for i in 0..c1 {
                    let input = &f.a1[i * P * P..(i + 1) * P * P];
                    let k = (o * c1 + i) * 9;
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let w = self.k2[k + dy * 3 + dx];
                            let mut g = 0.0;
                            for yy in 1..=W {
                                let src = (yy + dy - 1) * P + dx;
                                let row = &dout[yy * P + 1..yy * P + 1 + W];
                                for (x, d) in row.iter().enumerate() {
                                    g += d * input[src + x];
                                    d1[i * P * P + src + x] += d * w;
                                }
                            }
                            gk2[k + dy * 3 + dx] += g;
                        }
                    }
                }
            }
            // Back through layer 1's ReLU, to its weights (the picture's set
            // cells only).
            for i in 0..c1 {
                for at in i * P * P..(i + 1) * P * P {
                    if f.a1[at] <= 0.0 {
                        d1[at] = 0.0;
                    }
                }
                for yy in 1..=W {
                    gb1[i] += d1[i * P * P + yy * P + 1..i * P * P + yy * P + 1 + W]
                        .iter()
                        .sum::<f32>();
                }
            }
            for &k in &seen.picture {
                let k = k as usize;
                let (i, r, c) = (k / (W * W), k / W % W, k % W);
                for o in 0..c1 {
                    for dy in 0..3 {
                        for dx in 0..3 {
                            gk1[(o * C0 + i) * 9 + dy * 3 + dx] +=
                                d1[o * P * P + (r + 2 - dy) * P + (c + 2 - dx)];
                        }
                    }
                }
            }
            loss
        }
    }

    /// The weights as text: a `conv c1 c2` line, the filters, the head, and
    /// then the screen after a `screen` line.
    pub fn to_text(&self) -> String {
        let line = |xs: &[f32], ys: &[f32]| {
            let mut s: String = xs.iter().chain(ys).map(|p| format!("{p} ")).collect();
            s.push('\n');
            s
        };
        let screen = self
            .screen
            .as_ref()
            .map_or(String::new(), |s| format!("screen\n{}", s.to_text()));
        format!(
            "conv {} {}\n{}{}{}{screen}",
            self.c1,
            self.c2,
            line(&self.k1, &self.b1),
            line(&self.k2, &self.b2),
            self.head.to_text()
        )
    }

    /// Weights saved by [`ConvNet::to_text`].
    pub fn from_text(text: &str) -> Option<ConvNet> {
        let mut lines = text.splitn(4, '\n');
        let mut first = lines.next()?.split_whitespace();
        if first.next()? != "conv" {
            return None;
        }
        let c1: usize = first.next()?.parse().ok()?;
        let c2: usize = first.next()?.parse().ok()?;
        let nums = |line: &str| -> Option<Vec<f32>> {
            line.split_whitespace().map(|s| s.parse().ok()).collect()
        };
        let l1 = nums(lines.next()?)?;
        let l2 = nums(lines.next()?)?;
        let rest = lines.next()?;
        let (head, screen) = match rest.split_once("screen\n") {
            Some((head, screen)) => (head, Some(Net::from_text(screen)?)),
            None => (rest, None),
        };
        let mut net = ConvNet::new(c1, c2, Net::from_text(head)?, &mut Rng::new(0));
        net.screen = screen;
        if l1.len() != net.k1.len() + c1 || l2.len() != net.k2.len() + c2 {
            return None;
        }
        let (k1, b1) = l1.split_at(net.k1.len());
        net.k1.copy_from_slice(k1);
        net.b1.copy_from_slice(b1);
        let (k2, b2) = l2.split_at(net.k2.len());
        net.k2.copy_from_slice(k2);
        net.b2.copy_from_slice(b2);
        Some(net)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::learn::{features, FEATURES};

    fn positions(n: usize, seed: u64) -> Vec<Seen> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| {
                let tiles = crate::game::shuffled_tiles(&mut rng);
                let mut board = Board::new();
                for &v in &tiles[..6 + rng.below(8)] {
                    let moves = board.find_valid_moves(v);
                    board.place(v, moves[rng.below(moves.len())]).unwrap();
                }
                features(&board, &[1; 10])
            })
            .collect()
    }

    #[test]
    fn starts_out_predicting_as_the_summary_network_does() {
        let mut rng = Rng::new(4);
        let net = Net::new(&[FEATURES, 8, 1], &mut rng);
        let conv = ConvNet::from_summary_net(&net, 4, 3, &mut rng);
        for seen in positions(5, 1) {
            assert!((conv.value(&seen) - net.value(&seen)).abs() < 1e-5);
        }
        let back = ConvNet::from_text(&conv.to_text()).unwrap();
        let seen = &positions(1, 2)[0];
        assert_eq!(back.value(seen), conv.value(seen));
        assert_eq!(back.screen().map(|s| s.value(seen)), Some(net.value(seen)));
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = Rng::new(5);
        let head = Net::new(&[FEATURES + 2 * 3, 6, 1], &mut rng);
        let mut net = ConvNet::new(4, 3, head, &mut rng);
        // Biases off zero, as after some training: at exactly zero every
        // empty cell sits on a ReLU's kink, where a finite difference can't
        // measure the slope.
        for b in net.b1.iter_mut().chain(net.b2.iter_mut()) {
            *b = 0.05 + 0.1 * crate::learn::normal(&mut rng).abs();
        }
        for seen in positions(3, 3) {
            let y = 0.7;
            let mut head_grad = vec![0.0f32; net.head.params()];
            let mut grad = vec![0.0f32; net.filter_params()];
            net.gradient(&seen, y, &mut head_grad, &mut grad);
            let loss = |n: &ConvNet| (n.value(&seen) as f64 - y as f64).powi(2);
            // Layer 1's weights, then its biases, then layer 2's.
            let (n1, nb1, n2) = (net.k1.len(), net.c1, net.k2.len());
            for idx in [
                3,
                41,
                n1 + 1,
                n1 + nb1 + 5,
                n1 + nb1 + 60,
                n1 + nb1 + n2 + 1,
            ] {
                let h = 1e-3f32;
                let nudge = |n: &mut ConvNet, by: f32| {
                    let p = if idx < n1 {
                        &mut n.k1[idx]
                    } else if idx < n1 + nb1 {
                        &mut n.b1[idx - n1]
                    } else if idx < n1 + nb1 + n2 {
                        &mut n.k2[idx - n1 - nb1]
                    } else {
                        &mut n.b2[idx - n1 - nb1 - n2]
                    };
                    *p += by;
                };
                let (mut plus, mut minus) = (net.clone(), net.clone());
                nudge(&mut plus, h);
                nudge(&mut minus, -h);
                let numeric = ((loss(&plus) - loss(&minus)) / (2.0 * h as f64)) as f32;
                let analytic = grad[idx];
                assert!(
                    (numeric - analytic).abs() <= 0.05 * numeric.abs().max(analytic.abs()) + 1e-3,
                    "parameter {idx}: numeric {numeric}, analytic {analytic}"
                );
            }
        }
    }
}
