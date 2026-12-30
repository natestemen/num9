//! Ports of the strategies from the Python `num9/strategies.py`.
//!
//! Each strategy is split into a deterministic [`Strategy::decide`] step, which
//! returns the legal moves plus the indices the Python version would hand to
//! `random.choice`, and the random pick itself. That split is what lets
//! `tests/golden.rs` check the ports decision-by-decision.

use crate::board::{Board, Move};
use crate::brain::{Brain, Search, Thinker};
use crate::endgame;
use crate::game::TILES;
use crate::ideas::Ideas;
use crate::learn::{self, left_after, Lookahead, Model};
use crate::matching;
use crate::piece::shape;
use crate::ready;
use crate::rng::Rng;
use crate::rollout::{self, MonteCarlo};
use crate::support::{values_to_come, Support};

/// Weights for [`Strategy::SolidBaseHighTop`]; defaults match the Python ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidWeights {
    pub fill_weight: f64,
    pub hole_penalty: f64,
    pub support_weight: f64,
    pub edge_weight: f64,
    pub height_weight: f64,
    pub aspect_penalty_weight: f64,
    pub low_height_penalty_weight: f64,
}

impl Default for SolidWeights {
    fn default() -> Self {
        SolidWeights {
            fill_weight: 0.3866522473060556,
            hole_penalty: 0.2285685361703878,
            support_weight: 6.522728683569122,
            edge_weight: 2.209594713525341,
            height_weight: 13.939406411565585,
            aspect_penalty_weight: 2.3253084372479393,
            low_height_penalty_weight: 9.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Strategy {
    PlaceRandomly,
    GoUpRandomly,
    EdgesThenUp,
    SolidBaseHighTop(SolidWeights),
    MaximizeLookahead,
    /// `EdgesThenUp` with a tunable cut-off: pieces worth at most `max_low`
    /// go on the base layer, the rest as high as possible; ties broken by
    /// most edges touching. In the last `endgame` tiles of the game every
    /// piece goes as high as possible (nothing is left to build on).
    /// `EdgesThenUp` is `LowToBase { max_low: 1, endgame: 0 }`.
    LowToBase {
        max_low: u8,
        endgame: u8,
    },
    /// Pick the candidate move with the best average final score over
    /// simulated continuations (see [`crate::rollout`]).
    MonteCarlo(MonteCarlo),
    /// `LowToBase`, except that a tile going up also weighs the support it
    /// strands: cells of the level below that no tile still to come could
    /// rest on any more (see [`crate::support`]). Spots on the level are
    /// scored `edges touching - weight × cells stranded`.
    KeepSupport {
        max_low: u8,
        endgame: u8,
        weight: f64,
    },
    /// `LowToBase` built to climb: once the ground holds `ground_cap` tiles,
    /// low tiles go up too (as support for the levels above), and a tile
    /// going up loses `compact` per cell it widens its level's bounding box
    /// by, keeping the upper levels tight enough to build on. With
    /// `support` above 0, spots are scored as in `KeepSupport` with that
    /// weight instead (and `compact` is ignored). With `ground_cap` 20 and
    /// `compact` and `support` 0 it is `LowToBase`.
    Climb {
        max_low: u8,
        endgame: u8,
        ground_cap: u8,
        compact: f64,
        support: f64,
    },
    /// The move worth most now plus `weight` × the readiness after it: how
    /// high the tiles still to come worth at least `min_value` could go if
    /// they arrived now, each on its own pad (see [`crate::ready`]); plus
    /// `room` × the [`crate::matching`] estimate. Ties: most edges touching.
    Ready {
        weight: f64,
        min_value: u8,
        base: u8,
        room: f64,
        toward: f64,
        top: u8,
    },
    /// The move scoring most now plus `weight` × the points the tiles still
    /// to come could earn after it (see [`crate::matching`]); ties broken by
    /// most edges touching. The estimate is optimistic (it ignores the order
    /// the tiles come in): 0.4 does best, and 0.3 to 0.6 nearly as well.
    Matching {
        weight: f64,
    },
    /// Each member votes for every move it finds best; the moves with the
    /// most votes win. A spec gives the members' specs, with
    /// `/` for the `:` and `,` inside them:
    /// `committee:members=matching+keep_support/weight=0.2`.
    Committee(Vec<Strategy>),
    /// One strategy for the opening, then another from the tile numbered
    /// `at` (from 0) on: `relay:first=matching,then=low_to_base,at=10`.
    Relay {
        first: Box<Strategy>,
        then: Box<Strategy>,
        at: usize,
    },
    /// `player`, but the `last` tiles, the one in hand among them, are played
    /// perfectly (see [`crate::endgame`]). In a spec it is a setting of any
    /// strategy: `mix:perfect=4`.
    Perfect {
        player: Box<Strategy>,
        last: usize,
    },
    /// The move worth most by a mix of simple ideas (see [`crate::ideas`]).
    /// From a spec: `ideas:patience=4,edges=0.3`, a weight for each idea
    /// wanted; `vote=1` has them vote, `top=K` looks one tile ahead.
    Ideas(Ideas),
    /// The move worth most now plus what a network taught by self-play
    /// predicts is still to come (see [`crate::learn`] and `bin/selfplay`),
    /// looking one tile ahead if `look` says so. From a spec:
    /// `learned:file=PATH,top=K,samples=S` (by default runs/selfplay/best.txt,
    /// no lookahead).
    Learned {
        net: Box<Model>,
        look: Lookahead,
    },
    /// The same idea with a deeper, faster network (see [`crate::brain`] and
    /// `bin/teach`). From a spec: `brain:file=PATH,keep=K,top=T,samples=S`,
    /// `top2` and `samples2` to look a second tile ahead and `top3` a third
    /// (with `margin`, only after moves that close to the best), `cut` and
    /// `keep2` to look into fewer moves, and `finish` to search the last
    /// tiles to the end; `threads` shares one decision among cores (by
    /// default runs/brain/latest.txt, no lookahead).
    Brain {
        net: Box<Brain>,
        search: Search,
    },
}

/// A strategy's deterministic output: pick uniformly among `moves[candidates[k]]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub moves: Vec<Move>,
    pub candidates: Vec<usize>,
}

impl Decision {
    pub fn candidate_moves(&self) -> impl Iterator<Item = Move> + '_ {
        self.candidates.iter().map(|&k| self.moves[k])
    }
}

impl Strategy {
    pub const NAMES: [&'static str; 8] = [
        "place_randomly",
        "go_up_randomly",
        "edges_then_up",
        "solid_base_high_top",
        "maximize_lookahead",
        "low_to_base",
        "monte_carlo",
        "keep_support",
    ];

    /// Look a strategy up by the name used in `benchmark_strategies.py`
    /// (the Python function names are accepted too).
    pub fn from_name(name: &str) -> Option<Strategy> {
        Some(match name {
            "place_randomly" => Strategy::PlaceRandomly,
            "go_up_randomly" => Strategy::GoUpRandomly,
            "edges_then_up" | "choose_move_with_most_edges_touching" => Strategy::EdgesThenUp,
            "solid_base_high_top" | "choose_solid_base_high_top" => {
                Strategy::SolidBaseHighTop(SolidWeights::default())
            }
            "maximize_lookahead" => Strategy::MaximizeLookahead,
            "low_to_base" => Strategy::LowToBase {
                max_low: 4,
                endgame: 4,
            },
            "monte_carlo" => Strategy::MonteCarlo(MonteCarlo::default()),
            // Weights from 0.1 to 0.25 do about equally well; stranding as
            // the main criterion (a large weight) gains much less.
            "keep_support" => Strategy::KeepSupport {
                max_low: 4,
                endgame: 4,
                weight: 0.15,
            },
            "matching" => Strategy::Matching { weight: 0.4 },
            "ready" => Strategy::Ready {
                weight: 1.0,
                min_value: 8,
                base: 0,
                room: 0.0,
                toward: 0.0,
                top: 0,
            },
            "climb" => Strategy::Climb {
                max_low: 4,
                endgame: 4,
                ground_cap: 10,
                compact: 0.0,
                support: 0.0,
            },
            "ideas" => Strategy::Ideas(Ideas::default()),
            "mix" => Strategy::Ideas(Ideas::mix()),
            "committee" => Strategy::Committee(Vec::new()),
            "relay" => Strategy::Relay {
                first: Box::new(Strategy::from_name("matching")?),
                then: Box::new(Strategy::from_name("low_to_base")?),
                at: 10,
            },
            _ => return None,
        })
    }

    /// A strategy by name with optional settings after a colon, e.g.
    /// `monte_carlo:rollouts=128,policy=keep_support` or
    /// `keep_support:weight=0.2`. Settings: `max_low`, `endgame` (low_to_base,
    /// keep_support), `weight` (keep_support, matching), `rollouts`,
    /// `per_layer`, `halving` (1 or 0), `policy` (monte_carlo; the policy is
    /// a plain strategy name). Any strategy takes `perfect`, how many of the
    /// last tiles to play perfectly.
    pub fn from_spec(spec: &str) -> Result<Strategy, String> {
        let (name, settings) = spec.split_once(':').unwrap_or((spec, ""));
        let perfect = |kv: &&str| kv.starts_with("perfect=");
        if let Some(setting) = settings.split(',').find(perfect) {
            let last = setting["perfect=".len()..].parse();
            let last = last.map_err(|_| format!("bad value in {setting:?}"))?;
            let others: Vec<&str> = settings.split(',').filter(|kv| !perfect(kv)).collect();
            let player = Strategy::from_spec(&format!("{name}:{}", others.join(",")))?;
            return Ok(Strategy::Perfect {
                player: Box::new(player),
                last,
            });
        }
        if name == "learned" {
            let mut path = "runs/selfplay/best.txt";
            let mut look = Lookahead { top: 0, samples: 0 };
            for setting in settings.split(',').filter(|kv| !kv.is_empty()) {
                let bad = || format!("learned takes file, top and samples, not {setting:?}");
                match setting.split_once('=').ok_or_else(bad)? {
                    ("file", p) => path = p,
                    ("top", k) => look.top = k.parse().map_err(|_| bad())?,
                    ("samples", k) => look.samples = k.parse().map_err(|_| bad())?,
                    _ => return Err(bad()),
                }
            }
            let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let net = Model::from_text(&text).ok_or_else(|| format!("{path}: not a network"))?;
            return Ok(Strategy::Learned {
                net: Box::new(net),
                look,
            });
        }
        if name == "brain" {
            let mut path = "runs/brain/latest.txt";
            let mut search = Search::default();
            for setting in settings.split(',').filter(|kv| !kv.is_empty()) {
                let bad = || {
                    format!(
                        "brain takes file, keep, top, samples, top2, samples2, top3, keep2, cut, finish, margin and threads, not {setting:?}"
                    )
                };
                let (key, value) = setting.split_once('=').ok_or_else(bad)?;
                let to = match key {
                    "file" => {
                        path = value;
                        continue;
                    }
                    "margin" => {
                        search.margin = value.parse().map_err(|_| bad())?;
                        continue;
                    }
                    "cut" => {
                        search.cut = value.parse().map_err(|_| bad())?;
                        continue;
                    }
                    "keep" => &mut search.keep,
                    "keep2" => &mut search.keep2,
                    "top" => &mut search.top,
                    "samples" => &mut search.samples,
                    "top3" => &mut search.top3,
                    "top2" => &mut search.top2,
                    "samples2" => &mut search.samples2,
                    "finish" => &mut search.finish,
                    "threads" => &mut search.threads,
                    _ => return Err(bad()),
                };
                *to = value.parse().map_err(|_| bad())?;
            }
            let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let net = Brain::from_text(&text).ok_or_else(|| format!("{path}: not a brain"))?;
            return Ok(Strategy::Brain {
                net: Box::new(net),
                search,
            });
        }
        let mut s =
            Strategy::from_name(name).ok_or_else(|| format!("unknown strategy {name:?}"))?;
        for setting in settings.split(',').filter(|kv| !kv.is_empty()) {
            let (key, value) = setting
                .split_once('=')
                .ok_or_else(|| format!("expected key=value, got {setting:?}"))?;
            let bad = || format!("bad value {value:?} for {key}");
            let int = || value.parse::<u8>().map_err(|_| bad());
            match (&mut s, key) {
                (
                    Strategy::LowToBase { max_low, .. }
                    | Strategy::KeepSupport { max_low, .. }
                    | Strategy::Climb { max_low, .. },
                    "max_low",
                ) => *max_low = int()?,
                (
                    Strategy::LowToBase { endgame, .. }
                    | Strategy::KeepSupport { endgame, .. }
                    | Strategy::Climb { endgame, .. },
                    "endgame",
                ) => *endgame = int()?,
                (Strategy::Committee(members), "members") => {
                    *members = value.split('+').map(nested).collect::<Result<_, _>>()?;
                }
                (Strategy::Relay { first, .. }, "first") => **first = nested(value)?,
                (Strategy::Relay { then, .. }, "then") => **then = nested(value)?,
                (Strategy::Relay { at, .. }, "at") => *at = int()? as usize,
                (Strategy::Ideas(ideas), "file") => *ideas = Ideas::from_file(value)?,
                (Strategy::Ideas(ideas), _) => {
                    if !ideas.set(key, value.parse().map_err(|_| bad())?) {
                        let ideas = crate::ideas::NAMES.join(", ");
                        return Err(format!("ideas are {ideas}, not {key:?}"));
                    }
                }
                (Strategy::Climb { ground_cap, .. }, "ground_cap") => *ground_cap = int()?,
                (Strategy::Ready { weight, .. }, "weight") => {
                    *weight = value.parse().map_err(|_| bad())?
                }
                (Strategy::Ready { min_value, .. }, "min") => *min_value = int()?,
                (Strategy::Ready { base, .. }, "base") => *base = int()?,
                (Strategy::Ready { top, .. }, "top") => *top = int()?,
                (Strategy::Ready { toward, .. }, "toward") => {
                    *toward = value.parse().map_err(|_| bad())?
                }
                (Strategy::Ready { room, .. }, "room") => {
                    *room = value.parse().map_err(|_| bad())?
                }
                (Strategy::Climb { compact, .. }, "compact") => {
                    *compact = value.parse().map_err(|_| bad())?
                }
                (Strategy::Climb { support, .. }, "support") => {
                    *support = value.parse().map_err(|_| bad())?
                }
                (
                    Strategy::KeepSupport { weight, .. } | Strategy::Matching { weight, .. },
                    "weight",
                ) => *weight = value.parse().map_err(|_| bad())?,
                (Strategy::MonteCarlo(mc), "rollouts") => {
                    mc.rollouts = value.parse().map_err(|_| bad())?
                }
                (Strategy::MonteCarlo(mc), "per_layer") => {
                    mc.per_layer = value.parse().map_err(|_| bad())?
                }
                (Strategy::MonteCarlo(mc), "halving") => {
                    mc.halving = value == "1" || value == "true"
                }
                (Strategy::MonteCarlo(mc), "policy") => {
                    *mc.policy = nested(value)?;
                }
                (Strategy::MonteCarlo(mc), "hindsight") => {
                    mc.hindsight = value.parse().map_err(|_| bad())?
                }
                (Strategy::MonteCarlo(mc), "hindsight_per_layer") => {
                    mc.hindsight_per_layer = value.parse().map_err(|_| bad())?
                }
                (Strategy::MonteCarlo(mc), "boost") => {
                    mc.boost = value.parse().map_err(|_| bad())?
                }
                (Strategy::MonteCarlo(mc), "boost_per_layer") => {
                    mc.boost_per_layer = value.parse().map_err(|_| bad())?
                }
                (Strategy::MonteCarlo(mc), "boost_turns") => {
                    let (a, b) = value.split_once('-').ok_or_else(bad)?;
                    mc.boost_turns = (a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?)
                }
                _ => return Err(format!("{name} has no setting {key:?}")),
            }
        }
        if matches!(&s, Strategy::Committee(members) if members.is_empty()) {
            return Err("a committee needs members=SPEC+SPEC".into());
        }
        Ok(s)
    }

    pub fn decide(&self, board: &Board, value: u8) -> Decision {
        let moves = board.find_valid_moves(value);
        let candidates = match self {
            Strategy::PlaceRandomly => (0..moves.len()).collect(),
            Strategy::GoUpRandomly => go_up_randomly(&moves),
            Strategy::EdgesThenUp => edges_then_up(board, value, &moves, Some(1)),
            Strategy::LowToBase { max_low, endgame } => {
                let tiles_left = TILES.saturating_sub(board.pieces().len());
                let max_low = (tiles_left > *endgame as usize).then_some(*max_low);
                edges_then_up(board, value, &moves, max_low)
            }
            Strategy::KeepSupport {
                max_low,
                endgame,
                weight,
            } => {
                let tiles_left = TILES.saturating_sub(board.pieces().len());
                let max_low = (tiles_left > *endgame as usize).then_some(*max_low);
                keep_support(board, value, &moves, max_low, *weight)
            }
            Strategy::Climb {
                max_low,
                endgame,
                ground_cap,
                compact,
                support,
            } => {
                let tiles_left = TILES.saturating_sub(board.pieces().len());
                let on_ground = board.pieces().iter().filter(|p| p.mv.layer == 0).count();
                let low = tiles_left > *endgame as usize
                    && value <= *max_low
                    && on_ground < *ground_cap as usize;
                if *support > 0.0 {
                    // keep_support goes to the ground exactly when given a
                    // max_low at least the tile's value.
                    keep_support(board, value, &moves, low.then_some(value), *support)
                } else {
                    climb(board, value, &moves, low, *compact)
                }
            }
            Strategy::MonteCarlo(mc) => rollout::monte_carlo(board, value, &moves, mc),
            Strategy::Ideas(ideas) => ideas.best(board, value, &moves),
            Strategy::Committee(members) => {
                let mut votes = vec![0; moves.len()];
                for member in members {
                    let liked = member.decide(board, value).candidates;
                    liked.into_iter().for_each(|k| votes[k] += 1);
                }
                let most = votes.iter().copied().max().unwrap_or(0);
                (0..moves.len()).filter(|&k| votes[k] == most).collect()
            }
            Strategy::Relay { first, then, at } => {
                let now = if board.pieces().len() < *at {
                    first
                } else {
                    then
                };
                now.decide(board, value).candidates
            }
            Strategy::Perfect { player, last } => {
                let mut best = None;
                if TILES.saturating_sub(board.pieces().len()) <= *last {
                    best = endgame::best(board, value, &left_after(board, value));
                }
                match best {
                    Some((best, _)) => moves.iter().position(|&m| m == best).into_iter().collect(),
                    None => player.decide(board, value).candidates,
                }
            }
            Strategy::Matching { weight } => by_matching(board, value, &moves, *weight),
            Strategy::Ready {
                weight,
                min_value,
                base,
                room,
                toward,
                top,
            } => {
                if *top > 0 {
                    let w = ready::Weights {
                        weight: *weight,
                        min_value: *min_value,
                        base: *base as usize,
                        room: *room,
                        toward: *toward,
                    };
                    return Decision {
                        candidates: ready::lookahead(board, value, &moves, w, *top as usize),
                        moves,
                    };
                }
                let worths = ready::worths(
                    board,
                    value,
                    &moves,
                    *weight,
                    *min_value,
                    *base as usize,
                    *room,
                    *toward,
                );
                best_then_edges(board, value, &moves, &worths)
            }
            Strategy::Learned { net, look } => {
                let (mv, _) = learn::choose(net, board, value, *look, 0.0, &mut Rng::new(0));
                vec![moves.iter().position(|&m| m == mv).expect("a legal move")]
            }
            Strategy::Brain { net, search } => {
                let mut rng = Rng::new((board.score() as u64) << 8 | board.pieces().len() as u64);
                let mut thinker = Thinker::new(net);
                let (mv, _) = thinker.consider(&mut board.clone(), value, *search, &mut rng)[0];
                vec![moves.iter().position(|&m| m == mv).expect("a legal move")]
            }
            Strategy::SolidBaseHighTop(w) => solid_base_high_top(board, value, &moves, w),
            Strategy::MaximizeLookahead => maximize_lookahead(board, value, &moves),
        };
        Decision { moves, candidates }
    }

    pub fn choose(&self, board: &Board, value: u8, rng: &mut Rng) -> Move {
        let d = self.decide(board, value);
        d.moves[*rng.choose(&d.candidates)]
    }
}

/// A strategy inside another's spec: `name/key=value/key=value`.
fn nested(spec: &str) -> Result<Strategy, String> {
    Strategy::from_spec(&spec.replacen('/', ":", 1).replace('/', ","))
}

fn indices_on_layer(moves: &[Move], layer: usize) -> Vec<usize> {
    (0..moves.len())
        .filter(|&k| moves[k].layer == layer)
        .collect()
}

fn max_layer(moves: &[Move]) -> usize {
    moves.iter().map(|m| m.layer).max().unwrap()
}

fn go_up_randomly(moves: &[Move]) -> Vec<usize> {
    indices_on_layer(moves, max_layer(moves))
}

/// Pieces worth at most `max_low` (if any) on the base layer, the rest as
/// high as possible; then most edges touching.
fn edges_then_up(board: &Board, value: u8, moves: &[Move], max_low: Option<u8>) -> Vec<usize> {
    let options = if max_low.is_some_and(|m| value <= m) {
        indices_on_layer(moves, 0)
    } else {
        // When every move is on one layer this keeps them all, as in Python.
        indices_on_layer(moves, max_layer(moves))
    };
    let edges: Vec<u32> = options
        .iter()
        .map(|&k| board.num_edges_touching(value, moves[k]))
        .collect();
    let best = *edges.iter().max().unwrap();
    options
        .iter()
        .zip(&edges)
        .filter(|(_, &e)| e == best)
        .map(|(&k, _)| k)
        .collect()
}

/// On the ground if `low`, else as high as possible; then most edges
/// touching, less `compact` per cell the level's bounding box grows by
/// (above the ground only).
fn climb(board: &Board, value: u8, moves: &[Move], low: bool, compact: f64) -> Vec<usize> {
    let options = if low {
        indices_on_layer(moves, 0)
    } else {
        indices_on_layer(moves, max_layer(moves))
    };
    let scores: Vec<f64> = options
        .iter()
        .map(|&k| {
            let mv = moves[k];
            let edges = board.num_edges_touching(value, mv) as f64;
            if compact == 0.0 || mv.layer == 0 {
                return edges;
            }
            let s = shape(value, mv.rot);
            let (a, b, c, d) = (mv.i, mv.i + s.h - 1, mv.j, mv.j + s.w - 1);
            let growth = match board.layer_bbox(mv.layer) {
                Some((a0, b0, c0, d0)) => {
                    let area =
                        |a: usize, b: usize, c: usize, d: usize| ((b - a + 1) * (d - c + 1)) as f64;
                    area(a0.min(a), b0.max(b), c0.min(c), d0.max(d)) - area(a0, b0, c0, d0)
                }
                None => 0.0,
            };
            edges - compact * growth
        })
        .collect();
    let best = scores.iter().cloned().fold(f64::MIN, f64::max);
    options
        .iter()
        .zip(&scores)
        .filter(|(_, &s)| s == best)
        .map(|(&k, _)| k)
        .collect()
}

/// `edges_then_up`, but spots above the ground lose `weight` per cell of
/// support they strand on the level below.
fn keep_support(
    board: &Board,
    value: u8,
    moves: &[Move],
    max_low: Option<u8>,
    weight: f64,
) -> Vec<usize> {
    let options = if max_low.is_some_and(|m| value <= m) {
        indices_on_layer(moves, 0)
    } else {
        indices_on_layer(moves, max_layer(moves))
    };
    let layer = moves[options[0]].layer;
    let values = values_to_come(board, value);
    let support = Support::new(board, layer);
    let before = support.as_ref().map(|s| s.usable(&values));
    let scores: Vec<f64> = options
        .iter()
        .map(|&k| {
            let mv = moves[k];
            let edges = board.num_edges_touching(value, mv) as f64;
            match (&support, &before) {
                (Some(s), Some(b)) => edges - weight * s.stranded_by(b, value, mv, &values) as f64,
                _ => edges,
            }
        })
        .collect();
    let best = scores.iter().cloned().fold(f64::MIN, f64::max);
    options
        .iter()
        .zip(&scores)
        .filter(|(_, &s)| s == best)
        .map(|(&k, _)| k)
        .collect()
}

/// The moves with the highest worth, then most edges touching.
fn best_then_edges(board: &Board, value: u8, moves: &[Move], worths: &[f64]) -> Vec<usize> {
    let scores: Vec<(f64, u32)> = worths
        .iter()
        .zip(moves)
        .map(|(&w, &mv)| (w, board.num_edges_touching(value, mv)))
        .collect();
    let best = scores.iter().copied().fold((f64::MIN, 0), |a, s| {
        if s.0 > a.0 || (s.0 == a.0 && s.1 > a.1) {
            s
        } else {
            a
        }
    });
    (0..moves.len()).filter(|&k| scores[k] == best).collect()
}

/// The moves with the most points now plus `weight` × the estimate of what
/// the tiles still to come can earn after them, then most edges touching.
fn by_matching(board: &Board, value: u8, moves: &[Move], weight: f64) -> Vec<usize> {
    let scores: Vec<(f64, u32)> = matching::worths(board, value, moves, weight)
        .into_iter()
        .zip(moves)
        .map(|(w, &mv)| (w, board.num_edges_touching(value, mv)))
        .collect();
    let best = scores.iter().copied().fold((f64::MIN, 0), |a, s| {
        if s.0 > a.0 || (s.0 == a.0 && s.1 > a.1) {
            s
        } else {
            a
        }
    });
    (0..moves.len()).filter(|&k| scores[k] == best).collect()
}

/// Score of one move under `choose_solid_base_high_top`. The arithmetic is
/// done in the same order as the Python expression so results are bit-identical.
pub fn solid_score(board: &Board, value: u8, mv: Move, w: &SolidWeights) -> f64 {
    let s = shape(value, mv.rot);
    let piece_tiles = s.tiles;

    // Layer after placing: legal moves never overlap, so fill just adds up.
    let fill = board.layer_fill(mv.layer) + piece_tiles;
    let piece_bb = (mv.i, mv.i + s.h - 1, mv.j, mv.j + s.w - 1);
    let (min_i, max_i, min_j, max_j) = match board.layer_bbox(mv.layer) {
        Some((a, b, c, d)) => (
            a.min(piece_bb.0),
            b.max(piece_bb.1),
            c.min(piece_bb.2),
            d.max(piece_bb.3),
        ),
        None => piece_bb,
    };
    // Every rotation of every piece fills its first/last row and column, so the
    // piece's bounding box is exactly its array's extent.
    let height_span = (max_i - min_i + 1) as i64;
    let width_span = (max_j - min_j + 1) as i64;
    let holes = height_span * width_span - fill as i64;

    let edges = board.num_edges_touching(value, mv);

    let support_ratio = if mv.layer > 0 && piece_tiles > 0 {
        board.support_overlap(value, mv) as f64 / piece_tiles as f64
    } else {
        1.0
    };

    let v = value as i64;
    let layer = mv.layer as i64;
    let height_score = v * layer;
    let aspect_ratio = height_span.max(width_span) as f64 / height_span.min(width_span) as f64;
    let aspect_penalty = aspect_ratio - 1.0;
    let low_height_penalty = v * (2 - layer).max(0);

    w.fill_weight * fill as f64 - w.hole_penalty * holes as f64
        + w.support_weight * support_ratio
        + w.edge_weight * edges as f64
        + w.height_weight * height_score as f64
        - w.aspect_penalty_weight * aspect_penalty
        - w.low_height_penalty_weight * low_height_penalty as f64
}

fn solid_base_high_top(board: &Board, value: u8, moves: &[Move], w: &SolidWeights) -> Vec<usize> {
    let scores: Vec<f64> = moves
        .iter()
        .map(|&mv| solid_score(board, value, mv, w))
        .collect();
    // Python's max() keeps the first maximum; any maximum has the same value.
    let best = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let margin = best.abs() * 5e-2 + 1e-6;
    (0..moves.len())
        .filter(|&k| best - scores[k] <= margin)
        .collect()
}

/// Average future score of each move, as in `maximize_lookahead`.
pub fn lookahead_scores(board: &Board, value: u8, moves: &[Move]) -> Vec<f64> {
    // Leftover tiles: two of each value minus those already played. The piece
    // being placed is not yet on the board, so it still counts (as in Python).
    let mut counts = [2i64; 10];
    for p in board.pieces() {
        counts[p.value as usize] -= 1;
    }
    let current_score = board.score();
    let mut tmp = board.clone();
    moves
        .iter()
        .map(|&mv| {
            tmp.place(value, mv).expect("legal move");
            let base_score = current_score + value as i64 * mv.layer as i64;
            let mut total_moves: i64 = 0;
            let mut weighted_layer_sum: i64 = 0;
            for next in 0..10u8 {
                if counts[next as usize] == 0 {
                    continue;
                }
                let per_layer = tmp.count_valid_moves(next);
                let n: i64 = per_layer.iter().map(|&c| c as i64).sum();
                let layer_sum: i64 = (0..per_layer.len())
                    .map(|l| (l * per_layer[l]) as i64)
                    .sum();
                total_moves += counts[next as usize] * n;
                weighted_layer_sum += counts[next as usize] * next as i64 * layer_sum;
            }
            tmp.undo();
            if total_moves == 0 {
                base_score as f64
            } else {
                base_score as f64 + weighted_layer_sum as f64 / total_moves as f64
            }
        })
        .collect()
}

fn maximize_lookahead(board: &Board, value: u8, moves: &[Move]) -> Vec<usize> {
    let scores = lookahead_scores(board, value, moves);
    // First index attaining the maximum, like Python's max() over enumerate().
    let mut best = 0;
    for k in 1..scores.len() {
        if scores[k] > scores[best] {
            best = k;
        }
    }
    vec![best]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::shuffled_tiles;

    #[test]
    fn low_to_base_goes_up_in_the_endgame() {
        let mut rng = Rng::new(5);
        let s = Strategy::LowToBase {
            max_low: 4,
            endgame: 4,
        };
        for _ in 0..20 {
            let mut board = Board::new();
            for value in shuffled_tiles(&mut rng) {
                let d = s.decide(&board, value);
                let top = d.moves.iter().map(|m| m.layer).max().unwrap();
                let layers: Vec<usize> = d.candidate_moves().map(|m| m.layer).collect();
                if TILES - board.pieces().len() <= 4 || value > 4 {
                    assert!(layers.iter().all(|&l| l == top));
                } else {
                    assert!(layers.iter().all(|&l| l == 0));
                }
                board
                    .place(value, d.moves[*rng.choose(&d.candidates)])
                    .unwrap();
            }
        }
    }

    #[test]
    fn committees_vote_and_relays_hand_over() {
        let spec = |s: &str| Strategy::from_spec(s).unwrap();
        let (a, b) = (spec("low_to_base:max_low=3"), spec("matching"));
        let alone = spec("committee:members=matching");
        let two_to_one = spec("committee:members=low_to_base/max_low=3+matching+matching");
        let relay = spec("relay:first=low_to_base/max_low=3,then=matching,at=6");
        assert!(Strategy::from_spec("committee").is_err());
        assert!(Strategy::from_spec("relay:first=nobody").is_err());
        let mut rng = Rng::new(4);
        let mut board = Board::new();
        for (k, value) in shuffled_tiles(&mut rng).into_iter().enumerate() {
            let theirs = b.decide(&board, value);
            assert_eq!(alone.decide(&board, value), theirs);
            let now = if k < 6 { &a } else { &b };
            assert_eq!(relay.decide(&board, value), now.decide(&board, value));
            // Two votes for one move beat one for another.
            let d = two_to_one.decide(&board, value);
            assert!(d.candidates.iter().all(|c| theirs.candidates.contains(c)));
            let mv = d.moves[*rng.choose(&d.candidates)];
            board.place(value, mv).unwrap();
        }
    }

    #[test]
    fn low_to_base_one_is_edges_then_up() {
        let mut rng = Rng::new(2);
        for _ in 0..20 {
            let mut board = Board::new();
            for value in shuffled_tiles(&mut rng) {
                let d = Strategy::EdgesThenUp.decide(&board, value);
                let low = Strategy::LowToBase {
                    max_low: 1,
                    endgame: 0,
                };
                assert_eq!(d, low.decide(&board, value));
                board
                    .place(value, d.moves[*rng.choose(&d.candidates)])
                    .unwrap();
            }
        }
    }

    #[test]
    fn climb_without_a_cap_is_low_to_base() {
        let mut rng = Rng::new(7);
        let climb = Strategy::from_spec("climb:ground_cap=20").unwrap();
        let low = Strategy::from_name("low_to_base").unwrap();
        for _ in 0..20 {
            let mut board = Board::new();
            for value in shuffled_tiles(&mut rng) {
                let d = low.decide(&board, value);
                assert_eq!(d, climb.decide(&board, value));
                board
                    .place(value, d.moves[*rng.choose(&d.candidates)])
                    .unwrap();
            }
        }
    }

    #[test]
    fn climb_with_support_and_no_cap_is_keep_support() {
        let mut rng = Rng::new(9);
        let climb = Strategy::from_spec("climb:ground_cap=20,support=0.15").unwrap();
        let keep = Strategy::from_name("keep_support").unwrap();
        for _ in 0..10 {
            let mut board = Board::new();
            for value in shuffled_tiles(&mut rng) {
                let d = keep.decide(&board, value);
                assert_eq!(d, climb.decide(&board, value));
                board
                    .place(value, d.moves[*rng.choose(&d.candidates)])
                    .unwrap();
            }
        }
    }

    #[test]
    fn climb_sends_low_tiles_up_past_the_cap() {
        let mut rng = Rng::new(8);
        let climb = Strategy::from_spec("climb:ground_cap=6").unwrap();
        for _ in 0..20 {
            let mut board = Board::new();
            for value in shuffled_tiles(&mut rng) {
                let d = climb.decide(&board, value);
                let top = d.moves.iter().map(|m| m.layer).max().unwrap();
                let ground = board.pieces().iter().filter(|p| p.mv.layer == 0).count();
                if ground >= 6 {
                    assert!(d.candidate_moves().all(|m| m.layer == top));
                }
                board
                    .place(value, d.moves[*rng.choose(&d.candidates)])
                    .unwrap();
            }
        }
    }

    #[test]
    fn any_strategy_can_play_the_last_tiles_perfectly() {
        let plain = Strategy::from_spec("matching:weight=0.3").unwrap();
        let spec = "matching:perfect=3,weight=0.3";
        let perfect = Strategy::from_spec(spec).unwrap();
        let expected = Strategy::Perfect {
            player: Box::new(plain.clone()),
            last: 3,
        };
        assert_eq!(perfect, expected);
        assert!(Strategy::from_spec("matching:perfect=x").is_err());
        assert!(Strategy::from_spec("nope:perfect=3").is_err());
        let mut rng = Rng::new(3);
        let mut board = Board::new();
        for (k, v) in shuffled_tiles(&mut rng).into_iter().enumerate() {
            let left = left_after(&board, v);
            let d = perfect.decide(&board, v);
            if k < 17 {
                assert_eq!(d, plain.decide(&board, v));
            } else {
                let best = endgame::best(&board, v, &left).unwrap().0;
                assert_eq!(d.candidate_moves().collect::<Vec<_>>(), [best]);
            }
            board.place(v, d.moves[d.candidates[0]]).unwrap();
        }
    }

    #[test]
    fn specs_set_strategy_settings() {
        let s =
            Strategy::from_spec("monte_carlo:rollouts=16,per_layer=2,policy=keep_support").unwrap();
        let Strategy::MonteCarlo(mc) = s else {
            panic!("{s:?}")
        };
        assert_eq!((mc.rollouts, mc.per_layer), (16, 2));
        assert_eq!(*mc.policy, Strategy::from_name("keep_support").unwrap());
        assert_eq!(
            Strategy::from_spec("matching:weight=0.5"),
            Ok(Strategy::Matching { weight: 0.5 })
        );
        assert_eq!(
            Strategy::from_spec("keep_support:weight=0.5,max_low=3").unwrap(),
            Strategy::KeepSupport {
                max_low: 3,
                endgame: 4,
                weight: 0.5
            }
        );
        assert_eq!(
            Strategy::from_spec("low_to_base").unwrap(),
            Strategy::from_name("low_to_base").unwrap()
        );
        assert!(Strategy::from_spec("low_to_base:weight=1").is_err());
        let Strategy::MonteCarlo(mc) = Strategy::from_spec(
            "monte_carlo:policy=climb/ground_cap=8/compact=0.2,boost=4,boost_turns=5-10",
        )
        .unwrap() else {
            panic!()
        };
        assert_eq!((mc.boost, mc.boost_turns), (4, (5, 10)));
        assert_eq!(
            *mc.policy,
            Strategy::Climb {
                max_low: 4,
                endgame: 4,
                ground_cap: 8,
                compact: 0.2,
                support: 0.0,
            }
        );
        assert_eq!(
            Strategy::from_spec("climb:ground_cap=20")
                .unwrap()
                .decide(&Board::new(), 3),
            Strategy::from_name("low_to_base")
                .unwrap()
                .decide(&Board::new(), 3)
        );
        assert!(Strategy::from_spec("monte_carlo:policy=nope").is_err());
        assert!(Strategy::from_spec("nope").is_err());
    }
}
