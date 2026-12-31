// The engine's thinking about one tile: where it's best put, and what the
// moves are worth. A trained network (rust/src/brain.rs) picks out the likely
// moves, and each is judged by looking ahead: at every tile that may come
// next, and the best reply to it. The engine's own games also look a second
// tile ahead when moves are close. The last four tiles are played perfectly:
// every spot for every one of them, in every order they can come, needs no
// network (rust/src/endgame.rs). The work is shared out among the worker pool.

import { samePlacement, score } from "./game.js";

/// Moves looked ahead from, and replies looked ahead from in their turn.
const TOP = 5;
const REPLIES = 4;
/// With this many tiles to come or fewer, look on to the end of the game.
const FINISH = 4;
/// With this many or fewer, do so for every spot and every reply. A tile more
/// takes about a hundred times as long.
const PERFECT = 3;
/// How many spots to rate perfectly in one job.
const PART = 8;
/// Look a second tile ahead after moves within this many points of the best.
const MARGIN = 1;
/// Skip looking further when that would take longer than this (ms), as it
/// may on a phone (shared out among the workers).
const PATIENCE = 5000;
/// Differences in worth smaller than this are only rounding.
const ROUNDING = 1e-4;

const sum = (xs) => xs.reduce((a, b) => a + b, 0);

/// About how many positions are looked at to judge one reply, with `n` tiles
/// to come after it: right to the end, or a tile ahead. The last tile's
/// points are known without the network, so those looks are quick.
function looks(n, toEnd) {
  if (n < 2) return 0.2;
  return 1 + REPLIES * Math.min(n, 10) * (toEnd ? looks(n - 1, true) : 1);
}

export class Hint {
  /// Think about where to put `value` on `pieces`, also rating the player's
  /// (legal) move `yours` if given. With `deep`, think as hard as the engine
  /// does in its own games. `onUpdate` hears of progress; `done` resolves at
  /// the end (never, if stopped).
  constructor(pool, pieces, value, { yours = null, deep = false, onUpdate = () => {} } = {}) {
    this.pool = pool;
    this.pieces = [...pieces];
    this.placed = pieces.length;
    this.value = value;
    this.askedAt = yours;
    this.onUpdate = onUpdate;
    this.left = Array(10).fill(2);
    for (const v of [value, ...pieces.map((p) => p.value)]) this.left[v]--;
    this.toCome = sum(this.left);
    this.base = score(pieces);
    // The moves considered, what each is worth (once known), and whether it
    // was looked at further than the others.
    this.candidates = [];
    this.worths = null;
    this.further = [];
    this.yours = null;
    this.over = false;
    const more = this.toCome >= 2 && (deep || this.toCome <= FINISH);
    this.stage = { at: 0, of: more ? 2 : 1, done: 0, jobs: 1 };
    this.done = this.think(yours, deep).catch((e) => console.error(e));
  }

  async think(yours, deep) {
    const [first] = await this.ask([{ type: "moves", top: TOP }]);
    this.candidates = first.moves;
    this.ways = first.ways;
    if (yours) {
      const { layer, i, j, rot } = yours;
      this.yours = this.candidates.findIndex((m) => samePlacement(this.value, m, yours));
      if (this.yours < 0) this.yours = this.candidates.push({ layer, i, j, rot }) - 1;
    }
    const perfectly = this.toCome >= 2 && this.toCome <= PERFECT;
    if (!this.forced() && !(perfectly && (await this.perfect()))) {
      // Every move, one tile ahead.
      this.stage = { ...this.stage, at: 0, done: 0 };
      const all = this.candidates.map((_, k) => k);
      const { worths, ms } = await this.look(all, 10, 0, 0);
      this.worths = worths;
      const toEnd = this.toCome <= FINISH;
      const best = Math.max(...worths);
      const picks = toEnd ? all : all.filter((k) => worths[k] >= best - MARGIN);
      const time = (ms / this.pool.size) * (picks.length / all.length) * looks(this.toCome - 1, toEnd);
      if (this.stage.of > 1 && picks.length > 1 && time < PATIENCE) {
        this.stage = { ...this.stage, at: 1, done: 0 };
        this.onUpdate();
        // The heavy looks go out one next tile at a time.
        const { worths: better } = await this.look(picks, 1, REPLIES, toEnd ? FINISH : 0);
        picks.forEach((k, n) => {
          this.worths[k] = better[n];
          this.further[k] = true;
        });
      }
    }
    this.over = true;
    this.onUpdate();
  }

  /// Work out what the candidates are worth if the rest of the game is played
  /// perfectly, and whether any other spot is better: then it becomes a
  /// candidate too. False if the engine can't (the stack sprawls too far).
  async perfect() {
    const exactly = this.candidates.map((m) => ({ type: "perfect", moves: [m], enough: -Infinity }));
    const [ways, ...rated] = await this.ask([{ type: "ways" }, ...exactly]);
    if (rated.some((r) => !r.worths.length)) return false;
    this.worths = rated.map((r) => r.worths[0]);
    this.stage = { ...this.stage, at: 1, done: 0 };
    this.onUpdate();
    // The others only need to be shown to be no better, which is quicker.
    const enough = Math.max(...this.worths);
    const others = ways.moves.filter((m) => !this.candidates.some((c) => samePlacement(this.value, c, m)));
    const jobs = [];
    for (let i = 0; i < others.length; i += PART) jobs.push({ type: "perfect", moves: others.slice(i, i + PART), enough });
    const better = (await this.ask(jobs, PATIENCE))
      .flatMap((r, n) => r.worths.map((worth, i) => ({ move: jobs[n].moves[i], worth })))
      .filter((r) => r.worth > enough + ROUNDING)
      .sort((a, b) => b.worth - a.worth);
    for (const { move, worth } of better.slice(0, TOP)) {
      this.candidates.push(move);
      this.worths.push(worth);
    }
    return true;
  }

  /// What the candidates `picks` are worth (points now and later), looking at
  /// up to `size` of the tiles that may come next in one job, and the work it
  /// took (ms).
  async look(picks, size, replies, finish) {
    const next = this.left.flatMap((n, v) => (n > 0 ? [v] : []));
    const worths = picks.map((k) => this.value * this.candidates[k].layer);
    const jobs = [];
    picks.forEach((k, n) => {
      for (let i = 0; i < next.length; i += size) {
        jobs.push({ type: "replies", n, move: this.candidates[k], next: next.slice(i, i + size), replies, finish });
      }
    });
    const results = await this.ask(jobs);
    results.forEach((result, r) => {
      const { n, next } = jobs[r];
      next.forEach((v, i) => (worths[n] += (result.worths[i] * this.left[v]) / this.toCome));
    });
    return { worths, ms: sum(results.map((r) => r.ms)) };
  }

  /// Send jobs about this position to the pool; resolves to their replies.
  /// Once those have taken longer than `patience` (ms, if shared out evenly),
  /// the rest are dropped, leaving gaps.
  async ask(jobs, patience = Infinity) {
    if (!jobs.length) return [];
    this.stage.done = 0;
    this.stage.jobs = jobs.length;
    const replies = Array(jobs.length);
    let ms = 0;
    return new Promise((resolve, reject) => {
      const msgs = jobs.map((job, k) => ({ pieces: this.pieces, value: this.value, ...job, k }));
      this.cancel = this.pool.submit(msgs, (reply, { k }) => {
        if (reply.type !== "done") return reject(new Error(reply.message));
        replies[k] = reply;
        this.stage.done++;
        ms += reply.ms ?? 0;
        if (this.stage.done === jobs.length) resolve(replies);
        else if (ms / this.pool.size > patience) {
          this.cancel();
          resolve(replies);
        } else this.onUpdate();
      });
    });
  }

  stop() {
    this.cancel?.();
  }

  finished() {
    return this.over;
  }

  progress() {
    const { at, of, done, jobs } = this.stage;
    if (this.over) return 1;
    // Nothing to show for the moment it takes to find the likely moves.
    return this.candidates.length ? (at + done / jobs) / of : 0;
  }

  /// Whether there is only one way to place the tile.
  forced() {
    return this.ways <= 1;
  }

  /// The final score expected after candidate `k` (NaN if unknown).
  expected(k) {
    return this.worths ? this.base + this.worths[k] : NaN;
  }

  rated(k) {
    return { move: this.candidates[k], expected: this.expected(k) };
  }

  /// Whether candidate `a` is better than `b`: moves looked at further, which
  /// were the best before that, come first.
  better(a, b) {
    const [fa, fb] = [!!this.further[a], !!this.further[b]];
    return fa === fb ? this.worths[a] > this.worths[b] + ROUNDING : fa;
  }

  /// Candidates, best first (empty until results arrive).
  ranking() {
    if (!this.worths) return this.over ? this.candidates.map((_, k) => this.rated(k)) : [];
    return this.candidates
      .map((_, k) => k)
      .sort((a, b) => (this.better(a, b) ? -1 : this.better(b, a) ? 1 : a - b))
      .map((k) => this.rated(k));
  }

  /// The player's move with its rank (1 = best), once there are results.
  yoursRated() {
    const k = this.yours;
    if (k == null || !this.worths) return null;
    const rank = 1 + this.candidates.filter((_, o) => this.better(o, k)).length;
    return { rank, ...this.rated(k) };
  }
}

/// The engine playing a whole deal, at its best. Like the player it decides
/// on each tile without knowing the next.
export class EngineGame {
  /// `onUpdate` hears of every tile placed.
  constructor(pool, engine, tiles, onUpdate) {
    this.pieces = [{ value: tiles[0], ...engine.centerMove() }];
    this.tiles = tiles;
    /// Its score and moves, once it has finished.
    this.score = null;
    this.moves = null;
    this.play(pool, onUpdate);
  }

  async play(pool, onUpdate) {
    for (const value of this.tiles.slice(1)) {
      this.hint = new Hint(pool, this.pieces, value, { deep: true });
      await this.hint.done;
      if (this.stopped) return;
      this.pieces.push({ value, ...this.hint.ranking()[0].move });
      onUpdate();
    }
    this.score = score(this.pieces);
    this.moves = this.pieces;
    onUpdate();
  }

  /// How much of the game has been played, from 0 to 1.
  progress() {
    return this.pieces.length / this.tiles.length;
  }

  stop() {
    this.stopped = true;
    this.hint?.stop();
  }
}
