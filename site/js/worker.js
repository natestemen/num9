// A web worker with its own copy of the engine, for work that would freeze
// the page: judging moves by looking ahead, and the search for the best play.
// Each request carries an id that its replies repeat.

import { Engine } from "./engine.js";

let current = null;
const ready = Engine.load((score, moves) => {
  postMessage({ id: current, type: "improved", score, moves });
});
// Get the network ready with an easy first question, so that the first real
// one doesn't wait for it (or make this look like a slow computer).
ready.then((engine) => engine.brainMoves(0, 1));

const handlers = {
  moves(e, m) {
    e.load(m.pieces);
    return e.brainMoves(m.value, m.top);
  },
  replies(e, m) {
    e.load(m.pieces);
    const start = performance.now();
    const worths = e.brainReplies(m.value, m.move, m.next, m.replies, m.finish);
    return { worths, ms: performance.now() - start };
  },
  ways(e, m) {
    e.load(m.pieces);
    return { moves: e.ways(m.value) };
  },
  perfect(e, m) {
    e.load(m.pieces);
    const start = performance.now();
    const worths = e.perfectWorths(m.value, m.moves, m.enough);
    return { worths, ms: performance.now() - start };
  },
  analyze(e, m) {
    // Stages of increasing depth, each reported as it ends.
    let best = null;
    for (const [k, [level, perLayer]] of m.stages.entries()) {
      const sol = e.analyze(m.tiles, level, perLayer, k);
      if (!best || sol.score > best.score) best = sol;
      postMessage({ id: m.id, type: "stage", stage: k + 1, best });
    }
    return best;
  },
};

onmessage = async ({ data: m }) => {
  const engine = await ready;
  current = m.id;
  try {
    postMessage({ id: m.id, type: "done", ...handlers[m.type](engine, m) });
  } catch (err) {
    postMessage({ id: m.id, type: "error", message: String(err) });
  }
};
