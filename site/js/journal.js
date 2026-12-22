// A record of the games played in this browser, kept so they can be copied
// out and studied: every finished game's tiles and moves, its score, and
// whether hints or undos were used. Stored in localStorage only; nothing
// leaves the browser unless the player copies it.

const KEY = "num9.journal";

function load() {
  try {
    const games = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(games) ? games : [];
  } catch {
    return [];
  }
}

/// Every recorded game, oldest first.
export function games() {
  return load();
}

/// Record a finished game (replacing an earlier record with the same id,
/// e.g. after an undo and a different last move).
export function save(entry) {
  const all = load().filter((g) => g.id !== entry.id);
  all.push(entry);
  try {
    localStorage.setItem(KEY, JSON.stringify(all));
    return true;
  } catch {
    return false; // storage full or blocked
  }
}

/// The games as text, one per line, tab separated, after a header: when it
/// ended, the score, hints and undos used, the tiles in order, and the
/// moves as value@level:row:col:rotation (as `num9 --replay` reads them).
export function text() {
  const lines = ["# NMBR 9 games\tdate\tscore\thints\tundos\ttiles\tmoves"];
  for (const g of load()) {
    const moves = g.moves.map((m) => `${m.value}@${m.layer}:${m.i}:${m.j}:${m.rot}`).join(" ");
    lines.push(["game", g.date, g.score, g.hints, g.undos, g.tiles.join(","), moves].join("\t"));
  }
  return lines.join("\n");
}
