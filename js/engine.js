// The num9 engine (Rust, compiled to WebAssembly; see rust/web). Each
// instance holds one board. Moves are {layer, i, j, rot}.

/// A module using WebAssembly's vector instructions, which every browser
/// since 2023 has (and which make the engine three times as fast).
const VECTORS = Uint8Array.of(
  ...[0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3],
  ...[2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11],
);
const WASM = new URL(WebAssembly.validate(VECTORS) ? "../num9-simd.wasm" : "../num9.wasm", import.meta.url);

export function decodeMoves(bytes) {
  const out = [];
  for (let k = 0; k + 3 < bytes.length; k += 4) {
    out.push({ layer: bytes[k], i: bytes[k + 1], j: bytes[k + 2], rot: bytes[k + 3] });
  }
  return out;
}

export function encodeMoves(moves) {
  return Uint8Array.from(moves.flatMap((m) => [m.layer, m.i, m.j, m.rot]));
}

/// Pieces ({value, move}) as the five-bytes-each format `board_load` reads.
export function encodePieces(pieces) {
  return Uint8Array.from(pieces.flatMap((p) => [p.value, p.layer, p.i, p.j, p.rot]));
}

export class Engine {
  constructor(exports) {
    this.x = exports;
  }

  /// Load the module. `onImproved(score, moves)` hears from `analyze`.
  static async load(onImproved = () => {}) {
    let engine;
    const imports = {
      env: {
        improved: (score, ptr, len) => onImproved(score, decodeMoves(engine.bytes(ptr, len))),
      },
    };
    let module;
    try {
      module = await WebAssembly.instantiateStreaming(fetch(WASM), imports);
    } catch {
      // Servers that send the wrong content type.
      const buf = await (await fetch(WASM)).arrayBuffer();
      module = await WebAssembly.instantiate(buf, imports);
    }
    engine = new Engine(module.instance.exports);
    return engine;
  }

  bytes(ptr, len) {
    return new Uint8Array(this.x.memory.buffer, ptr, len).slice();
  }

  write(bytes) {
    const ptr = this.x.io_input(bytes.length);
    new Uint8Array(this.x.memory.buffer, ptr, bytes.length).set(bytes);
  }

  output() {
    return this.bytes(this.x.io_output(), this.x.io_output_len());
  }

  /// shapes[value][rot] = [[row, col], ...]
  shapes() {
    this.x.shapes();
    const b = this.output();
    const out = [];
    let k = 0;
    for (let v = 0; v < 10; v++) {
      out.push([]);
      for (let rot = 0; rot < 4; rot++) {
        const n = b[k++];
        const cells = [];
        for (let c = 0; c < n; c++, k += 2) cells.push([b[k], b[k + 1]]);
        out[v].push(cells);
      }
    }
    return out;
  }

  size() {
    const s = this.x.board_size();
    return { height: Math.floor(s / 1000), width: s % 1000 };
  }

  deal(seed) {
    this.x.deal(seed >>> 0);
    return Array.from(this.output());
  }

  centerMove() {
    this.x.center_move();
    return decodeMoves(this.output())[0];
  }

  /// Set the board to `pieces`; false if a move was illegal.
  load(pieces) {
    this.write(encodePieces(pieces));
    return this.x.board_load() === 1;
  }

  validMoves(value) {
    this.x.valid_moves(value);
    return decodeMoves(this.output());
  }

  /// Every different way to place `value`, highest level first.
  ways(value) {
    this.x.ways(value);
    return decodeMoves(this.output());
  }

  /// The points expected from putting `value` at each of `moves` to the end,
  /// if the tiles after it are played perfectly; for those worth no more than
  /// `enough`, just something no more than that. Empty if that can't be
  /// worked out (see rust/web).
  perfectWorths(value, moves, enough) {
    this.write(encodeMoves(moves));
    this.x.perfect_worths(value, enough);
    return Array.from(new Float64Array(this.output().buffer));
  }

  /// The `top` likeliest moves for `value`, best first, and how many
  /// different `ways` there are to place it.
  brainMoves(value, top) {
    const ways = this.x.brain_moves(value, top);
    return { moves: decodeMoves(this.output()), ways };
  }

  /// The points expected after putting `value` at `m`, for each tile of
  /// `next` that may follow it (see rust/web).
  brainReplies(value, m, next, replies, finish) {
    this.write(Uint8Array.from(next));
    this.x.brain_replies(value, m.layer, m.i, m.j, m.rot, replies, finish);
    return Array.from(new Float32Array(this.output().buffer));
  }

  analyze(tiles, level, perLayer, seed) {
    this.write(Uint8Array.from(tiles));
    const score = this.x.analyze(level, perLayer, seed >>> 0);
    return { score, moves: decodeMoves(this.output()) };
  }
}
