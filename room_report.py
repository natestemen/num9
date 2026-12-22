"""Do we leave room for the 8s and 9s still to come?

    python room_report.py [runs/ceiling/ceiling.tsv]

Replays both plays of every deal in the file `ceiling` writes (a strategy's
and hindsight's) and measures, for the 8s and 9s:

- on arrival: the highest level a legal spot for the tile was on, and the
  level it was placed on;
- broken room: how often placing some other tile lowered the highest level
  an 8 or 9 still to come could go on, and by how many levels in total.

Needs the num9_core bindings (see the README).
"""

import statistics
import sys

import num9_core

HIGH = (8, 9)


def parse_play(text):
    steps = []
    for token in text.split():
        value, rest = token.split("@")
        layer, i, j, rot = map(int, rest.split(":"))
        steps.append((int(value), layer, i, j, rot))
    return steps


def top_level(board, value):
    moves = board.find_valid_moves(value)
    return max(m[0] for m in moves)


def replay(steps):
    board = num9_core.Board()
    left = {v: 2 for v in range(10)}
    arrivals = []  # (value, highest level available, level placed)
    broken = []  # (turn, value placed, high value hurt, levels lost)
    for turn, (v, layer, i, j, rot) in enumerate(steps):
        left[v] -= 1
        if v in HIGH:
            arrivals.append((v, top_level(board, v), layer))
            before = {}
        else:
            before = {h: top_level(board, h) for h in HIGH if left[h] > 0}
        board.place(v, (layer, i, j), rot)
        for h, lvl in before.items():
            after = top_level(board, h)
            if after < lvl:
                broken.append((turn + 1, v, h, lvl - after))
    return board.score(), arrivals, broken


def main(path):
    with open(path) as f:
        lines = f.read().splitlines()
    name = lines[0].split("\t")[2]
    stats = {name: [], "hindsight": []}
    for line in lines[1:]:
        f = line.split("\t")
        stats[name].append(replay(parse_play(f[4])))
        stats["hindsight"].append(replay(parse_play(f[5])))
    n = len(lines) - 1
    print(f"# Room for 8s and 9s: {name} against hindsight, {n} deals\n")
    rows = []
    for who, games in stats.items():
        arr = [a for _, arrivals, _ in games for a in arrivals]
        brk = [b for _, _, broken in games for b in broken]
        avail = statistics.fmean(a[1] for a in arr)
        placed = statistics.fmean(a[2] for a in arr)
        stuck = sum(a[1] <= 1 for a in arr) / len(arr)
        pts = sum(a[0] * a[2] for a in arr) / n
        rows.append(
            f"| {who} | {avail:.2f} | {placed:.2f} | {stuck:.0%} | {pts:.1f} | "
            f"{len(brk) / n:.2f} | {sum(b[3] for b in brk) / n:.2f} |"
        )
    print("| player | 8/9 arrives: best level open | level placed | best open ≤ 1 | 8/9 points a game | room broken a game | levels lost a game |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    print("\n".join(rows))

    print("\n## When room gets broken (per game)\n")
    print("| turns | " + " | ".join(stats) + " |")
    print("| --- |" + " --- |" * len(stats))
    for lo, hi in [(1, 5), (6, 10), (11, 15), (16, 20)]:
        cells = [
            f"{sum(lo <= b[0] <= hi for _, _, broken in games for b in broken) / n:.2f}"
            for games in stats.values()
        ]
        print(f"| {lo}-{hi} | " + " | ".join(cells) + " |")

    print("\n## Which tiles break it (per game)\n")
    print("| tile placed | " + " | ".join(stats) + " |")
    print("| --- |" + " --- |" * len(stats))
    for v in range(8):
        cells = [
            f"{sum(b[1] == v for _, _, broken in games for b in broken) / n:.2f}"
            for games in stats.values()
        ]
        print(f"| {v} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/ceiling/ceiling.tsv")
