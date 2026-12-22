"""Compare a strategy with hindsight play on the same deals.

    python ceiling_report.py [runs/ceiling/ceiling.tsv]

Reads the file `cargo run --release --bin ceiling` writes and prints, as
markdown: the average scores and the gap, where the points come from (by
level and by value), where each value ends up, how many tiles each level
holds, and turn by turn how high each player puts the tile in hand.
If `resume.tsv` (from `ceiling --resume-from`) is next to the file, it also
splits the gap by turn: hindsight search restarted from the strategy's own
board after t moves.

Standard library only.
"""

import math
import os
import statistics
import sys
from collections import Counter, defaultdict


def parse_play(text):
    """[(value, level), ...] in the order played."""
    steps = []
    for token in text.split():
        value, rest = token.split("@")
        steps.append((int(value), int(rest.split(":")[0])))
    return steps


def mean_se(xs):
    m = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return m, se


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def main(path):
    with open(path) as f:
        lines = f.read().splitlines()
    header = lines[0].split("\t")
    name = header[2]
    deals = []
    for line in lines[1:]:
        seed, tiles, ours, best, ours_play, best_play = line.split("\t")
        deals.append(
            dict(
                seed=int(seed),
                ours=int(ours),
                best=int(best),
                plays={name: parse_play(ours_play), "hindsight": parse_play(best_play)},
            )
        )
    n = len(deals)
    players = [name, "hindsight"]
    print(f"# {name} against hindsight, {n} deals\n")

    ours = [d["ours"] for d in deals]
    best = [d["best"] for d in deals]
    gap = [b - o for o, b in zip(ours, best)]
    rows = []
    for label, xs in [(name, ours), ("hindsight", best), ("gap", gap)]:
        m, se = mean_se(xs)
        q = statistics.quantiles(xs, n=10)
        rows.append([label, f"{m:.2f} ± {se:.2f}", min(xs), f"{q[0]:.0f}", f"{statistics.median(xs):.0f}", f"{q[-1]:.0f}", max(xs)])
    print(table(["", "avg", "min", "10%", "median", "90%", "max"], rows))
    ahead = sum(o >= b for o, b in zip(ours, best))
    print(f"\n{name} matches or beats hindsight on {ahead} of {n} deals. "
          f"Its score explains {statistics.correlation(ours, best) ** 2:.0%} of the "
          "variance in the hindsight score (r²): how much of a deal's ceiling is the deal itself.\n")

    print("## Points by level\n")
    top = max(l for d in deals for p in d["plays"].values() for _, l in p)
    rows = []
    for l in range(top + 1):
        row = [l]
        for who in players:
            tiles = sum(1 for d in deals for _, lv in d["plays"][who] if lv == l) / n
            pts = sum(v * lv for d in deals for v, lv in d["plays"][who] if lv == l) / n
            row += [f"{tiles:.2f}", f"{pts:.1f}"]
        row.append(f"{float(row[4]) - float(row[2]):+.1f}")
        rows.append(row)
    print(table(["level", f"{name}: tiles", "points", "hindsight: tiles", "points", "gap"], rows))

    print("\n## Top level reached\n")
    tops = {who: Counter(max(lv for _, lv in d["plays"][who]) for d in deals) for who in players}
    rows = [[l] + [f"{tops[w][l] / n:.0%}" for w in players] for l in range(top + 1) if any(tops[w][l] for w in players)]
    print(table(["top level", name, "hindsight"], rows))

    print("\n## By value\n")
    print("Each value's average level, how often it stays on the ground, and the points it earns a game.\n")
    rows = []
    for v in range(10):
        row = [v]
        pts = []
        for who in players:
            levels = [lv for d in deals for val, lv in d["plays"][who] if val == v]
            row += [f"{statistics.fmean(levels):.2f}", f"{sum(l == 0 for l in levels) / len(levels):.0%}"]
            pts.append(v * sum(levels) / n)
            row.append(f"{pts[-1]:.1f}")
        row.append(f"{pts[1] - pts[0]:+.1f}")
        rows.append(row)
    print(table(["value", f"{name}: level", "ground", "points", "hindsight: level", "ground", "points", "gap"], rows))

    print("\n## Turn by turn\n")
    print("The average level of the tile placed on each turn, and the share of turns that go on the ground.\n")
    rows = []
    for t in range(20):
        row = [t + 1]
        for who in players:
            levels = [d["plays"][who][t][1] for d in deals]
            row += [f"{statistics.fmean(levels):.2f}", f"{sum(l == 0 for l in levels) / n:.0%}"]
        rows.append(row)
    print(table(["turn", f"{name}: level", "ground", "hindsight: level", "ground"], rows))

    resume_path = os.path.join(os.path.dirname(path), "resume.tsv")
    if os.path.exists(resume_path):
        report_resume(resume_path, deals, name)

    print("\n## Biggest gaps\n")
    worst = sorted(deals, key=lambda d: d["ours"] - d["best"])[:5]
    print(table(["seed", name, "hindsight", "gap"], [[d["seed"], d["ours"], d["best"], d["best"] - d["ours"]] for d in worst]))


def report_resume(path, deals, name):
    by_seed = {d["seed"]: d for d in deals}
    scores = defaultdict(dict)  # (prefix, turn) -> seed -> score
    with open(path) as f:
        for line in f.read().splitlines()[1:]:
            seed, prefix, turn, score = line.split("\t")
            if int(seed) in by_seed:
                scores[(prefix, int(turn))][int(seed)] = int(score)
    print("\n## Where the gap opens\n")
    print(
        f"Hindsight search restarted from {name}'s own board after its first t moves. "
        f"*Cost so far* is how far that falls below hindsight from the start: what "
        f"{name}'s first t moves gave up. *Lost after* is how far {name} then finishes "
        "below it. The two add up to the whole gap. *Search drift* restarts from "
        "hindsight's own first t moves instead: how much a fresh search from a midgame "
        "board scores differently with nothing given up (positive means it finds less), "
        "the noise in *cost so far*.\n"
    )
    rows = []
    turns = sorted(t for p, t in scores if p == "strategy")
    for t in turns:
        got = scores[("strategy", t)]
        seeds = sorted(got)
        cost = [by_seed[s]["best"] - got[s] for s in seeds]
        after = [got[s] - by_seed[s]["ours"] for s in seeds]
        restart = statistics.fmean(got[s] for s in seeds)
        drift = scores.get(("hindsight", t), {})
        dseeds = sorted(drift)
        dtext = "–"
        if dseeds:
            m, se = mean_se([by_seed[s]["best"] - drift[s] for s in dseeds])
            dtext = f"{m:+.2f} ± {se:.2f}"
        c, cse = mean_se(cost)
        a, ase = mean_se(after)
        rows.append([t, len(seeds), f"{restart:.2f}", f"{c:.2f} ± {cse:.2f}", f"{a:.2f} ± {ase:.2f}", dtext])
    print(table(["t", "deals", "hindsight from here", "cost so far", "lost after", "search drift"], rows))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/ceiling/ceiling.tsv")
