"""How do people play compared with the engine?

    python human_report.py GAMES.txt [--with-hints] [--strategy monte_carlo]

GAMES.txt is what "copy my games" on the website puts on the clipboard (one
`game` line per finished game). Games where hints were asked for are left
out unless --with-hints is given. For each game the strategy plays the same
tiles, and at every move of the person's game it is asked what it would have
done from the person's position. The report compares the scores, the room
each leaves for the 8s and 9s (as room_report.py), and where they choose
differently: which tiles, when, and higher or lower.

Needs the num9_core bindings (see the README).
"""

import argparse
import statistics
from collections import Counter
from multiprocessing import Pool

import num9_core

from room_report import replay


def read_games(path, with_hints):
    games = []
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if f[0] != "game":
            continue
        date, score, hints, undos, tiles, moves = f[1:7]
        if int(hints) and not with_hints:
            continue
        steps = []
        for token in moves.split():
            value, rest = token.split("@")
            layer, i, j, rot = map(int, rest.split(":"))
            steps.append((int(value), layer, i, j, rot))
        games.append(dict(date=date, score=int(score), hints=int(hints), undos=int(undos),
                          tiles=[int(t) for t in tiles.split(",")], steps=steps))
    return games


def analyse(args):
    game, strategy, seed = args
    # The strategy's own game on the same tiles.
    board = num9_core.Board()
    own = []
    for k, v in enumerate(game["tiles"]):
        if k == 0:
            layer, i, j, rot = 0, 80, 60, 0  # the first tile always goes in the middle
        else:
            layer, i, j, rot = num9_core.choose_move(strategy, board, v, seed=seed + k)
        board.place(v, (layer, i, j), rot)
        own.append((v, layer, i, j, rot))
    # Its choice at each of the person's positions.
    board = num9_core.Board()
    choices = []
    for k, (v, layer, i, j, rot) in enumerate(game["steps"]):
        if k > 0:
            choices.append((k + 1, v, layer, num9_core.choose_move(strategy, board, v, seed=seed + k)))
        board.place(v, (layer, i, j), rot)
    return own, choices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games")
    ap.add_argument("--with-hints", action="store_true")
    ap.add_argument("--strategy", default="monte_carlo")
    a = ap.parse_args()
    games = read_games(a.games, a.with_hints)
    if not games:
        print("No games to look at (games with hints are left out; see --with-hints).")
        return
    with Pool() as pool:
        results = pool.map(analyse, [(g, a.strategy, 1000 * n) for n, g in enumerate(games)])
    name = a.strategy
    n = len(games)
    people = [g["score"] for g in games]
    engine = [sum(v * l for v, l, *_ in own) for own, _ in results]
    diff = [p - e for p, e in zip(people, engine)]
    print(f"# People against {name}: {n} game{'' if n == 1 else 's'}\n")
    print(f"Average: people {statistics.fmean(people):.1f}, {name} {statistics.fmean(engine):.1f} "
          f"on the same tiles; difference {statistics.fmean(diff):+.1f}"
          + (f" ± {statistics.stdev(diff) / n ** 0.5:.1f}" if n > 1 else "")
          + f". People ahead in {sum(d > 0 for d in diff)}, level {sum(d == 0 for d in diff)}, "
          f"behind in {sum(d < 0 for d in diff)}.\n")

    print("## Room for 8s and 9s\n")
    print("| player | 8/9 arrives: best level open | level placed | best open ≤ 1 | 8/9 points a game |")
    print("| --- | --- | --- | --- | --- |")
    for who, plays in [("people", [g["steps"] for g in games]), (name, [own for own, _ in results])]:
        arrivals = [x for p in plays for x in replay([(v, l, i, j, r) for v, l, i, j, r in p])[1]]
        if not arrivals:
            continue
        print(f"| {who} | {statistics.fmean(x[1] for x in arrivals):.2f} | "
              f"{statistics.fmean(x[2] for x in arrivals):.2f} | "
              f"{sum(x[1] <= 1 for x in arrivals) / len(arrivals):.0%} | "
              f"{sum(x[0] * x[2] for x in arrivals) / n:.1f} |")

    print(f"\n## Where people and {name} choose differently\n")
    print(f"At each of the person's positions, {name}'s choice against theirs: the same level, "
          "or the person higher or lower.\n")
    by_value = {v: Counter() for v in range(10)}
    by_turn = {r: Counter() for r in ["2-5", "6-10", "11-15", "16-20"]}
    for _, choices in results:
        for turn, v, theirs, (layer, *_rest) in choices:
            what = "same" if theirs == layer else ("higher" if theirs > layer else "lower")
            by_value[v][what] += 1
            key = "2-5" if turn <= 5 else "6-10" if turn <= 10 else "11-15" if turn <= 15 else "16-20"
            by_turn[key][what] += 1
    print("| tile | moves | same level | person higher | person lower |")
    print("| --- | --- | --- | --- | --- |")
    for v, c in by_value.items():
        t = sum(c.values())
        if t:
            print(f"| {v} | {t} | {c['same'] / t:.0%} | {c['higher'] / t:.0%} | {c['lower'] / t:.0%} |")
    print("\n| turns | moves | same level | person higher | person lower |")
    print("| --- | --- | --- | --- | --- |")
    for r, c in by_turn.items():
        t = sum(c.values())
        if t:
            print(f"| {r} | {t} | {c['same'] / t:.0%} | {c['higher'] / t:.0%} | {c['lower'] / t:.0%} |")


if __name__ == "__main__":
    main()
