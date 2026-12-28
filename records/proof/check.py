"""Reproduce the free-order maximum. See records/proof/README.md."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_play import SHAPES, check  # noqa: E402

WITNESS = HERE.parent / "free-order-262.txt"
PROFILE_SHA256 = "70a4f43aa6b4844ff32298561b71c58d14cefd3918ea0306eb13bee01e43d1c3"


def check_inputs():
    """Check the replay independently and match the C++ grids to the checker."""
    if check(WITNESS.read_text()) != (262, 6):
        raise ValueError("Expected a legal score of 262 with highest level 6")
    rows = re.findall(r'"([01]+)"', (HERE / "tiles.h").read_text())
    if rows != [row for digit in range(10) for row in SHAPES[digit]]:
        raise ValueError("Tile grids differ from records/check_play.py")
    print("Verified the 262-point play and the proof's tile grids.", flush=True)


def check_solver(realize):
    """Exercise both outcomes before trusting a search with zero survivors."""
    witness = "8 77 89 139 155 2346 00246"
    impossible = "9 77 89 668 3344 1255 0012"
    result = subprocess.run(
        [realize], input=f"262 {witness}\n293 {impossible}\n", text=True, capture_output=True
    )
    # The solver reports exit code 1 whenever at least one profile works.
    if result.returncode != 1 or result.stdout.splitlines() != [f"Realizable {witness}"]:
        raise RuntimeError(f"Unexpected control results: {result.stdout} {result.stderr}")
    print("Accepted the 262-point profile and rejected the 293-point profile.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Only run the replay and controls")
    parser.add_argument("--openmp", action="store_true", help="Parallelize with -fopenmp")
    args = parser.parse_args()
    check_inputs()
    compiler = os.environ.get("CXX", "c++")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for name in ("realize", "profiles"):
            flags = ["-fopenmp"] if args.openmp and name == "realize" else []
            subprocess.run(
                [compiler, "-std=c++17", "-O3", "-march=native", *flags,
                 str(HERE / (name + ".cpp")), "-o", str(work / name)],
                check=True,
            )
        check_solver(work / "realize")
        if args.smoke:
            return

        path = work / "candidates.txt"
        with path.open("wb") as out:
            subprocess.run([work / "profiles", "263"], stdout=out, check=True)
        data = path.read_bytes().replace(b"\r\n", b"\n")
        lines = data.splitlines()
        if len(lines) != 110603 or len(set(lines)) != 110603:
            raise ValueError("Expected 110,603 distinct profiles")
        if hashlib.sha256(data).hexdigest() != PROFILE_SHA256:
            raise ValueError("Profiles differ from the reference run")
        print("Testing every candidate for a legal tower.", flush=True)
        with path.open("rb") as src:
            subprocess.run([work / "realize"], stdin=src, check=True)
    print("The maximum free-order score is 262.")


if __name__ == "__main__":
    main()
