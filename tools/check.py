"""Does it all still agree? Run with `make check`. Takes about 20 seconds on an RTX 5090."""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import haissinski

top = Path(__file__).parent.parent
WAKE = str(top / "original/data/wakefield.dat")
failed = 0


def run(*args):
    r = subprocess.run([str(a) for a in args], cwd=top, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{' '.join(map(str, args))}\n{r.stdout}{r.stderr}")
    return r.stdout


def summary(folder):
    with open(Path(folder) / "summary.csv") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def check(what, value, limit):
    global failed
    good = value <= limit
    failed += not good
    print(f"  {'ok  ' if good else 'FAIL'}  {what}: {100 * value:.4f} % (allowed {100 * limit:g} %)")


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    print("1. The 2009 code, and the simple program on the same random numbers, turn by turn")
    run("compare/build-original.sh", tmp / "o", 65536, 1500)
    run(tmp / "o/original", WAKE, tmp, "1e11")
    run("build/simple", "--random-2009", "--turns", 1500, "--population", "1e11", "--out", tmp / "s")
    old = np.fromfile(tmp / "original_turns_1.000e+11.f32", "f4").reshape(-1, 5).astype(float)
    new = np.loadtxt(tmp / "s/turns_1.000e+11.csv", delimiter=",", skiprows=1)
    check("bunch length, worst turn of 1500", np.abs(new[:, 3] / old[:, 2] - 1).max(), 1e-3)
    check("energy spread, worst turn of 1500", np.abs(new[:, 4] / old[:, 3] - 1).max(), 1e-3)

    print("2. Both programs against the Haissinski equation (bunch length, below the instability)")
    populations = [5e9, 1e10, 5e10, 1e11, 2e11, 3e11]
    exact = {}
    for N in populations:
        rho, ok = haissinski.solve(N)
        if not ok:
            sys.exit(f"the Haissinski solution did not settle at {N:g}")
        exact[N] = haissinski.size_of(rho)[1]
    for program in ("simple", "tracker"):
        run(f"build/{program}", "--turns", 60000, "--average", 30000, "--population", *populations, "--out", tmp / program)
        for row in summary(tmp / program):
            check(f"{program}, {row['population']:.0e} electrons", abs(row["length_m"] / exact[row["population"]] - 1), 5e-3)

    print("3. The instability is there, and both programs see the same one")
    grown = {}
    for program in ("simple", "tracker"):
        run(f"build/{program}", "--turns", 60000, "--average", 30000, "--population", "3e11", "6e11", "--out", tmp / program)
        below, above = summary(tmp / program)
        check(f"{program}, 3e11: energy spread is the natural one", abs(below["energy_spread"] / haissinski.spread - 1), 1e-2)
        grown[program] = above["energy_spread"] / haissinski.spread
        print(f"        {program}, 6e11: energy spread has grown by {100 * (grown[program] - 1):.1f} %")
    check("difference between the two at 6e11", abs(grown["simple"] / grown["tracker"] - 1), 2e-2)
    check("6e11 is unstable (shortfall from 25 % growth)", max(0.0, 1.25 - min(grown.values())), 0.0)

print("\nAll good." if not failed else f"\n{failed} of the checks failed.")
sys.exit(bool(failed))
