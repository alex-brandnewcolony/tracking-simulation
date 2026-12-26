"""Runs everything behind the graphs and writes the numbers to results/. Run with `make results`: about five minutes on an RTX 5090."""
import csv
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import haissinski

top = Path(__file__).parent.parent
out = top / "results"
WAKE = str(top / "original/data/wakefield.dat")
out.mkdir(exist_ok=True)


def run(*args):
    return subprocess.run([str(a) for a in args], cwd=top, check=True, stdout=subprocess.PIPE, text=True).stdout


def rows(text):
    return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(text.splitlines())]


def write(name, header, lines):
    with open(out / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(lines)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    million = 1048576

    print("speed: three runs of each, middle one kept")
    speed = []
    for n, turns in ((65536, 6000), (million, 3000)):
        for kind in ("", "quicker"):
            run("compare/build-original.sh", tmp / f"{kind}{n}", n, turns, *([kind] if kind else []))
            got = [rows(run(tmp / f"{kind}{n}/original", WAKE, "-", "1e11"))[0]["turns_per_second"] for _ in range(3)]
            speed.append([kind or "original", n, round(statistics.median(got))])
        for program, turns in (("simple", 60000), ("tracker", 200000)):
            got = []
            for _ in range(3):
                run(f"build/{program}", "--particles", n, "--turns", turns, "--population", "1e11", "--out", tmp / "speed")
                got.append(rows((tmp / "speed/summary.csv").read_text())[0]["turns_per_second"])
            speed.append([program, n, round(statistics.median(got))])
        print("  ", *speed[-4:])
    write("speed.csv", ["program", "particles", "turns_per_second"], speed)

    print("scan with the modern program, a million particles")
    run("build/tracker", "--particles", million, "--turns", 48000, "--average", 24000, "--scan", "0.25e11", "7e11", "0.25e11", "--out", tmp / "scan")
    shutil.copy(tmp / "scan/summary.csv", out / "scan-tracker.csv")

    print("Haissinski equation")
    lines, rho = [], None
    for N in np.arange(0.25, 4.26, 0.25) * 1e11:
        rho, ok = haissinski.solve(N, rho)
        if ok:
            lines.append([f"{N:.4e}", *(f"{v:.8f}" for v in haissinski.size_of(rho))])
    write("haissinski.csv", ["population", "centre_m", "length_m"], lines)

    print("shape of the bunch, and phase space")
    run("build/tracker", "--particles", million, "--turns", 48000, "--population", "5e9", "1e11", "3e11", "6.5e11", "--save-particles", "--out", tmp / "shape")
    edges, shape = np.linspace(0, 0.085, 171), []
    for N in (5e9, 1e11, 3e11):
        ct = np.fromfile(tmp / f"shape/particles_{N:.3e}.f32", "f4")[:million]
        counts = np.histogram(ct, edges)[0] / million / (edges[1] - edges[0])
        exact = haissinski.solve(N)[0]
        for a, b, v in zip(edges[:-1], edges[1:], counts):
            shape.append([f"{N:.0e}", f"{(a + b) / 2:.6f}", f"{v:.4f}", f"{np.interp((a + b) / 2, haissinski.z, exact):.4f}"])
    write("shape.csv", ["population", "position_m", "tracked", "haissinski"], shape)
    spaces = {}
    for name, N in (("stable", 1e11), ("unstable", 6.5e11)):
        p = np.fromfile(tmp / f"shape/particles_{N:.3e}.f32", "f4")
        spaces[name] = np.histogram2d(p[million:], p[:million], [np.linspace(-0.0085, 0.0085, 221), np.linspace(-0.002, 0.082, 221)])[0].astype("u2")
    np.savez_compressed(out / "phase-space.npz", **spaces)

    print("scan with the 2009 code, 65,536 particles (this is the slow one)")
    run("compare/build-original.sh", tmp / "scan2009", 65536, 12000)
    (out / "scan-original.csv").write_text(run(tmp / "scan2009/original", WAKE, "-", *(f"{x:.2f}e11" for x in np.arange(0.5, 7.01, 0.5))))
print("done")
