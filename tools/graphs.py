"""Draws the graphs in graphs/ from the numbers in results/. Run with `make graphs` (needs numpy and matplotlib)."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

top = Path(__file__).parent.parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
NATURAL = 0.00127067                                                              # natural energy spread of this lattice
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": QUIET, "xtick.color": QUIET, "ytick.color": QUIET, "axes.edgecolor": GRID, "axes.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "figure.facecolor": "white", "savefig.dpi": 160})


def table(name):
    with open(top / "results" / name) as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def finish(fig, name, title, under):
    fig.text(0.02, 0.975, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 0.975 - 0.27 / fig.get_figheight(), under, fontsize=10.5, color=QUIET, va="top")
    fig.savefig(top / "graphs" / name)
    plt.close(fig)
    print("graphs/" + name)


def dots(ax, x, y, colour, label, size=7):
    ax.plot(x, y, "o", color=colour, ms=size, mec="white", mew=1.2, label=label, zorder=4)


# 1. speed
speed = {(r["program"], int(r["particles"])): float(r["turns_per_second"]) for r in table("speed.csv")}
M = 1048576
lines = [("C++ on a Core Duo, 2009 *", 0.6), ("CUDA on a GTX 285, 2009 *", 37), ("The same code on an RTX 5090", speed["original", M]),
         ("... with five loops tidied", speed["quicker", M]), ("modern/simple.cu", speed["simple", M]), ("modern/tracker.cu", speed["tracker", M])]
fig, ax = plt.subplots(figsize=(8.6, 4.1))
fig.subplots_adjust(left=0.31, right=0.9, top=0.8, bottom=0.17)
for i, (name, v) in enumerate(lines):
    y = len(lines) - 1 - i
    ax.plot([0.2, v], [y, y], color=BLUE, lw=2, alpha=0.35, solid_capstyle="butt")
    ax.plot(v, y, "o", color=BLUE, ms=10, mec="white", mew=1.5)
    ax.annotate(f"{float(f'{v:.3g}'):,.0f}" if v >= 1 else f"{v:g}", (v, y), xytext=(10, 0), textcoords="offset points", va="center", fontweight="bold")
ax.set_xscale("log"); ax.set_xlim(0.2, 1.5e6); ax.set_ylim(-0.6, len(lines) - 0.4)
ax.set_yticks(range(len(lines)), [n for n, _ in lines][::-1], color=INK); ax.grid(axis="y", visible=False)
ax.set_xticks([1, 10, 100, 1000, 1e4, 1e5, 1e6], ["1", "10", "100", "1,000", "10K", "100K", "1M"]); ax.minorticks_off()
ax.set_xlabel("turns a second, a million particles (each gridline is ten times the last)")
fig.text(0.02, 0.025, "* read off the chart in the 2009 dissertation", fontsize=9, color=QUIET)
finish(fig, "speed.png", "Half a million times faster than where it started", "Turns tracked per second. Twelve turns make one revolution of the ring.")

# 2. instability
new, old = table("scan-tracker.csv"), table("scan-original.csv")
fig, ax = plt.subplots(figsize=(8.6, 4.6))
fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.13)
ax.axhline(NATURAL * 1e3, color=QUIET, lw=1.5, dashes=(6, 4), zorder=2)
ax.text(0.12, NATURAL * 1e3 - 0.012, "natural energy spread, 1.271", color=QUIET, va="top", fontsize=10)
ax.plot(column(new, "population") / 1e11, column(new, "energy_spread") * 1e3, color=BLUE, lw=2, label="modern/tracker.cu, 1,048,576 particles", zorder=3)
dots(ax, column(old, "population") / 1e11, column(old, "energy_spread") * 1e3, ORANGE, "the 2009 code, 65,536 particles")
ax.set_xlim(0, 7.2); ax.set_ylim(1.18, 2.0); ax.set_xlabel("electrons in the bunch (× 10¹¹)"); ax.set_ylabel("energy spread (× 10⁻³)")
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.98))
finish(fig, "instability.png", "The bunch goes unstable at a little over 4 × 10¹¹ electrons", "Below that the wake field changes its shape but not its energy spread. Above it, it blows up.")

# 3. bunch length
exact = table("haissinski.csv")
fig, (ax, low) = plt.subplots(2, 1, figsize=(8.6, 5.6), height_ratios=[3, 1.15], sharex=True)
fig.subplots_adjust(left=0.1, right=0.97, top=0.85, bottom=0.11, hspace=0.12)
ax.plot(column(exact, "population") / 1e11, column(exact, "length_m") * 1e3, color=BLUE, lw=2, label="Haissinski equation", zorder=3)
low.axhline(0, color=BLUE, lw=2, zorder=2)
for rows, colour, name, dot in ((old, ORANGE, "the 2009 code, 65,536 particles", 12), (new, AQUA, "modern/tracker.cu, 1,048,576 particles", 6)):
    keep = [r for r in rows if float(r["population"]) <= 4.26e11]
    x, y = column(keep, "population") / 1e11, column(keep, "length_m") * 1e3
    dots(ax, x, y, colour, name, dot)
    dots(low, x, 100 * (y / np.interp(x, column(exact, "population") / 1e11, column(exact, "length_m") * 1e3) - 1), colour, None, dot)
ax.legend(loc="upper left"); ax.set_ylabel("bunch length (mm)"); ax.set_xlim(0, 4.4)
low.set_ylabel("off by (%)"); low.set_ylim(-0.6, 0.6); low.set_xlabel("electrons in the bunch (× 10¹¹)")
finish(fig, "bunch-length.png", "Below the instability, it agrees with the theory", "Bunch length from tracking and from solving the Haissinski equation directly, and the difference between them.")

# 4. shape of the bunch
shape = table("shape.csv")
fig, ax = plt.subplots(figsize=(8.6, 4.6))
fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.13)
for N, colour, name in (("5e+09", BLUE, "5 × 10⁹"), ("1e+11", ORANGE, "1 × 10¹¹"), ("3e+11", AQUA, "3 × 10¹¹")):
    r = [q for q in shape if q["population"] == N]
    x = column(r, "position_m") * 1e3
    ax.plot(x, column(r, "haissinski"), color=colour, lw=2, zorder=3, label=f"{name} electrons")
    ax.plot(x[::3], column(r, "tracked")[::3], "o", color=colour, ms=5.5, mec="white", mew=0.9, zorder=4)
ax.set_xlim(5, 75); ax.set_ylim(0, None); ax.set_xlabel("position (mm)"); ax.set_ylabel("charge density (per metre)"); ax.legend(loc="upper right")
finish(fig, "bunch-shape.png", "The wake field flattens the bunch and pushes it along", "Dots: a million tracked particles after 48,000 turns. Lines: the Haissinski equation.")

# 5. phase space
spaces = np.load(top / "results/phase-space.npz")
ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e", "#082449"])
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.7), sharey=True)
fig.subplots_adjust(left=0.085, right=0.98, top=0.77, bottom=0.12, wspace=0.05)
for ax, name, title in zip(axes, ("stable", "unstable"), ("1 × 10¹¹ electrons: stable", "6.5 × 10¹¹ electrons: unstable")):
    d = spaces[name].astype(float)
    ax.imshow(np.sqrt(d / d.max()), origin="lower", extent=[-2, 82, -8.5, 8.5], aspect="auto", cmap=ramp, interpolation="bilinear")
    ax.set_title(title, loc="left", fontsize=11, color=INK); ax.set_xlabel("position (mm)"); ax.grid(False)
axes[0].set_ylabel("energy deviation (× 10⁻³)")
finish(fig, "phase-space.png", "What unstable looks like", "A million particles, by position and energy, after 48,000 turns. Darker means more of them.")
