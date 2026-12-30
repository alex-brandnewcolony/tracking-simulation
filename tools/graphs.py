"""Draw the graphs from results/. Use make graphs or make graphs-dark (numpy and matplotlib)."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import palette as colours

parser = argparse.ArgumentParser(description=__doc__)
themes = parser.add_mutually_exclusive_group()
themes.add_argument("--dark", action="store_true", help="draw a separate set on dark backgrounds in build/dark/graphs")
themes.add_argument("--paper", action="store_true", help="draw the site figures on paper in build/paper/graphs")
args = parser.parse_args()
detailed = args.dark or args.paper
palette = colours.Paper if args.paper else colours
top = Path(__file__).parent.parent
destination = top / ("build/paper/graphs" if args.paper else "build/dark/graphs" if args.dark else "graphs")
destination.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
if detailed:
    BLUE, ORANGE, AQUA = palette.BLUE, palette.AMBER, palette.AQUA
    INK, QUIET, GRID = palette.INK, palette.LABEL, palette.GRID
NATURAL = 0.00127067                                                              # natural energy spread of this lattice
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": QUIET, "xtick.color": QUIET, "ytick.color": QUIET, "axes.edgecolor": GRID, "axes.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "figure.facecolor": "white", "savefig.dpi": 160})
if detailed:
    plt.rcParams.update({"figure.facecolor": palette.BACKGROUND, "axes.facecolor": palette.BACKGROUND,
                         "axes.edgecolor": "#425264", "grid.linewidth": .65, "savefig.dpi": 300,
                         "font.size": 10, "legend.fontsize": 9.4, "axes.labelcolor": "#c9d2da",
                         "legend.frameon": True, "legend.edgecolor": "none", "legend.framealpha": .86,
                         "axes.labelpad": 5, "lines.solid_capstyle": "round"})


if args.paper:
    from matplotlib import font_manager
    for font in font_manager.findSystemFonts():
        if Path(font).name in {"IBMPlexSerif-Text.ttf","IBMPlexSans-Regular.ttf","IBMPlexSans-SemiBold.ttf","IBMPlexSans-Bold.ttf"}:
            font_manager.fontManager.addfont(font)
    plt.rcParams.update({"axes.edgecolor": "#9aabb2", "axes.labelcolor": "#344954",
                         "font.family": ["IBM Plex Sans", "DejaVu Sans"]})


def table(name):
    with open(top / "results" / name) as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def finish(fig, name, title, under):
    if detailed:
        fig.text(.035, 1-.19/fig.get_figheight(), title, fontsize=16, fontweight=400 if args.paper else 600,
                 fontfamily=["IBM Plex Serif Text", "DejaVu Serif"] if args.paper else "sans-serif", va="top")
        fig.text(.035, 1-.53/fig.get_figheight(), under, fontsize=9.6, color=QUIET, va="top")
    else:
        fig.text(0.02, 0.975, title, fontsize=14, fontweight="bold", va="top")
        fig.text(0.02, 0.975 - 0.27 / fig.get_figheight(), under, fontsize=10.5, color=QUIET, va="top")
    fig.savefig(destination / name)
    plt.close(fig)
    print((destination / name).relative_to(top))


def curve(ax, x, y, colour, label=None, width=2):
    ax.plot(x, y, color=colour, lw=width, zorder=3, label=label)


def dots(ax, x, y, colour, label, size=7, edge=1.2):
    if not detailed:
        ax.plot(x, y, "o", color=colour, ms=size, mec="white", mew=edge, label=label, zorder=4)
        return
    ax.plot(x, y, "o", color=colour, ms=size*.88, mec=palette.BACKGROUND, mew=edge*.72, label=label, zorder=4)


# 1. speed
speed = {(r["program"], int(r["particles"])): float(r["turns_per_second"]) for r in table("speed.csv")}
M = 1048576
lines = [("C++ on a Core Duo, 2009 *", 0.6), ("CUDA on a GTX 285, 2009 *", 37), ("The same code on an RTX 5090", speed["original", M]),
         ("... with five loops tidied", speed["quicker", M]), ("modern/simple.cu", speed["simple", M]), ("modern/tracker.cu", speed["tracker", M])]
fig, ax = plt.subplots(figsize=(8.6, 4.1))
fig.subplots_adjust(left=0.31, right=0.9, top=0.8, bottom=0.17)
if detailed:
    fig.subplots_adjust(left=.32, right=.9, top=.79, bottom=.21)
for i, (name, v) in enumerate(lines):
    y = len(lines) - 1 - i
    if detailed:
        colour = ORANGE if i < 2 else BLUE
        curve(ax, [.2, v], [y, y], colour, width=1.4)
        dots(ax, v, y, colour, None, 9)
    else:
        ax.plot([0.2, v], [y, y], color=BLUE, lw=2, alpha=0.35, solid_capstyle="butt")
        ax.plot(v, y, "o", color=BLUE, ms=10, mec="white", mew=1.5)
    ax.annotate(f"{float(f'{v:.3g}'):,.0f}" if v >= 1 else f"{v:g}", (v, y), xytext=(10, 0), textcoords="offset points", va="center", fontweight="bold")
ax.set_xscale("log"); ax.set_xlim(0.2, 1.5e6); ax.set_ylim(-0.6, len(lines) - 0.4)
ax.set_yticks(range(len(lines)), [n for n, _ in lines][::-1], color=INK); ax.grid(axis="y", visible=False)
ax.set_xticks([1, 10, 100, 1000, 1e4, 1e5, 1e6], ["1", "10", "100", "1,000", "10K", "100K", "1M"]); ax.minorticks_off()
if detailed:
    ax.set_xlabel("Simulation turns per second  (log scale)")
    fig.text(.035, .045, "* Approximate values read from the 2009 dissertation.", fontsize=8.5, color=QUIET)
    finish(fig, "speed.png", "From 0.6 to 309,000 turns per second",
           "Tracking 1,048,576 macroparticles. Twelve simulation turns make one revolution of the ring.")
else:
    ax.set_xlabel("turns a second, a million macroparticles (each gridline is ten times the last)")
    fig.text(0.02, 0.025, "* read off the chart in the 2009 dissertation", fontsize=9, color=QUIET)
    finish(fig, "speed.png", "Half a million times faster than where it started", "Turns tracked per second. Twelve turns make one revolution of the ring.")

# 2. instability
new, old = table("scan-tracker.csv"), table("scan-original.csv")
fig, ax = plt.subplots(figsize=(8.6, 4.6))
fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.13)
ax.axhline(NATURAL * 1e3, color=QUIET, lw=1.5, dashes=(6, 4), zorder=2)
if detailed:
    ax.text(7.08, NATURAL * 1e3 - .018, "Natural spread  1.271", color=QUIET, va="top", ha="right", fontsize=9)
else:
    ax.text(0.12, NATURAL * 1e3 - 0.012, "natural energy spread, 1.271", color=QUIET, va="top", fontsize=10)
tracker_label = "modern/tracker.cu, 1,048,576 macroparticles"
original_label = "the 2009 code, 65,536 macroparticles"
curve(ax, column(new, "population") / 1e11, column(new, "energy_spread") * 1e3, BLUE, tracker_label)
dots(ax, column(old, "population") / 1e11, column(old, "energy_spread") * 1e3, ORANGE, original_label)
ax.set_xlim(0, 7.2); ax.set_ylim(1.18, 2.0); ax.set_xlabel("electrons in the bunch (× 10¹¹)"); ax.set_ylabel("energy spread (× 10⁻³)")
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.98))
if detailed:
    ax.set_ylabel("RMS energy spread  (× 10⁻³)")
    ax.set_xlabel("Electrons in the bunch  (× 10¹¹)")
    finish(fig, "instability.png", "Onset of the longitudinal instability",
           "The rms energy spread begins to rise near 4.3 × 10¹¹ electrons with this wake field.")
else:
    finish(fig, "instability.png", "The bunch goes unstable at a little over 4 × 10¹¹ electrons", "Below that the wake field changes its shape but not its energy spread. Above it, it blows up.")

# 3. bunch length
exact = table("haissinski.csv")
fig, (ax, low) = plt.subplots(2, 1, figsize=(8.6, 5.6), height_ratios=[3, 1.15], sharex=True)
fig.subplots_adjust(left=0.1, right=0.97, top=0.85, bottom=0.11, hspace=0.12)
curve(ax, column(exact, "population") / 1e11, column(exact, "length_m") * 1e3, BLUE, "Haissinski equation")
low.axhline(0, color=BLUE, lw=2, zorder=2)
for rows, colour, name, dot in ((old, ORANGE, original_label, 12), (new, AQUA, tracker_label, 6)):
    keep = [r for r in rows if float(r["population"]) <= 4.26e11]
    x, y = column(keep, "population") / 1e11, column(keep, "length_m") * 1e3
    dots(ax, x, y, colour, name, dot)
    dots(low, x, 100 * (y / np.interp(x, column(exact, "population") / 1e11, column(exact, "length_m") * 1e3) - 1), colour, None, dot)
ax.legend(loc="upper left"); ax.set_ylabel("bunch length (mm)"); ax.set_xlim(0, 4.4)
low.set_ylabel("off by (%)"); low.set_ylim(-0.6, 0.6); low.set_xlabel("electrons in the bunch (× 10¹¹)")
if detailed:
    ax.set_ylabel("RMS bunch length  (mm)")
    low.set_ylabel("Difference  (%)")
    low.set_xlabel("Electrons in the bunch  (× 10¹¹)")
    finish(fig, "bunch-length.png", "Bunch length below the instability threshold",
           "The lower panel shows the percentage difference from the Haissinski solution.")
else:
    finish(fig, "bunch-length.png", "Below the instability, it agrees with the theory", "Bunch length from tracking and from solving the Haissinski equation directly, and the difference between them.")

# 4. shape of the bunch
shape = table("shape.csv")
fig, ax = plt.subplots(figsize=(8.6, 4.6))
fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.13)
for N, colour, name in (("5e+09", BLUE, "5 × 10⁹"), ("1e+11", ORANGE, "1 × 10¹¹"), ("3e+11", AQUA, "3 × 10¹¹")):
    r = [q for q in shape if q["population"] == N]
    x = column(r, "position_m") * 1e3
    curve(ax, x, column(r, "haissinski"), colour, f"{name} electrons")
    dots(ax, x[::3], column(r, "tracked")[::3], colour, None, 5.5, .9)
ax.set_xlim(5, 75); ax.set_ylim(0, None); ax.set_xlabel("position (mm)"); ax.set_ylabel("charge density (per metre)"); ax.legend(loc="upper right")
if detailed:
    ax.set_ylabel("Normalised line density  (m⁻¹)")
    ax.set_xlabel("Position  (mm)")
    ax.set_ylim(-2.2, 70)
    finish(fig, "bunch-shape.png", "How the wake field reshapes the bunch",
           "Dots show tracking after 48,000 turns. Lines give the stationary Haissinski profiles.")
else:
    finish(fig, "bunch-shape.png", "The wake field flattens the bunch and pushes it along", "Dots show a million macroparticles after 48,000 turns. Lines give the Haissinski solution.")

# 5. phase space
spaces = np.load(top / "results/phase-space.npz")
if detailed:
    ramp = LinearSegmentedColormap.from_list("density", palette.RAMP)
    fig, (profiles, axes) = plt.subplots(2, 2, figsize=(8.6, 6.2), height_ratios=[1, 3.6],
                                       sharex="col", sharey="row")
    fig.subplots_adjust(left=.10, right=.958, top=.805, bottom=.109, wspace=.07, hspace=.05)
    # A separate peak for each snapshot, as in the light version. The two
    # longitudinal projections, by contrast, share an absolute scale.
    key = fig.add_axes([.733, .917, .216, .014])
    key.imshow(np.linspace(0, 1, 256)[None], extent=(0, 1, 0, 1), cmap=ramp, aspect="auto")
    key.set_xticks(np.sqrt([0, .25, .5, 1]), ["0", "25", "50", "100%"], fontsize=8)
    key.set_yticks([])
    key.set_title("Density / panel peak", loc="left", fontsize=8.6, pad=5)
    key.grid(False)
    profiles[0].set_ylabel("Line density\n(m⁻¹)", fontsize=9)
else:
    ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e", "#082449"])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.7), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.77, bottom=0.12, wspace=0.05)
for i, (ax, name, title) in enumerate(zip(axes, ("stable", "unstable"), ("1 × 10¹¹ electrons", "6.5 × 10¹¹ electrons"))):
    d = spaces[name].astype(float)
    ax.imshow(np.sqrt(d / d.max()), origin="lower", extent=[-2, 82, -8.5, 8.5], aspect="auto", cmap=ramp, interpolation="bilinear")
    if detailed:
        profile = profiles[i]
        width = 84 / d.shape[1]
        x = -2 + (np.arange(d.shape[1]) + .5) * width
        rho = d.sum(axis=0) / d.sum() * 1000 / width
        curve(profile, x, rho, ORANGE, width=1.2)
        profile.fill_between(x, rho, color=ORANGE, alpha=.075)
        profile.set(xlim=(-2, 82), ylim=(0, 65), yticks=[0, 30, 60])
        profile.set_title(f"{name.title()}    ·    {title}", loc="left", fontsize=10.6, weight=600, pad=9)
        profile.tick_params(labelsize=8.5)
        ax.set_xticks([0, 20, 40, 60, 80])
    else:
        ax.set_title(f"{title}: {name}", loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Position  (mm)" if detailed else "position (mm)")
    ax.grid(False)
axes[0].set_ylabel("Energy deviation  δ  (× 10⁻³)" if detailed else "energy deviation (× 10⁻³)")
if detailed:
    finish(fig, "phase-space.png", "Longitudinal phase space",
           "1,048,576 macroparticles per bunch after 48,000 simulation turns.")
else:
    finish(fig, "phase-space.png", "What unstable looks like", "A million macroparticles after 48,000 turns. Darker areas have higher density.")
