"""Film an electron bunch starting from the stationary Haissinski distribution.

    make check-film    # CUDA and numpy, runs both populations, checks against results/
    make film          # also scipy, playwright, local Chrome or Chromium and ffmpeg with libx264
    make film-dark     # same data with an optional layer of tracked macroparticles in build/dark/

All outputs go in build/film/. Open bunch.html locally for the rotatable surface
and stable control. The two MP4s play at 30 fps and the GIF previews them at 2x.
The .u32 files contain unfiltered counts for turns 0, 4, ..., 3000 in (delta, z)
order. Position runs from -2 to 82 mm and delta from -0.0085 to +0.0085.
"""
import argparse
import base64
import gzip
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

import haissinski as H
import palette

TOP = Path(__file__).resolve().parents[1]
OUT = TOP / "build/film"
N = 1048576
TURNS, EVERY, SIDE = 3000, 4, 384
UNSTABLE, CONTROL = 6.5e11, 1e11
TRACERS = 2048


def steady_start(population, path):
    # Continue from lower charge to find the stationary (but possibly unstable) solution.
    rho = None
    for count in [p for p in (4e11, 5e11, 6e11) if p < population] + [population]:
        rho, ok = H.solve(count, rho)
        if not ok:
            raise RuntimeError(f"Haissinski iteration failed at {count:g}")
    rng = np.random.default_rng(2009)
    # The tabulated density samples are at cell centres.
    cdf = (np.cumsum(rho) - 0.5 * rho) / rho.sum()
    z = np.interp(rng.random(N), cdf, H.z)
    delta = rng.normal(0, H.spread, N).astype("f4")
    np.array([z, delta], dtype="f4").tofile(path)
    return delta.std(dtype=float)


def track(population, tracers=0):
    dest = OUT / f"{population:.3e}"
    dest.mkdir(parents=True, exist_ok=True)
    start = dest / "start.f32"
    initial = steady_start(population, start)

    def run(folder, turns, *args):
        subprocess.run([TOP / "build/simple", "--population", str(population), "--particles", str(N),
                        "--start", start, "--turns", str(turns), "--out", folder, *args], cwd=TOP, check=True)
        return np.loadtxt(folder / f"turns_{population:.3e}.csv", delimiter=",", skiprows=1)

    extra = ["--tracers", str(tracers)] if tracers else []
    film = run(dest, TURNS, "--frames", str(EVERY), "--save-particles", *extra)
    history = run(dest / "long", 48000, "--average", "24000")
    # The recorder splits a fused kernel. Check it against uninterrupted tracking every turn.
    np.testing.assert_array_equal(film, history[:TURNS])
    return np.r_[initial, film[:, 4]], history


def reference(code, population):
    table = np.genfromtxt(TOP / f"results/scan-{code}.csv", names=True, delimiter=",")
    return table[table["population"] == population][0]


def check(population, history, frames):
    dest = OUT / f"{population:.3e}"
    # Bin the saved coordinates independently at both ends of the film, including the input.
    for grid, file in [(frames[0], "start.f32"), (frames[-1], f"particles_{population:.3e}.f32")]:
        z, delta = np.fromfile(dest / file, "f4").reshape(2, N)
        xy = [(v + low) * np.float32(SIDE / np.float32(width))
              for v, low, width in [(z, 0.002, 0.084), (delta, 0.0085, 0.017)]]
        x, y = np.floor(xy).astype(int)
        keep = (x >= 0) & (x < SIDE) & (y >= 0) & (y < SIDE)
        expect = np.bincount(y[keep] * SIDE + x[keep], minlength=SIDE**2)
        np.testing.assert_array_equal(grid.ravel(), expect)
    tails = N - frames.sum(axis=(1, 2), dtype=np.int64)
    if tails.min() < 0 or tails.max() > N * 0.0001:
        raise ValueError("Check the phase-space window")
    # CSV row zero is the first completed step. Match the averaging interval in tools/results.py.
    length, spread = history[24000:, 3:5].mean(axis=0)
    print(f"\n{population:g} electrons, max outside the plot {tails.max()} of {N}")
    print(f"Mean length {length * 1000:.5f} mm, mean rms spread {spread:.8f}")
    for code in ("original", "tracker"):
        ref = reference(code, population)
        print(f"  vs {code}: length {length / ref['length_m'] - 1:+.3%}, spread {spread / ref['energy_spread'] - 1:+.3%}")
        np.testing.assert_allclose([length, spread], [ref["length_m"], ref["energy_spread"]], rtol=0.02)
    if population == CONTROL:
        # Check the entire trace too. A settled average alone would miss a start-up shock.
        np.testing.assert_allclose(history[:, 4], H.spread, rtol=0.01)
    else:
        np.testing.assert_allclose(history[:165, 4].mean(), H.spread, rtol=0.01)
        np.testing.assert_allclose(history[1000:TURNS, 4].mean(), spread, rtol=0.04)
    return dict(population=population, spread=spread, length=length, outside=int(tails.max()),
                original=reference("original", population)["energy_spread"],
                tracker=reference("tracker", population)["energy_spread"])


def sample(frames):
    from scipy.ndimage import gaussian_filter

    # Spatial kernel only. Sample every third bin at the centre of a 3 x 3 block.
    # Store sqrt(relative density) with headroom, squared again for the height.
    reduced = np.empty((len(frames), SIDE // 3, SIDE // 3), "f4")
    for i, frame in enumerate(frames):
        reduced[i] = gaussian_filter(frame.astype("f4"), 5, mode="constant")[1::3, 1::3]
    relative = np.sqrt(reduced / reduced[0].max()) * 250
    if relative.max() > 255:
        raise ValueError("Density exceeds the fixed display scale")
    return relative.round().astype("u1")


def tracer_data(pop, info):
    """Save a fixed sample of macroparticle paths, independently of the density scale."""
    dest = OUT / f"{pop:.3e}"
    points = np.fromfile(dest / f"tracers_{pop:.3e}.f32", "f4").reshape(TURNS // EVERY + 1, 2, TRACERS)
    for frame, file in [(points[0], "start.f32"), (points[-1], f"particles_{pop:.3e}.f32")]:
        np.testing.assert_array_equal(frame, np.fromfile(dest / file, "f4").reshape(2, N)[:, :TRACERS])
    z = points[0, 0]
    info["gold"] = np.flatnonzero((z >= .048) & (z < .050)).tolist()
    # Units of 1/2048 plot width or height. Preserve out-of-window positions.
    points[:, 0] = (points[:, 0] + .002) / .084
    points[:, 1] = (points[:, 1] + .0085) / .017
    if not np.isfinite(points).all() or np.max(np.abs(points)) >= 8:
        raise ValueError("Tracer coordinate outside encoding range")
    xy = (points * 2048).round().astype("<i2")
    # Delta encoding compresses well. Reset the predictor at the start of each run.
    return np.diff(xy, axis=0, prepend=np.zeros_like(xy[:1])).astype("<i2").tobytes()


def build_data(check_only=False, dark=False):
    runs, textures, paths = [], [], []
    for pop in (UNSTABLE, CONTROL):
        trace, history = track(pop, TRACERS if dark else 0)
        path = OUT / f"{pop:.3e}/frames_{pop:.3e}.u32"
        frames = np.memmap(path, "u4", "r").reshape(TURNS // EVERY + 1, SIDE, SIDE)
        info = check(pop, history, frames)
        if dark:
            paths.append(tracer_data(pop, info))
        runs.append(info)
        if not check_only:
            info["trace"] = (trace * 1000).round(6).tolist()
            textures.append(sample(frames))
    if check_only:
        return
    records = dict(runs=runs, turns=TURNS, every=EVERY, side=SIDE // 3, particles=N,
                   ms=1000 * H.length / H.c, divisions=H.parts, energy=H.E0 / 1e9)
    if dark:
        records.update(tracers=TRACERS, ramp=palette.RAMP, blue=palette.BLUE, amber=palette.AMBER,
                       ink=palette.INK, label=palette.LABEL, grid=palette.GRID)
    blob = gzip.compress(np.stack(textures).tobytes() + b"".join(paths), compresslevel=3, mtime=0)
    html = Path(__file__).with_suffix(".html").read_text()
    (OUT / "bunch.html").write_text(html.replace("{{theme}}", "dark" if dark else "light")
                                    .replace("{{records}}", json.dumps(records))
                                    .replace("{{frames}}", base64.b64encode(blob).decode()))


def render():
    from playwright.sync_api import sync_playwright

    # Draw both plots from the same texture in a local, offline browser. Step the player
    # explicitly so capture has no timing jitter even if rendering takes longer than 1/30 s.
    ffmpeg = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    movie = OUT / "bunch-4k.mp4"
    small = OUT / "bunch.mp4"
    encode = ["-c:v", "libx264", "-crf", "16", "-threads", "5", "-pix_fmt", "yuv420p",
              "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
              "-movflags", "+faststart", "-metadata", "title=Longitudinal bunch instability in the ILC damping ring"]
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
                                    args=["--enable-gpu", "--use-angle=gl"])
        page = browser.new_page(offline=True, viewport={"width": 1920, "height": 1080})
        page.goto((OUT / "bunch.html").as_uri())
        page.evaluate("window.ready")
        page.evaluate("resolution(2)")
        # Feed both encoders from the same lossless frames.
        cmd = ffmpeg + ["-f", "image2pipe", "-framerate", "30", "-c:v", "png", "-i", "-",
                        "-filter_complex_threads", "3", "-filter_complex",
                        "split[a][b];[a]scale=out_color_matrix=bt709[hi];[b]scale=1920:1080:flags=lanczos:out_color_matrix=bt709[lo]",
                        "-map", "[hi]", *encode, movie, "-map", "[lo]", *encode, small]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
            for step in range(0, TURNS + 1, EVERY):
                if step % 500 == 0:
                    print(f"Rendering turn {step} of {TURNS}", flush=True)
                source = page.evaluate("i => { draw(i); return view.toDataURL().split(',')[1] }", step // EVERY)
                png = base64.b64decode(source)
                if step in (0, 400, 800, 1200, TURNS):
                    (OUT / f"turn-{step}.png").write_bytes(png)
                writer.stdin.write(png)
        if writer.returncode:
            raise subprocess.CalledProcessError(writer.returncode, cmd)
        browser.close()
    # One frame in six at 10 fps includes the initial and final states and gives a compact loop.
    gif = ("select='not(mod(n,6))',setpts=N/(10*TB),scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=80[p];"
           "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run([*ffmpeg, "-i", small, "-filter_complex", gif, "-r", "10", "-loop", "0", OUT / "bunch.gif"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dark", action="store_true", help="use the dark palette and record macroparticle paths")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only track and check the two populations")
    mode.add_argument("--viewer", action="store_true", help="also build the standalone HTML, skip video encoding")
    args = parser.parse_args()
    if args.dark:
        OUT = TOP / "build/dark"
    build_data(args.check, args.dark)
    if not (args.viewer or args.check):
        render()
    print(f"Output in {OUT}")
