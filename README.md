# Tracking an electron bunch in the ILC damping ring

Follows a bunch of electrons round a storage ring, turn by turn, to find out how many you can put in it before its own wake field
makes it unstable.

**It is now half a million times faster than where it started.** With a million macroparticles, the C++ program it began as did about 0.6
turns a second on a 2009 processor. The improved code does 309,000 on an RTX 5090. Moving it to CUDA in 2009 made it 60 times faster,
17 years of better graphics cards another 16, and the 2026 rewrite another 500.

- **The original code: [`original/`](original/)**. CUDA from 2009, written for an MPhys project at the University of Liverpool and left
  exactly as it was. The physics is in [`kernel.cu`](original/src/kernel.cu). To run it today, use `make original`.
- **The improved code: [`modern/`](modern/)**. The same physics in 2026, about 500 times faster than the original on the same card.
  [`simple.cu`](modern/simple.cu) is the one to read, [`tracker.cu`](modern/tracker.cu) is the fast one.

![Turns per second: C++ in 2009, CUDA in 2009, the same code today, and the new versions](graphs/speed.png)

## Try it

You need Linux, an NVIDIA card from about 2016 or later, and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (12.8
or later for an RTX 50-series card).

```
make
./build/tracker --population 1e11
```

To find where the bunch goes unstable, which takes about eight seconds on an RTX 5090:

```
./build/tracker --scan 0.25e11 7e11 0.25e11 --particles 1048576 --turns 48000 --average 24000 --out scan
```

![Energy spread against bunch population: flat until a little over 4e11 electrons, then rising steeply](graphs/instability.png)

`--help` lists the other options. `--wake` takes a different wake field: two columns, distance in metres evenly spaced from zero, and
the wake.

| | |
|---|---|
| `make original` | builds the 2009 code so that it runs today |
| `make check` | compares old, new and theory (needs Python with numpy) |
| `make results` | runs everything behind the graphs, about five minutes |
| `make graphs` | redraws them (numpy and matplotlib) |

If `nvcc` is not on your path, add `NVCC=/usr/local/cuda/bin/nvcc`.

## What it does

Every turn, each of up to a million macroparticles gets a push from the RF cavities, loses energy to synchrotron radiation, gets a random
kick from quantum emission, and moves along the bunch. The shape of the bunch is then convolved with the wake function to find the
kick it gives itself. The lattice is the 6.4 km ILC damping ring at 5 GeV, with the wake of 690 beam position monitors. A "turn" is a
twelfth of a revolution.

![Phase space of a stable bunch, a smooth ellipse, and an unstable one, twisted into arms](graphs/phase-space.png)

## Is it right?

Given the same random numbers, `modern/simple.cu` follows the 2009 code turn by turn to within 0.01 %. Below the instability, both new
programs agree with the Haissinski equation, solved separately, to about 0.1 % in [bunch length](graphs/bunch-length.png).

![Shape of the bunch at three populations, tracked macroparticles on top of the Haissinski solution](graphs/bunch-shape.png)

## Where the speed comes from

- **Five loops tidied:** running totals kept in a variable instead of the card's main memory (`compare/quicker.patch`). Same answers.
- **`modern/simple.cu`:** three kernels a turn instead of about thirty.
- **`modern/tracker.cu`:** launched once for thousands of turns, with the macroparticles kept in the chip's own fast memory throughout.

## Things to know

- `original/` does not run as it stands: it was put away half way through a change, and current compilers reject two of its files.
  `make original` builds a copy with a stand-in for `main.cpp`, and fixes one read past the end of an array.
- The threshold depends on the wake field. The table here is not the one used in the dissertation, so the two differ.
- `tracker` holds about 1.29 million macroparticles on an RTX 5090, and fewer on smaller cards. `simple` is limited only by the card's memory.
- Only tested on an RTX 5090 with CUDA 12.9.

## Credits

The 2009 CUDA code was a port by Alex Thorley of C++ code written by A. Wolski. Its `reduce` kernel is from the NVIDIA CUDA SDK. The
2026 code, tools and graphs were written by Claude (Anthropic) with Alex Thorley.

A version of this work was used in M. Korostelev et al.,
[Impedance and single-bunch instabilities in the ILC damping ring](https://accelconf.web.cern.ch/IPAC10/papers/wepe095.pdf), IPAC'10.
