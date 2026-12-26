"""The steady shape of the bunch from the Haissinski equation, worked out on its own: no tracking, no particles, no GPU.

    python3 tools/haissinski.py 5e9 1e10 5e10 1e11

Below the instability threshold a tracking code has to agree with this. Above it the equation no longer describes the bunch.
"""
import sys
from pathlib import Path

import numpy as np

c, re, Cq, Cg = 299792458.0, 2.8179409e-15, 3.832e-13, 8.846e-5 / 1e27
parts, around, bpms, E0 = 12, 6476.440, 690, 5e9                                  # the lattice, as in original/src/cuda.cu
I1, I2, I3, I4 = (x / parts for x in (1.1181, 1.1698, 0.10291, 2.6871e-4))
V, w, length, gamma = 21.110e6 / E0 / parts, 650e6 * 2 * np.pi, around / parts, E0 / 511e3
u0 = Cg / 2 / np.pi * E0**3 * I2
centre = c / w * np.arcsin(u0 / V)
spread = np.sqrt(Cq * gamma**2 * I3 / (2 + I4 / I2) / I2)

wake_table = np.loadtxt(Path(__file__).parent.parent / "original/data/wakefield.dat")
h = 5e-5
z = np.arange(-0.02, 0.11, h)
W = bpms / around * np.interp(np.arange(len(z)) * h, wake_table[:, 0], wake_table[:, 1], right=0)
W[0] *= 0.5                                                                      # end point of the trapezium rule
size = 2 * len(z)
W_f = np.fft.rfft(W, size)


def solve(N, start=None):
    """Density at each z for N electrons, found by going round until it stops changing. Returns (density, converged)."""
    rho = np.exp(-((z - centre) ** 2) / 2 / 0.006**2) if start is None else start.copy()
    rho /= rho.sum() * h
    for _ in range(20000):
        behind = np.fft.irfft(np.fft.rfft(rho[::-1], size) * W_f, size)[: len(z)][::-1] * h     # charge ahead of z, times the wake it leaves
        force = V * np.sin(w * z / c) - u0 - N * re * length / gamma * behind
        potential = np.concatenate([[0], np.cumsum(0.5 * (force[1:] + force[:-1])) * h])
        new = np.exp(-(potential - potential.min()) / (I1 * spread**2))
        new /= new.sum() * h
        change = np.abs(new - rho).max() / rho.max()
        rho = 0.97 * rho + 0.03 * new
        if change < 1e-7:
            return rho, True
    return rho, False


def size_of(rho):
    middle = (z * rho).sum() * h
    return middle, np.sqrt((((z - middle) ** 2) * rho).sum() * h)


if __name__ == "__main__":
    print("  population   centre (mm)   length (mm)")
    for N in [float(a) for a in sys.argv[1:]] or [1e11]:
        rho, ok = solve(N)
        m, s = size_of(rho)
        print(f"  {N:10.3e}   {m * 1e3:11.4f}   {s * 1e3:11.4f}{'' if ok else '   did not settle'}")
