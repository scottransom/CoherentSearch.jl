#!/usr/bin/env python3
"""
plot_interp_vs_dtft.py -- the S2 appendix figure from `interp_vs_dtft.jl`'s output.

    python3 bench/plot_interp_vs_dtft.py OUTDIR/interp_vs_dtft.txt -o FIG.pdf

Three panels, every number read from the text file (nothing recomputed):

  (a) noise: interpolation error power (fraction of the bin power) against r
      near DC, for m = 8-64 with the edge handled by conjugate reflection
      (solid), and the shipped kernel at m = 16 (dashed), which drops the
      harmonic below r = m/2 - 1.  Gray ticks: the truncation law 0.203/m.
  (b) sinc in place of the exact periodic (Dirichlet) kernel: the difference in
      recovered power of a sinusoid at a half-bin offset (r0 = N/4 + 1/2), against
      N.  The powers are printed to 1e-9, so the plot stops there.
  (c) Gaussian pulses (1%, 5% and 20% FWHM duty, 60 harmonics, m = 16): the
      loss in squared S/N, 1 - Re(sum conj(X) Xhat)/sum|X|^2, against the turn
      count r0, for the shipped kernel and the reflected one (truncation alone).
      Each point averages a 0.1-turn grid over one whole turn [n, n+1), i.e. over
      the fractional offset, which otherwise makes the curves oscillate.  This replaced the complex error |Xhat - X|^2 that the
      first version plotted: that also counts the leakage of the pulse's own
      negative-frequency image, which is error but not loss, and it made a
      spurious-looking peak at r0 ~ 8 where the image has just left the window.
"""

import argparse
import re
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

SER = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
})


def parse(path):
    noise = defaultdict(dict)      # (N, m, kind) -> {(a, b): err}
    sine = []                      # (N, m, r0, P[ship,sincR,dirR])
    gp = []                        # (N, duty, r0, err[ship,sincR,dirR])
    gl = []                        # (N, duty, r0, loss[ship,sincR,dirR])
    rn = re.compile(r"noise N=(\d+)\s+m=(\d+)\s+r=\[\s*([\d.]+),\s*([\d.]+)\)\s+(\w+)\s+err=([\d.e+-]+)")
    rs = re.compile(r"sine\s+N=(\d+)\s+m=(\d+)\s+r0=\s*([\d.]+)\s+P\[ship,sincR,dirR\]=\s*([\d.]+) ([\d.]+) ([\d.]+)")
    rl = re.compile(r"gloss N=(\d+)\s+m=(\d+)\s+duty=([\d.]+) r0=\s*([\d.]+)\s+loss\[ship,sincR,dirR\]=\s*([\d.e+-]+) ([\d.e+-]+) ([\d.e+-]+)")
    rg = re.compile(r"gpuls N=(\d+)\s+m=(\d+)\s+duty=([\d.]+) r0=\s*([\d.]+)\s+err\[ship,sincR,dirR\]=\s*([\d.e+-]+) ([\d.e+-]+) ([\d.e+-]+)")
    for line in open(path):
        if (mt := rn.match(line)):
            N, m, a, b, k, e = mt.groups()
            noise[(int(N), int(m), k)][(float(a), float(b))] = float(e)
        elif (mt := rs.match(line)):
            N, m, r0, *p = mt.groups()
            sine.append((int(N), int(m), float(r0), [float(x) for x in p]))
        elif (mt := rl.match(line)):
            N, m, d, r0, *e = mt.groups()
            gl.append((int(N), float(d), float(r0), [float(x) for x in e]))
        elif (mt := rg.match(line)):
            N, m, d, r0, *e = mt.groups()
            gp.append((int(N), float(d), float(r0), [float(x) for x in e]))
    return noise, sine, gp, gl


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("txt")
    ap.add_argument("-o", "--out", default="interp_vs_dtft.pdf")
    ap.add_argument("--N", type=int, default=65536, help="N for panel (a)")
    a = ap.parse_args()
    noise, sine, gp, gl = parse(a.txt)

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)

    # (a) noise error vs r near DC
    ax = axs[0]
    for i, m in enumerate((8, 16, 32, 64)):
        d = noise.get((a.N, m, "sincR"))
        if not d:
            continue
        cells = sorted((k, v) for k, v in d.items() if k[1] <= 24)
        x = [0.5 * (k[0] + k[1]) for k, _ in cells]
        ax.plot(x, [v for _, v in cells], color=SER[i], lw=2, label=f"m = {m}, reflected")
        ax.plot([24.5, 25.5], [0.203 / m] * 2, color=INK2, lw=1.5)
    d = noise.get((a.N, 16, "ship"))
    if d:
        cells = sorted((k, v) for k, v in d.items() if k[1] <= 24)
        ax.plot([0.5 * (k[0] + k[1]) for k, _ in cells], [v for _, v in cells],
                color=SER[1], lw=2, ls="--", label="m = 16, shipped")
        ax.axvline(16 / 2 - 1, color=INK2, lw=0.8, ls=":")
        ax.text(16 / 2 - 1 + 0.3, 2.0, "m/2 − 1", color=INK2, fontsize=8, va="top")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 3)
    ax.set_xlim(0, 26)
    ax.set_xlabel("Fourier frequency r (bins)")
    ax.set_ylabel("error power / bin power")
    ax.set_title(f"(a) noise near DC, N = {a.N}", loc="left", color=INK)
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.82))
    ax.grid(color=GRID, lw=0.6)

    # (b) sinc vs Dirichlet against N
    ax = axs[1]
    for i, m in enumerate((8, 16, 32)):
        pts = sorted((N, abs(p[1] - p[2])) for N, mm, r0, p in sine
                     if mm == m and abs(r0 - (N / 4 + 0.5)) < 1e-6)
        if pts:
            Ns, dv = zip(*pts)
            dv = np.maximum(dv, 1e-10)
            ax.plot(Ns, dv, color=SER[i], lw=2, marker="o", ms=6, mec="white", label=f"m = {m}")
    ax.axhline(1e-9, color=INK2, lw=0.8, ls=":")
    ax.text(70, 1.3e-9, "resolution of the printed values", color=INK2, fontsize=7.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(5e-10, 1e-2)
    ax.set_xlabel("FFT length N")
    ax.set_ylabel("|P(sinc) − P(Dirichlet)|")
    ax.set_title("(b) sinc vs periodic kernel, r0 = N/4 + 1/2", loc="left", color=INK)
    ax.legend(fontsize=8)
    ax.grid(color=GRID, lw=0.6)

    # (c) Gaussian pulses at few turns: loss in squared S/N
    ax = axs[2]
    Nc = max(N for N, *_ in gl)
    for i, d in enumerate(sorted({d for _, d, _, _ in gl})):
        byturn = defaultdict(list)
        for N, dd, r0, e in gl:
            if N == Nc and dd == d:
                byturn[int(np.floor(r0))].append(e)
        turns = sorted(byturn)
        x = [t + 0.5 for t in turns]
        avg = [np.mean(byturn[t], axis=0) for t in turns]
        ax.plot(x, [v[0] for v in avg], color=SER[i], lw=1.8, ls="--", marker="o", ms=3.5,
                label=f"{100 * d:g}% duty, shipped")
        ax.plot(x, [v[1] for v in avg], color=SER[i], lw=1.2, label=f"{100 * d:g}% duty, reflected")
    ax.axvline(8, color=INK2, lw=0.8, ls=":")
    ax.text(8.5, 0.6, "8 turns: the\ndocumented floor", color=INK2, fontsize=8, va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 1.5)
    ax.set_xticks([2, 4, 8, 16, 32])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("turns in the data, r0")
    ax.set_ylabel("loss in (S/N)$^2$")
    ax.set_title(f"(c) Gaussian pulses, m = 16, N = {Nc}", loc="left", color=INK)
    ax.legend(fontsize=7.5, loc="center right", bbox_to_anchor=(1.0, 0.62))
    ax.grid(color=GRID, lw=0.6)

    fig.savefig(a.out)
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
