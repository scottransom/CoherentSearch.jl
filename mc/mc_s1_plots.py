#!/usr/bin/env python3
"""
mc_s1_plots.py -- summary figures for referee test S1 (`mc_s1.py`).

    mc_s1_plots.py WHITE_DIR RED_DIR -o OUTDIR [--fap 1e-2]

Every number is the one `mc_analyze.py` prints for the same records: the same
rows, the same per-knee matched cuts (`CutBook`, `--match knee`), the same
hit tolerance, and the same bootstrap over REALISATIONS for the error bars.
This script only draws them.

Figures (PNG, plus PDF for the line plots):

  s1_white_marginals   detection % vs duty and vs turns, white noise
  s1_red_marginals     detection % vs duty, turns and red-noise knee
  s1_white_grid        turns x duty heatmaps, one per arm
  s1_white_diff        each coherent arm minus rseek_B, turns x duty
  s1_red_grid          turns x knee heatmaps, one per arm
  s1_red_diff          each coherent arm minus rseek_B, turns x knee
  s1_red_grid_duty     turns x duty heatmaps under red noise (pooled over knee)
  s1_riptide_fix       patched minus stock riptide, turns x duty, both runs
  s1_det_vs_compute    detection % against SEARCH-ONLY seconds per realisation
                       (needs --timing, the JSON from `s1_fixed_cost.py`)
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc_analyze as A

# Fixed categorical order (the dataviz reference palette); coherent arms solid,
# riptide dashed, the prepfold ceiling a gray dotted line.
ARMS = [("coherent", "coherent (60 h)", "#257de0", "-", "o"),
        ("coherent_deep", "coherent_deep (120 h)", "#f47230", "-", "s"),
        ("coherent_h240", "coherent_h240", "#00b894", "-", "D"),
        ("coherent_h480", "coherent_h480", "#f2a600", "-", "^"),
        ("rseek_B", "rseek_B (960-1040 bins)", "#ee7fac", "--", "v"),
        ("rseek_C", "rseek_C (120-140 bins)", "#008a17", "--", "P")]
CEIL = ("prepfold_snr1", "prepfold (known P)", "#888888", ":", None)
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"

SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"])
DIV = LinearSegmentedColormap.from_list(
    "div", ["#b8282a", "#ec4647", "#f4a3a3", "#efefef", "#9dc8f7", "#338ced", "#0f4a96"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160,
    "legend.frameon": False,
})

AXLAB = {"ducy": "FWHM duty cycle", "turns": "turns in the data (f0 T)",
         "fknee": "red-noise knee (Hz)", "snr": "injected S/N"}


def prepare(path, fap):
    recs = A.load([path])
    A.BINS.update(A.S1_BINS)
    A.KNEE_EDGES = A.S1_KNEE_EDGES
    rws = A.rows(recs, hit_tol=A.HIT_TOL)
    A.apply_weights(rws, "tpa")
    thr = A.CutBook(recs, "knee", "knee", 6.0).at(fap)
    thr["_default"] = 6.0
    ms = A.present(rws, A.METHODS)
    rws = A.common(rws, ms)
    return recs, rws, thr


def binlab(lo, hi, key):
    if key == "ducy":
        return f"{100 * lo:g}-{100 * hi:g}%"
    return f"{lo:g}-{hi:g}"


def assign(rws, key):
    e = A.BINS[key]
    return np.array([(-1 if r.get(key) is None else
                      int(np.searchsorted(e, r[key], side="right")) - 1) for r in rws])


def marginal(ax, rws, thr, key, rng, nboot, title, ceiling=True):
    e = np.asarray(A.BINS[key], dtype=float)
    x = np.sqrt(e[:-1] * e[1:])
    idx = assign(rws, key)
    for m, lab, col, ls, mk in ARMS + ([CEIL] if ceiling else []):
        if not any(m in r for r in rws):
            continue
        p, se = [], []
        for j in range(len(x)):
            g = [r for r, i in zip(rws, idx) if i == j]
            v, s, _ = A.boot_det(g, m, thr.get(m, thr["_default"]), nboot, rng)
            p.append(100 * v)
            se.append(100 * s if np.isfinite(s) else 0.0)
        ax.errorbar(x, p, yerr=se, color=col, ls=ls, lw=2, marker=mk, ms=6,
                    mec="white", mew=1.2, capsize=0, label=lab,
                    zorder=2 if m == CEIL[0] else 3)
    ax.set_xscale("log")
    ax.set_xlabel(AXLAB[key])
    if key == "ducy":
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    else:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks(e)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title(title, loc="left", color=INK)


def grid_vals(rws, thr, m, yk, xk):
    yi, xi = assign(rws, yk), assign(rws, xk)
    ny, nx = len(A.BINS[yk]) - 1, len(A.BINS[xk]) - 1
    out = np.full((ny, nx), np.nan)
    t = thr.get(m, thr["_default"])
    for a in range(ny):
        for b in range(nx):
            g = [r for r, p, q in zip(rws, yi, xi) if p == a and q == b]
            if len(g) >= 15:
                out[a, b] = 100 * A._det(g, m, t)[0]
    return out


def heat(ax, vals, yk, xk, cmap, norm, title, fmt="{:.0f}", signed=False):
    ye, xe = A.BINS[yk], A.BINS[xk]
    im = ax.imshow(vals, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(xe) - 1))
    ax.set_xticklabels([binlab(a, b, xk) for a, b in zip(xe[:-1], xe[1:])],
                       rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(ye) - 1))
    ax.set_yticklabels([binlab(a, b, yk) for a, b in zip(ye[:-1], ye[1:])], fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(xe) - 1, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ye) - 1, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    for (a, b), v in np.ndenumerate(vals):
        if not np.isfinite(v):
            continue
        rgba = cmap(norm(v))
        lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        txt = ((f"{v:+.0f}" if round(v) != 0 else "0") if signed else fmt.format(v))
        ax.text(b, a, txt, ha="center", va="center", fontsize=8,
                color="white" if lum < 0.5 else INK)
    ax.set_title(title, loc="left", color=INK)
    return im


def heat_panel(rws, thr, yk, xk, path, suptitle):
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True, sharey=True,
                            constrained_layout=True)
    norm = plt.Normalize(0, 100)
    for ax, (m, lab, *_rest) in zip(axs.flat, ARMS):
        t = thr.get(m)
        im = heat(ax, grid_vals(rws, thr, m, yk, xk), yk, xk, SEQ, norm,
                  f"{lab}   (cut {t})")
    for ax in axs[-1]:
        ax.set_xlabel(AXLAB[xk])
    for ax in axs[:, 0]:
        ax.set_ylabel(AXLAB[yk])
    fig.colorbar(im, ax=axs, shrink=0.6, label="detection %")
    fig.suptitle(suptitle, x=0.01, ha="left", color=INK)
    fig.savefig(path)
    plt.close(fig)


def diff_panel(rws, thr, yk, xk, path, suptitle, ref="rseek_B"):
    refv = grid_vals(rws, thr, ref, yk, xk)
    coh = [a for a in ARMS if a[0].startswith("coherent")]
    diffs = [grid_vals(rws, thr, m, yk, xk) - refv for m, *_ in coh]
    lim = max(np.nanmax(np.abs(d)) for d in diffs)
    norm = TwoSlopeNorm(0.0, -lim, lim)
    fig, axs = plt.subplots(1, len(coh), figsize=(16, 4.4), sharey=True,
                            constrained_layout=True)
    for ax, d, (m, lab, *_rest) in zip(axs, diffs, coh):
        im = heat(ax, d, yk, xk, DIV, norm, f"{lab} minus {ref}", signed=True)
        ax.set_xlabel(AXLAB[xk])
    axs[0].set_ylabel(AXLAB[yk])
    fig.colorbar(im, ax=axs, shrink=0.8,
                 label=f"detection-% points (blue: coherent better)")
    fig.suptitle(suptitle, x=0.01, ha="left", color=INK)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("white")
    ap.add_argument("red")
    ap.add_argument("-o", "--outdir", default=".")
    ap.add_argument("--fap", type=float, default=1e-2)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--timing", default=None,
                    help="s1_fixed_cost.py JSON: adds the detection-vs-compute figure")
    args = ap.parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)
    out = lambda n: os.path.join(args.outdir, n)
    rng = np.random.default_rng(1)
    tag = f"matched at {args.fap:g} false alarms per realisation"

    _, wr, wt = prepare(args.white, args.fap)
    _, rr, rt = prepare(args.red, args.fap)

    # --- marginals -----------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, constrained_layout=True)
    marginal(axs[0], wr, wt, "ducy", rng, args.boot, "by duty cycle")
    marginal(axs[1], wr, wt, "turns", rng, args.boot, "by turns")
    axs[0].set_ylabel("detection %")
    axs[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(f"S1, white noise: {len(wr)} injections, {tag}", x=0.01, ha="left",
                 color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(out(f"s1_white_marginals.{ext}"))
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True, constrained_layout=True)
    # No prepfold here: it folds the UNwhitened series, its per-knee null cut
    # runs 7 to 1650, and it is no ceiling under red noise.
    marginal(axs[0], rr, rt, "ducy", rng, args.boot, "by duty cycle", ceiling=False)
    marginal(axs[1], rr, rt, "turns", rng, args.boot, "by turns", ceiling=False)
    marginal(axs[2], rr, rt, "fknee", rng, args.boot, "by red-noise knee", ceiling=False)
    axs[0].set_ylabel("detection %")
    axs[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(f"S1, red noise (knee 0.01-5 Hz): {len(rr)} injections, cuts {tag} "
                 "per knee bin (prepfold omitted: it folds the unwhitened series)",
                 x=0.01, ha="left", color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(out(f"s1_red_marginals.{ext}"))
    plt.close(fig)

    # --- grids ---------------------------------------------------------------
    heat_panel(wr, wt, "turns", "ducy", out("s1_white_grid.png"),
               f"S1 white noise: detection % over turns x duty, {tag}")
    diff_panel(wr, wt, "turns", "ducy", out("s1_white_diff.png"),
               "S1 white noise: coherent arms minus rseek_B, same injections, same noise")
    heat_panel(rr, rt, "turns", "fknee", out("s1_red_grid.png"),
               f"S1 red noise: detection % over turns x knee, {tag} per knee bin")
    diff_panel(rr, rt, "turns", "fknee", out("s1_red_diff.png"),
               "S1 red noise: coherent arms minus rseek_B over turns x knee")
    heat_panel(rr, rt, "turns", "ducy", out("s1_red_grid_duty.png"),
               "S1 red noise: detection % over turns x duty, pooled over knee "
               "(each knee bin cut at its own rate)")

    # --- riptide patch -------------------------------------------------------
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True, constrained_layout=True)
    pairs = [(wr, wt, "rseek_B", "white"), (wr, wt, "rseek_C", "white"),
             (rr, rt, "rseek_B", "red"), (rr, rt, "rseek_C", "red")]
    ds = [grid_vals(r, t, m + "fix", "turns", "ducy") - grid_vals(r, t, m, "turns", "ducy")
          for r, t, m, _ in pairs]
    lim = max(3.0, max(np.nanmax(np.abs(d)) for d in ds))
    norm = TwoSlopeNorm(0.0, -lim, lim)
    for ax, d, (_, _, m, lab) in zip(axs, ds, pairs):
        im = heat(ax, d, "turns", "ducy", DIV, norm, f"{m}fix minus {m}, {lab}", signed=True)
        ax.set_xlabel(AXLAB["ducy"])
    axs[0].set_ylabel(AXLAB["turns"])
    fig.colorbar(im, ax=axs, shrink=0.8, label="detection-% points (blue: patch better)")
    fig.suptitle("riptide issue #14 patch: patched minus stock build, same injections",
                 x=0.01, ha="left", color=INK)
    fig.savefig(out("s1_riptide_fix.png"))
    plt.close(fig)
    if args.timing:
        tj = json.load(open(args.timing))
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True,
                                constrained_layout=True)
        for ax, (r, t, lab) in zip(axs, ((wr, wt, "white noise"), (rr, rt, "red noise"))):
            for m, name, col, ls, mk in ARMS:
                if m not in tj["arms"]:
                    continue
                c = tj["arms"][m]["compute"]
                p, se, _ = A.boot_det(r, m, t.get(m), args.boot, rng)
                ax.errorbar([c], [100 * p], yerr=[100 * se], color=col, marker=mk,
                            ms=9, mec="white", mew=1.2, ls="none", label=name)
                ax.annotate(name.split(" (")[0], (c, 100 * p), xytext=(7, -3),
                            textcoords="offset points", fontsize=8, color=INK2)
            for fam, col, ls in (("coherent", INK2, "-"), ("rseek_", INK2, "--")):
                pts = sorted((tj["arms"][m]["compute"],
                              100 * A._det(r, m, t.get(m))[0])
                             for m, *_ in ARMS if m.startswith(fam) and m in tj["arms"])
                ax.plot(*zip(*pts), color=col, ls=ls, lw=0.8, zorder=1)
            ax.set_xscale("log")
            ax.set_xlim(0.07, 60)
            ax.set_xlabel(f"search-only seconds per realisation ({tj['host']}, -t 1, idle)")
            ax.grid(color=GRID, lw=0.8)
            ax.set_title(lab, loc="left", color=INK)
        axs[0].set_ylabel("detection %")
        axs[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.suptitle("S1: detection against compute.  Start-up (0.75-1.3 s per process) "
                     "removed by a near-empty-band run of the same command",
                     x=0.01, ha="left", color=INK)
        for ext in ("png", "pdf"):
            fig.savefig(out(f"s1_det_vs_compute.{ext}"))
        plt.close(fig)
    print("wrote", ", ".join(sorted(f for f in os.listdir(args.outdir)
                                    if f.startswith("s1_"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
