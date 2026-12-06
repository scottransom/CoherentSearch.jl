#!/usr/bin/env python3
"""
s3_analyze.py -- referee S3: false-alarm DENSITY against turn count r = f T.

    s3_analyze.py WHITE_DIR RED_DIR [--fap 1e-2] [--cuts 5.0,5.5] [-o s3.png]

Reads injection-free `mc_s1.py --fa-turns` runs (`s3_*.jsonl`, `s3red_*.jsonl`).
For each arm the cut is its matched threshold on the WHITE run at `--fap` false
alarms per realisation (`mc_analyze.matched_threshold`, pooled over the band).
Then, per turn band and per red-noise knee bin, it prints the false-alarm
density above that cut in units of per 1000 Fourier bins per realisation, and
its ratio to the white density averaged over all bands.

Searches of a whitened spectrum with a correct analytic sigma give a density
that is FLAT in r and independent of knee.  A rise at low r is `rednoise`'s
normalisation failing where its blocks are smallest; a rise with knee is
whitening that did not take.  The second table is the cut each (band, knee)
cell would need to hold the white density -- the threshold a careful survey
would have to apply there.

The matched cut at a low rate leaves almost no events in the low-turn bands (a
band of 10-50 bins holds a few thousand bins over the whole run), so the same
density is also given above fixed, lower cuts (`--cuts`), where there are
hundreds of events, with Poisson errors.  `-o` writes the figure: density
relative to white against turns, one panel per arm, one line per knee bin.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc_analyze as A

ARMS = ("coherent", "coherent_deep", "coherent_h240", "rseek_C", "rseek_B")


def load(d):
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "s3*.jsonl"))):
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "error" not in r:
                recs.append(r)
    return recs


def knee_lab(r):
    red = r.get("rednoise")
    if not red:
        return "white"
    k = red["fknee"]
    e = A.S1_KNEE_EDGES
    for lo, hi in zip(e[:-1], e[1:]):
        if lo <= k < hi:
            return f"{lo:g}-{hi:g}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("white")
    ap.add_argument("red")
    ap.add_argument("--fap", type=float, default=1e-2)
    ap.add_argument("--cuts", default="5.0,5.5",
                    help="fixed cuts for the high-count density table")
    ap.add_argument("--plot-cut", type=float, default=5.5)
    ap.add_argument("-o", "--out", default=None, help="figure (.png)")
    a = ap.parse_args()
    white, red = load(a.white), load(a.red)
    if not white or not red:
        raise SystemExit("need both runs")
    bands = None
    for r in white:
        bands = (r.get("config") or {}).get("turn_edges")
        if bands:
            break
    labs = [f"{lo:g}-{hi:g}" for lo, hi in zip(bands[:-1], bands[1:])]
    width = {l: hi - lo for l, lo, hi in zip(labs, bands[:-1], bands[1:])}
    groups = [("white", white)] + [
        (f"{lo:g}-{hi:g}", [r for r in red if knee_lab(r) == f"{lo:g}-{hi:g}"])
        for lo, hi in zip(A.S1_KNEE_EDGES[:-1], A.S1_KNEE_EDGES[1:])]
    print(f"{len(white)} white, {len(red)} red injection-free realisations; "
          f"turn bands {labs}")

    for arm in ARMS:
        if not any(arm in r["results"] for r in white):
            continue
        cut, n, _ = A.matched_threshold(white, arm, a.fap)
        print(f"\n=== {arm}: white matched cut {cut:.2f} at {a.fap:g} FA/realisation ===")
        dens, need = {}, {}
        for g, rs in groups:
            rs = [r for r in rs if arm in r["results"]]
            if not rs:
                continue
            for l in labs:
                tops = [np.asarray(r["results"][arm]["false_turns"][l]["top"])
                        for r in rs]
                trunc = sum(r["results"][arm]["false_turns"][l]["truncated"] for r in rs)
                cnt = sum(int((t >= cut).sum()) for t in tops)
                dens[(g, l)] = (1e3 * cnt / (len(rs) * width[l]), cnt, len(rs), trunc)
                allv = np.sort(np.concatenate(tops))[::-1] if tops else np.zeros(0)
                need[(g, l)] = allv
        wd = [dens[("white", l)][1] for l in labs]
        wtot = 1e3 * sum(wd) / (len(white) * sum(width.values()))
        print(f"  false alarms per 1000 Fourier bins per realisation above {cut:.2f} "
              f"(white mean {wtot:.4f}); ratio to it in brackets; '!' = a band whose "
              "stored tail was truncated")
        print(f"{'knee':>12} {'nreal':>6} " + " ".join(f"{l:>17}" for l in labs))
        for g, rs in groups:
            if (g, labs[0]) not in dens:
                continue
            cells = []
            for l in labs:
                d, c, nr, tr = dens[(g, l)]
                cells.append(f"{d:8.4f} [{d / wtot if wtot else np.nan:5.2f}]{'!' if tr else ' '}")
            print(f"{g:>12} {dens[(g, labs[0])][2]:>6d} " + " ".join(f"{c:>17}" for c in cells))
        # the cut each cell needs to hold the white mean density
        print(f"  cut needed in each cell to hold the white mean density "
              f"('<' = below the {5.0:g} reporting floor)")
        print(f"{'knee':>12} " + " ".join(f"{l:>9}" for l in labs))
        for g, rs in groups:
            if (g, labs[0]) not in need:
                continue
            nr = dens[(g, labs[0])][2]
            cells = []
            for l in labs:
                k = int(round(wtot * nr * width[l] / 1e3))
                v = need[(g, l)]
                cells.append(f"{v[k - 1]:9.2f}" if k >= 1 and len(v) >= k
                             else f"{'<5':>9}")
            print(f"{g:>12} " + " ".join(cells))

    # Fixed, lower cuts: enough events to see a trend in r.
    cuts = [float(x) for x in a.cuts.split(",") if x]
    curves = {}
    for arm in ARMS:
        if not any(arm in r["results"] for r in white):
            continue
        for cut in cuts:
            print(f"\n=== {arm}: density above fixed cut {cut:g}, per 1000 bins per "
                  "realisation, +- Poisson; [ratio to white in the same band] ===")
            print(f"{'knee':>12} {'nreal':>6} " + " ".join(f"{l:>22}" for l in labs))
            wd = {}
            for g, rs in groups:
                rs = [r for r in rs if arm in r["results"]]
                if not rs:
                    continue
                cells, row = [], []
                for l in labs:
                    ft = [r["results"][arm]["false_turns"][l] for r in rs]
                    # a truncated tail holds only the top values: if its lowest
                    # stored value is above the cut, the count is a lower bound
                    lowb = any(f["truncated"] and len(f["top"]) and min(f["top"]) > cut
                               for f in ft)
                    cnt = sum(int((np.asarray(f["top"]) >= cut).sum()) for f in ft)
                    norm = 1e3 / (len(rs) * width[l])
                    d, e = cnt * norm, np.sqrt(max(cnt, 1)) * norm
                    if g == "white":
                        wd[l] = d
                    rat = d / wd[l] if wd.get(l) else np.nan
                    row.append((d, e, rat, cnt, lowb))
                    cells.append(f"{d:7.3f}+-{e:5.3f} [{rat:4.2f}]{'>' if lowb else ' '}")
                curves[(arm, cut, g)] = row
                print(f"{g:>12} {len(rs):>6d} " + " ".join(f"{c:>22}" for c in cells))
            print("  ('>' = a stored tail was truncated above the cut: a lower bound)")
    if a.out:
        plot(curves, a, labs, bands, groups)
    return 0


def plot(curves, a, labs, bands, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = [m for m in ARMS if (m, a.plot_cut, "white") in curves]
    mids = [np.sqrt(lo * hi) for lo, hi in zip(bands[:-1], bands[1:])]
    cols = plt.cm.plasma(np.linspace(0.05, 0.85, len(groups) - 1))
    fig, axes = plt.subplots(1, len(arms), figsize=(3.3 * len(arms), 3.6),
                             sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        w = curves[(arm, a.plot_cut, "white")]
        # one reference per arm: white's density pooled over all bands
        wref = (sum(x[3] for x in w) /
                sum(x[3] / x[0] for x in w if x[0] > 0) if any(x[0] for x in w) else np.nan)
        for j, ((g, _), c) in enumerate(zip(groups, ["k"] + list(cols))):
            row = curves.get((arm, a.plot_cut, g))
            if not row:
                continue
            d = np.array([x[0] for x in row])
            e = np.array([x[1] for x in row])
            x = np.array(mids) * 1.04 ** (j - len(groups) / 2)
            ax.errorbar(x, np.maximum(d / wref, 0.05), yerr=e / wref, fmt="o-", ms=3,
                        lw=1.6 if g == "white" else 1, color=c, capsize=0,
                        label="white" if g == "white" else f"knee {g} Hz")
        ax.axhline(1, color="0.5", lw=0.7)
        ax.set_xscale("log")
        ax.set_ylim(0, 2.6)
        ax.set_xlim(9, 1200)
        ax.set_xlabel("turns (Fourier bin of the fundamental)")
        ax.set_title(f"{arm}  (white: {wref:.2g} per 1000 bins)", fontsize=9)
    axes[0][0].set_ylabel(f"false-alarm density above S/N {a.plot_cut:g}\n"
                          "relative to white noise (all bands)")
    axes[0][-1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
