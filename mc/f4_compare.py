#!/usr/bin/env python3
"""
f4_compare.py -- referee item F4: what the slow-end ladder fix (3c438a7) and the
low-turn harmonic-removal fix (c49f3c9) did to the main Monte Carlo.

"Before" is the code the original runs used and "after" is whatever the patch
run used (8835ff1 for /data1/mc/f4_*), so the comparison carries EVERY change in
between -- in particular the comb filter (`remove_periodic`, 398275f), which
deletes ~1-3% of faint (S/N 6-10) narrow (duty < 1%) pulsars when one high
harmonic fluctuates above 8x harmonics 1-4.  Those show up as hits that vanish.
The fixes themselves only ever raise a paired S/N or keep it equal.

    f4_compare.py /data1/mc/f4_white /data1/mc/f4_red --fap 0.1 -o f4

Each directory is a COPY of an MC subset in which only the coherent arms were
re-run at the fixed code, as patch files named ``--new`` (default
``mcpatch_coherent_eiger_*.jsonl``).  "Before" is the same directory without those
files, so before and after are the SAME injections in the SAME noise.  Each side
gets its own matched threshold (`mc_analyze.CutBook`: pooled on white noise,
per red-noise bin on red), and the report gives

  * detection fraction before/after, overall and per f0 and duty bin, with the
    paired change (injections gained and lost);
  * the paired ratio of recovered S/N, after/before, per f0 and duty bin, over
    injections detected on both sides at any S/N (the change in sensitivity,
    free of threshold noise);

and a figure (``-o``) with the S/N ratio against f0 coloured by duty, and the
detection fraction before/after per f0 bin.
"""

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mc_analyze as MA  # noqa: E402

F0_EDGES = [0.1, 0.2, 0.3, 0.6, 1.0, 5.0, 20.0, 100.0, 1000.0]
DUTY_EDGES = [0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.50]
ARMS = ("coherent", "coh+tier")


def side(d, new, after):
    files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
    newf = set(glob.glob(os.path.join(d, new)))
    if not newf:
        raise SystemExit(f"{d}: no files match {new}")
    use = files if after else [f for f in files if f not in newf]
    recs = MA.load(use)
    rws = MA.rows(recs)
    MA.apply_weights(rws, "tpa")
    book = MA.CutBook(recs, "knee")
    thr = book.at(ARGS.fap)
    return recs, rws, thr


def keyed(rws):
    return {(r["index"], r["inj"]): r for r in rws}


def detected(r, m, t):
    v = r.get(m)
    if v is None or not np.isfinite(v):
        return False
    c = MA._tv([r], t)[0]
    return bool(np.isfinite(c) and v >= c)


def binlab(x, edges, fmt):
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= x < hi:
            return fmt % (lo, hi)
    return None


def analyse(d):
    _, pre, tpre = side(d, ARGS.new, after=False)
    recs, post, tpost = side(d, ARGS.new, after=True)
    kp, ka = keyed(pre), keyed(post)
    common = sorted(set(kp) & set(ka))
    red = any(r.get("rednoise") for r in recs)
    out = dict(name=os.path.basename(d.rstrip("/")), red=red, n=len(common),
               nreal=len({k[0] for k in common}), rows=[])
    for k in common:
        a, b = kp[k], ka[k]
        if "coherent" not in a or "coherent" not in b:
            continue
        row = dict(f0=b["f0"], ducy=b["ducy"], w=b["weight"], snr=b["snr"])
        for m in ARMS:
            row[m + "_pre"] = a.get(m, np.nan)
            row[m + "_post"] = b.get(m, np.nan)
            row[m + "_dpre"] = detected(a, m, tpre.get(m))
            row[m + "_dpost"] = detected(b, m, tpost.get(m))
        out["rows"].append(row)
    out["thr"] = {m: (tpre.get(m), tpost.get(m)) for m in ARMS}
    return out


def fmt_thr(t):
    if isinstance(t, MA.Cut):
        v = [x for x in t.cuts.values() if np.isfinite(x)]
        return "%.2f-%.2f" % (min(v), max(v)) if v else "--"
    return "%.2f" % t if t is not None else "--"


def table(res, key, edges, fmt, m="coherent"):
    rows = res["rows"]
    print(f"\n  by {key} ({m}):")
    print("    %-13s %6s %7s %7s %7s %6s %6s   %s" %
          (key, "n", "det_pre", "det_post", "delta", "gain", "lost", "S/N post/pre (median, mean; n both)"))
    for lo, hi in list(zip(edges[:-1], edges[1:])) + [(None, None)]:
        sel = [r for r in rows if lo is None or lo <= r[key] < hi]
        if not sel:
            continue
        w = np.array([r["w"] for r in sel])
        dp = np.array([r[m + "_dpre"] for r in sel])
        da = np.array([r[m + "_dpost"] for r in sel])
        gain = int(np.sum(da & ~dp))
        lost = int(np.sum(dp & ~da))
        pre = np.array([r[m + "_pre"] for r in sel])
        post = np.array([r[m + "_post"] for r in sel])
        both = np.isfinite(pre) & np.isfinite(post)
        ratio = post[both] / pre[both]
        lab = "all" if lo is None else fmt % (lo, hi)
        print("    %-13s %6d %6.1f%% %6.1f%% %+6.2f %6d %6d   %.4f, %.4f; %d" % (
            lab, len(sel), 100 * np.sum(w * dp) / w.sum(), 100 * np.sum(w * da) / w.sum(),
            100 * (np.sum(w * da) - np.sum(w * dp)) / w.sum(), gain, lost,
            np.median(ratio) if both.any() else np.nan,
            np.mean(ratio) if both.any() else np.nan, int(both.sum())))


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(2, len(results), figsize=(6.2 * len(results), 8.2),
                             squeeze=False)
    for j, res in enumerate(results):
        rows = res["rows"]
        f0 = np.array([r["f0"] for r in rows])
        du = np.array([r["ducy"] for r in rows])
        pre = np.array([r["coherent_pre"] for r in rows])
        post = np.array([r["coherent_post"] for r in rows])
        both = np.isfinite(pre) & np.isfinite(post)
        ax = axes[0, j]
        sc = ax.scatter(f0[both], (post / pre)[both], c=du[both], s=4, cmap="viridis",
                        norm=LogNorm(0.003, 0.5), alpha=0.7, lw=0)
        ax.axhline(1.0, color="0.4", lw=0.8)
        ax.axvspan(0.1, 0.6, color="0.92", zorder=0)
        ax.set_xscale("log")
        ax.set_ylim(0.8, 1.6)
        ax.set_xlabel("injected f0 (Hz)")
        ax.set_ylabel("recovered S/N, fixed / before")
        ax.set_title("%s noise: %d injections, %d realisations" %
                     ("red (whitened)" if res["red"] else "white", res["n"], res["nreal"]))
        fig.colorbar(sc, ax=ax, label="FWHM duty cycle")
        ax.text(0.115, 1.55, "below 6 x lofreq:\nnot all rungs ran", fontsize=8, va="top")
        # detection fraction per f0 bin
        ax = axes[1, j]
        mids, dpre, dpost = [], [], []
        for lo, hi in zip(F0_EDGES[:-1], F0_EDGES[1:]):
            sel = [r for r in rows if lo <= r["f0"] < hi]
            if not sel:
                continue
            w = np.array([r["w"] for r in sel])
            mids.append(np.sqrt(lo * hi))
            dpre.append(100 * np.sum(w * np.array([r["coherent_dpre"] for r in sel])) / w.sum())
            dpost.append(100 * np.sum(w * np.array([r["coherent_dpost"] for r in sel])) / w.sum())
        ax.plot(mids, dpre, "o-", color="#888888", label="before fix")
        ax.plot(mids, dpost, "s-", color="#2a6fbb", label="after fix")
        ax.axvspan(0.1, 0.6, color="0.92", zorder=0)
        ax.set_xscale("log")
        ax.set_xlabel("injected f0 (Hz)")
        ax.set_ylabel("detection fraction (%%, TPA-weighted, FAP %g)" % ARGS.fap)
        ax.set_ylim(0, 100)
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("wrote", path)


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--new", default="mcpatch_coherent_eiger_*.jsonl")
    ap.add_argument("--fap", type=float, default=0.1)
    ap.add_argument("-o", "--out", default=None, help="figure path stem (.png)")
    ARGS = ap.parse_args()
    results = []
    for d in ARGS.dirs:
        res = analyse(d)
        results.append(res)
        print(f"\n=== {res['name']}: {res['nreal']} realisations, {res['n']} injections "
              f"({'red' if res['red'] else 'white'}), FAP {ARGS.fap:g}")
        for m in ARMS:
            print("  threshold %-9s before %s  after %s" %
                  (m, fmt_thr(res["thr"][m][0]), fmt_thr(res["thr"][m][1])))
        for m in ARMS:
            table(res, "f0", F0_EDGES, "%g-%g Hz", m)
        table(res, "ducy", DUTY_EDGES, "%.2f-%.2f")
        # the fix's own target: slow AND broad
        slow = [r for r in res["rows"] if r["f0"] < 0.6]
        print("\n  f0 < 0.6 Hz only, by duty:")
        sub = dict(res, rows=slow)
        table(sub, "ducy", DUTY_EDGES, "%.2f-%.2f")
    if ARGS.out:
        plot(results, ARGS.out + ".png")


if __name__ == "__main__":
    main()
