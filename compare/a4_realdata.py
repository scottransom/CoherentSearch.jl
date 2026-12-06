#!/usr/bin/env python3
"""
a4_realdata.py -- referee A4: real-data candidate rates against threshold,
coherent_search against rseek on the SAME zapped, whitened data.

    a4_realdata.py A4DIR --psrs ngc6624_psrs.csv [--psrs-in A4DIR/psrs_in]

A4DIR holds, per DM, `<stem>.cohout` (ours, default search, threshold 5) and
`<stem>_rseekC_{lo,hi}.txt` (rseek configuration C on `realfft -inv` of the same
zapped `_red.fft`, riptide's running median off), plus `<stem>_red.inf`.  It is
what `a4_one.sh` (in A4DIR) writes.

What it reports:

  1. Candidates per DM trial above each threshold, for each code, split into
     members of a KNOWN pulsar's harmonic family and everything else.  The
     "everything else" column is what a survey would have to inspect.
  2. With --psrs-in (the single DM with the bright pulsars left in): for every
     catalogued pulsar, each code's strongest family member and how many
     family members it reported -- i.e. how much a bright pulsar contaminates
     the list with harmonically related candidates.
  3. How many DISTINCT non-pulsar frequencies the "everything else" candidates
     come from across the DM range (clustered within `--cluster-bins`), and how
     many DMs each spans.  Neighbouring DMs share most of their noise, so
     persistence across DM is NOT by itself evidence of a real signal.

**Matching a catalogue pulsar.**  A candidate is in pulsar P's family if its
frequency is within `tol` of (n/m) f_P for n <= --nmax (128), m <= --mmax (8).
Bright slow pulsars with narrow pulses put candidates at n = 17-71 (NGC 6624 B
and C), past the search's own --numharm 16 collapse, so nmax must be large.
`tol` is the larger of `--tol-bins` (3: bright pulsars' harmonic candidates sit
up to ~1.5 bins off the exact multiple) and the uncertainty of the catalogue
frequency; a 7th CSV column gives an exact frequency (e.g. from the .birds file)
(the table prints P0 to as few as 3 significant figures: H at 5.13 ms is
uncertain by ~5,000 Fourier bins at T = 26,459 s), plus, for binaries, the
orbital Doppler half-range (2 pi x / Pb)(1 + e) f T.  Those windows are wide, so
the chance that an unrelated candidate falls in one is printed alongside.
"""

import argparse
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mc"))
import mc_simulate as MS


def read_T(inf):
    N = dt = None
    for line in open(inf):
        if "Number of bins in the time series" in line:
            N = int(line.split("=")[1])
        elif "Width of each time series bin" in line:
            dt = float(line.split("=")[1])
    return N * dt


def read_psrs(path):
    out = []
    for row in csv.reader(l for l in open(path) if not l.startswith("#")):
        name, p0, dm, pb, x, note, fex = (row + [""] * 7)[:7]
        p0s = p0.strip()
        if fex.strip():
            # exact (e.g. a .birds frequency): only the matching tolerance applies
            f, df_rel = float(fex), 0.0
        else:
            # Uncertainty of the printed period: half a unit in its last digit.
            dec = len(p0s.split(".")[1]) if "." in p0s else 0
            f, df_rel = 1e3 / float(p0s), 0.5 * 10.0 ** (-dec) / float(p0s)
        e = 0.0
        m = re.search(r"e=([\d.]+)", note)
        if m:
            e = float(m.group(1))
        out.append(dict(name=name, f=f, df_rel=df_rel, exact=bool(fex.strip()),
                        dm=float(dm), pb=float(pb) if pb else None,
                        x=float(x) if x else None, e=e))
    return out


def _beta(p):
    if p["pb"] and p["x"]:
        return 2 * math.pi * p["x"] / (p["pb"] * 86400.0) * (1 + p["e"])
    return 0.0


def _limits(p, args):
    """A catalogue period printed to 3-6 figures gives windows of 10^2-10^4 bins,
    which at n up to 128 would label most of the spectrum: such pulsars get
    n <= 16, m <= 4.  Only pulsars with an exact frequency get the full range."""
    return (args.nmax, args.mmax) if p["exact"] else (min(16, args.nmax), min(4, args.mmax))


def family(c_f, psrs, T, args):
    """(name, 'n/m', offset in bins, offset/tol) of the best family match, or None.
    For each m only the nearest n = round(m f / f_P) can match, so this is O(m)."""
    best = None
    for p in psrs:
        beta = _beta(p)
        nmax, mmax = _limits(p, args)
        for m in range(1, mmax + 1):
            n = round(m * c_f / p["f"])
            if not 1 <= n <= nmax or math.gcd(n, m) != 1:
                continue
            f = p["f"] * n / m
            tol = max(args.tol_bins, f * T * (p["df_rel"] + beta))
            off = (c_f - f) * T
            if abs(off) <= tol and (best is None or abs(off) / tol < best[3]):
                best = (p["name"], f"{n}/{m}" if m > 1 else str(n), off, abs(off) / tol)
    return best


def window_fraction(psrs, T, args, fmin, fmax):
    """Fraction of [fmin, fmax] covered by the union of all family windows:
    the chance an unrelated candidate is labelled a pulsar."""
    iv = []
    for p in psrs:
        beta = _beta(p)
        nmax, mmax = _limits(p, args)
        for m in range(1, mmax + 1):
            for n in range(1, nmax + 1):
                if math.gcd(n, m) != 1:
                    continue
                f = p["f"] * n / m
                if not fmin <= f <= fmax:
                    continue
                tol = max(args.tol_bins, f * T * (p["df_rel"] + beta)) / T
                iv.append((f - tol, f + tol))
    iv.sort()
    cov, cur = 0.0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur:
                cov += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        cov += cur[1] - cur[0]
    return cov / (fmax - fmin)


def load_dm(d, stem):
    T = read_T(os.path.join(d, stem + "_red.inf"))
    ours = MS.parse_cohout(os.path.join(d, stem + ".cohout"))
    rs = []
    for part in ("lo", "hi"):
        p = os.path.join(d, f"{stem}_rseekC_{part}.txt")
        if os.path.isfile(p):
            rs += MS.parse_rseek(open(p).read())
    return T, {"coherent": ours, "rseek_C": rs}


def stems_in(d):
    return sorted(os.path.basename(p)[:-len(".cohout")]
                  for p in glob.glob(os.path.join(d, "*.cohout"))
                  if os.path.isfile(p[:-len(".cohout")] + "_rseekC_hi.txt"))


def dm_of(stem):
    return float(stem.split("_DM")[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a4dir")
    ap.add_argument("--psrs", required=True)
    ap.add_argument("--psrs-in", default=None)
    ap.add_argument("--nmax", type=int, default=128)
    ap.add_argument("--mmax", type=int, default=8)
    ap.add_argument("--tol-bins", type=float, default=3.0)
    ap.add_argument("--cluster-bins", type=float, default=1.0)
    ap.add_argument("--thresholds", default="5,5.5,6,6.5,7,7.5,8,9,10,12,15")
    args = ap.parse_args()
    thr = [float(x) for x in args.thresholds.split(",")]
    psrs = read_psrs(args.psrs)
    codes = ("coherent", "rseek_C")

    stems = stems_in(args.a4dir)
    if not stems:
        raise SystemExit("no finished DMs (need .cohout and _rseekC_hi.txt)")
    print(f"{len(stems)} DM trials finished: DM {dm_of(stems[0]):.2f}-{dm_of(stems[-1]):.2f}")
    T = None
    per = {c: defaultdict(list) for c in codes}       # code -> thr -> [(npsr, nother)]
    others = {c: [] for c in codes}                   # (freq, stat, dm)
    fmax_seen = 0.0
    for s in stems:
        T, cands = load_dm(args.a4dir, s)
        for c in codes:
            lab = [(x, family(x.freq, psrs, T, args)) for x in cands[c]]
            fmax_seen = max([fmax_seen] + [x.freq for x in cands[c]])
            for t in thr:
                sel = [(x, f) for x, f in lab if x.stat >= t]
                per[c][t].append((sum(1 for _, f in sel if f), sum(1 for _, f in sel if not f)))
            others[c] += [(x.freq, x.stat, dm_of(s)) for x, f in lab if not f]
    wf = window_fraction(psrs, T, args, 1.0 / 10.0, 750.0)
    print(f"T = {T:.1f} s; pulsar-family windows (n <= {args.nmax}, m <= {args.mmax}) cover "
          f"{100 * wf:.2f}% of 0.1-750 Hz, i.e. the chance an unrelated candidate is "
          "labelled a pulsar")

    print("\n--- candidates per DM trial above threshold: median [min-max] "
          "(pulsar family / everything else) ---")
    print(f"{'S/N >=':>7} " + " ".join(f"{c + ' psr':>16} {c + ' other':>20}" for c in codes))
    for t in thr:
        cells = []
        for c in codes:
            v = np.array(per[c][t])
            cells.append(f"{np.median(v[:, 0]):>9.1f} [{v[:, 0].min()}-{v[:, 0].max()}]"
                         .rjust(16))
            cells.append(f"{np.median(v[:, 1]):>9.1f} [{v[:, 1].min()}-{v[:, 1].max()}]"
                         .rjust(20))
        print(f"{t:>7g} " + " ".join(cells))
    print("  (ours collapses harmonics and duplicates; rseek reports every family member\n"
          "   and every width separately, clustered only within 0.2/T in frequency)")

    print(f"\n--- distinct non-pulsar frequencies across all {len(stems)} DMs "
          f"(clustered within {args.cluster_bins:g} bins) ---")
    print(f"{'S/N >=':>7} " + " ".join(f"{c + ' signals':>18} {'(>=5 DMs)':>10}" for c in codes))
    for t in thr:
        cells = []
        for c in codes:
            fs = sorted((f, dm) for f, s, dm in others[c] if s >= t)
            groups, cur = [], []
            for f, dm in fs:
                if cur and (f - cur[-1][0]) * T > args.cluster_bins:
                    groups.append(cur)
                    cur = []
                cur.append((f, dm))
            if cur:
                groups.append(cur)
            wide = sum(1 for g in groups if len({dm for _, dm in g}) >= 5)
            cells.append(f"{len(groups):>18d} {wide:>10d}")
        print(f"{t:>7g} " + " ".join(cells))

    if args.psrs_in:
        st = stems_in(args.psrs_in)
        if not st:
            print("\n(--psrs-in: no finished DM yet)")
            return 0
        s = st[0]
        T1, cands = load_dm(args.psrs_in, s)
        print(f"\n--- {s}, bright pulsars A-D LEFT IN: each catalogued pulsar's family ---")
        print(f"{'pulsar':>13} {'f (Hz)':>10} " +
              " ".join(f"{c + ' best (ratio, S/N)':>28} {'#fam>=6':>8}" for c in codes))
        for p in psrs:
            cells = []
            for c in codes:
                fam = []
                for x in cands[c]:
                    m = family(x.freq, [p], T1, args)
                    if m:
                        fam.append((x.stat, m[1], x.freq))
                fam.sort(reverse=True)
                b = (f"{fam[0][1]:>5} {fam[0][0]:7.2f}" if fam else "--")
                cells.append(f"{b:>28} {sum(1 for f in fam if f[0] >= 6):>8d}")
            print(f"{p['name']:>13} {p['f']:>10.4f} " + " ".join(cells))
        # compare with the zapped run at the same DM
        z = os.path.join(args.a4dir, s + ".cohout")
        if os.path.isfile(z):
            _, zc = load_dm(args.a4dir, s)
            print("\n  same DM, total candidates >= 6 / >= 8, pulsars left in vs zapped:")
            for c in codes:
                a = [x.stat for x in cands[c]]
                b = [x.stat for x in zc[c]]
                print(f"  {c:>10}: in {sum(v >= 6 for v in a)} / {sum(v >= 8 for v in a)}"
                      f"   zapped {sum(v >= 6 for v in b)} / {sum(v >= 8 for v in b)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
