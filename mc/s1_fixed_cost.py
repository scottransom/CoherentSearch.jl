#!/usr/bin/env python3
"""
s1_fixed_cost.py -- split each S1 arm's wall clock into fixed cost and search.

    s1_fixed_cost.py --workdir DIR [--reps 5] [--presto-bin PIXI/bin]

The S1 records time every arm as a whole process: Julia's boot, the precompiled
code load and FFTW planning for `coherent_search`; Python's start-up and the
riptide import for `rseek`.  At ~1 s against 1.3 s for the default coherent arm
that is most of what the records hold.  This script generates ONE S1
realisation (white noise, `mc_s1.py --keep`) and times every arm, one process at
a time, over

  * the FULL S1 band, exactly the command `mc_s1.py` runs, and
  * a NEAR-EMPTY band (`--hifreq lofreq*1.002` for us, `--Pmax Pmin*1.002` for
    rseek) -- the same process, the same plans and the same file read, with
    essentially no searching.  This is `compare/compare_riptide.py`'s method.

Full and near-empty runs are interleaved, so drift hits both.  Compute is the
median difference.  rseek also logs its own per-stage DEBUG timings, which are
summed as a cross-check on its compute.

Run it on an IDLE host: it is a timing measurement.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mc_s1 as S


def run(cmd, cwd=None):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-2000:]}")
    return dt, p.stderr


def rseek_stages(stderr):
    return sum(float(m.group(1)) / 1000.0
               for m in re.finditer(r"'\w+' runtime: ([\d.]+) ms", stderr))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--index", type=int, default=1)
    ap.add_argument("--presto-bin", default=None)
    ap.add_argument("--julia", default="julia")
    ap.add_argument("--riptide-stock", default="/data1/mc/s1/riptide_stock")
    ap.add_argument("--riptide-fix", default="/data1/mc/s1/riptide_fix")
    ap.add_argument("-o", "--out", default=None, help="JSON results file")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)

    # One S1 realisation, kept on disk.  Only the cheapest arm runs here; the
    # point is the files (.dat/.inf for rseek, _red.fft for us).
    stems = [f[:-4] for f in glob.glob(os.path.join(a.workdir, "mcs1_*", f"s1{a.index:07d}_DM00.00.dat"))]
    if not stems:
        cmd = [sys.executable, os.path.join(HERE, "mc_s1.py"), "--outdir", a.workdir,
               "--nreal", "1", "--start", str(a.index), "--keep", "--workdir", a.workdir,
               "--arms", "coherent", "--coh-arms", "coherent", "--julia", a.julia]
        if a.presto_bin:
            cmd += ["--presto-bin", a.presto_bin]
        run(cmd)
        stems = [f[:-4] for f in glob.glob(os.path.join(a.workdir, "mcs1_*", f"s1{a.index:07d}_DM00.00.dat"))]
    stem = stems[0]
    wd, base = os.path.dirname(stem), os.path.basename(stem)
    lo, hi = 1.0 / S.PMAX, 1.0 / S.PMIN

    def coh(name, hifreq):
        c = S.COH_S1[name]
        return [a.julia, f"--project={REPO}", "-t1",
                os.path.join(REPO, "bin", "coherent_search.jl"),
                "--threshold", "5.0", "--noprogress",
                "--lofreq", repr(lo), "--hifreq", repr(hifreq),
                "--nharms", str(c["nharms"]), "--maxdecim", str(c["maxdecim"]),
                "--ncands", "4000", "-o", os.path.join(wd, f"t_{name}.cohout"),
                stem + "_red.fft"]

    def rs(site, cfg, pmax):
        return [sys.executable, os.path.join(HERE, "rseek_nodered.py"),
                "--riptide-site", site, "--Pmin", repr(S.PMIN), "--Pmax", repr(pmax),
                "--bmin", str(cfg["bmin"]), "--bmax", str(cfg["bmax"]),
                "--smin", "5.0", "-f", "presto", base + ".inf"]

    arms = {}
    for name in S.COH_S1:
        arms[name] = (coh(name, hi), coh(name, lo * 1.002), None)
    for cname, cfg in S.RSEEK_S1.items():
        for suf, site in (("", a.riptide_stock), ("fix", a.riptide_fix)):
            arms[f"rseek_{cname}{suf}"] = (rs(site, cfg, S.PMAX),
                                           rs(site, cfg, S.PMIN * 1.002), True)

    res = {}
    host = os.uname().nodename
    print(f"host {host}, load {os.getloadavg()}, {a.reps} reps, file {stem}", flush=True)
    for name, (full, fixed, is_rs) in arms.items():
        run(full, cwd=wd)                      # warm-up: page cache, compile cache
        tf, tx, st = [], [], []
        for _ in range(a.reps):
            t, err = run(full, cwd=wd)
            tf.append(t)
            if is_rs:
                st.append(rseek_stages(err))
            t, _ = run(fixed, cwd=wd)
            tx.append(t)
        r = dict(full=tf, fixed=tx, full_med=float(np.median(tf)),
                 fixed_med=float(np.median(tx)),
                 compute=float(np.median(np.array(tf) - np.array(tx))))
        if st and any(st):
            r["stages_med"] = float(np.median(st))
        res[name] = r
        print(f"  {name:14s} full {r['full_med']:7.2f}  fixed {r['fixed_med']:6.2f}  "
              f"compute {r['compute']:7.2f}"
              + (f"  (rseek's own stages {r['stages_med']:.2f})" if "stages_med" in r else ""),
              flush=True)
    out = a.out or os.path.join(a.workdir, f"s1_fixed_cost_{host}.json")
    with open(out, "w") as fh:
        json.dump(dict(host=host, load=os.getloadavg(), reps=a.reps, stem=stem,
                       t=time.time(), arms=res), fh, indent=1)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
