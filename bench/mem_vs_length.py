#!/usr/bin/env python3
"""
mem_vs_length.py -- peak memory and run time against observation length, for
coherent_search and riptide's rseek on the SAME white-noise time series.

    mem_vs_length.py --workdir /scratch/memlen --log2n 22,23,...,29 \
        [--dt 60e-6, the MC's] [--arms prep,coherent,deep,rseek_C,rseek_B] -o memlen.jsonl

For each length N = 2^k it writes a white-noise `.dat`/`.inf`, makes the
normalised `_red.fft` the way the MC does (`realfft` then `rednoise`), runs each
arm single-threaded, ONE AT A TIME, then deletes the data.  Arms:

  prep      realfft + rednoise (what a coherent_search user must run first;
            rseek reads the `.dat` directly and needs neither)
  coherent  coherent_search at its defaults (0.1-125 Hz, nharms 60, maxdecim 6)
  deep      coherent_search --deep (nharms 120, maxdecim 12, hifreq 5)
  rseek_C   stock rseek, configuration C of the MC (20-120 bins below 120*dt,
            120-140 above; 1/750 s to 10 s)
  rseek_B   stock rseek, configuration B of the MC (four tiles to 1040 bins)
  rseek_A   stock rseek, configuration A of the MC (20-120 bins, 1.33 ms - 10 s;
            the shape of compare_riptide.py's `bench` preset)
  rseek_Cnr configuration C with riptide's running median OFF
            (mc/rseek_nodered.py), as the A4 real-data run used it
  rseek_long  one narrow long-period piece, 1-10 s at 120-140 bins: the FFA's
            cost per trial there carries log2(T/P), so it isolates that term

**What is measured.**  For every process: the kernel's exact peak resident set
(`ru_maxrss` from `wait4`, as `/usr/bin/time` reports), and, by sampling
`/proc/PID/status` every 50 ms, the peak of its ANONYMOUS and FILE-BACKED parts
separately.  The split matters for coherent_search, which memory-maps the
`.fft`: file-backed pages are page cache that the kernel shares between
processes and can reclaim, not memory the program allocated.  An arm that runs
several processes (rseek_C, rseek_B, prep) reports the max over them, since
they run in sequence.  Wall time is per arm, start-up included.

Peak memory is deterministic for a given N, so one run per length is enough;
the timings are single runs and are only indicative.
"""

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "mc"))
import mc_simulate as MS   # INF_TEMPLATE, RSEEK_B, rseek_c_config, RSEEK_A


def _status(pid):
    out = {}
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith(("RssAnon:", "RssFile:", "VmHWM:")):
                    k, v = line.split(":")
                    out[k] = int(v.split()[0])   # kB
    except (FileNotFoundError, ProcessLookupError):
        pass
    return out


def run_measured(cmd, cwd, env, log):
    """Run cmd; return (wall s, rc, peak RSS kB, peak anon kB, peak file kB)."""
    t0 = time.perf_counter()
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(cmd) + "\n").encode())
        fh.flush()
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
        anon = filep = 0
        while True:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            s = _status(p.pid)
            anon = max(anon, s.get("RssAnon", 0))
            filep = max(filep, s.get("RssFile", 0))
            time.sleep(0.05)
    rc = os.waitstatus_to_exitcode(status)
    return time.perf_counter() - t0, rc, ru.ru_maxrss, anon, filep


def write_series(stem, N, dt, seed):
    rng = np.random.default_rng(seed)
    with open(stem + ".dat", "wb") as fh:
        left = N
        while left:
            n = min(left, 1 << 24)
            rng.standard_normal(n, dtype=np.float32).tofile(fh)
            left -= n
    with open(stem + ".inf", "w") as fh:
        fh.write(MS.INF_TEMPLATE.format(stem=os.path.basename(stem), N=N, dt=dt))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--log2n", default="22,23,24,25,26,27,28,29")
    ap.add_argument("--dt", type=float, default=60e-6)
    ap.add_argument("--arms", default="prep,coherent,deep,rseek_C,rseek_B")
    ap.add_argument("--pixi", default="/data1/environments/pixiPSR/.pixi/envs/default/bin",
                    help="directory holding realfft, rednoise and rseek")
    ap.add_argument("--julia", default=shutil.which("julia") or "julia")
    ap.add_argument("--repo", default=REPO, help="CoherentSearch.jl checkout to run")
    ap.add_argument("--threshold", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    arms = a.arms.split(",")
    os.makedirs(a.workdir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", JULIA_NUM_THREADS="1")
    env["LD_LIBRARY_PATH"] = ":".join(
        x for x in (os.path.join(a.pixi, "..", "lib64"), "/usr/local/lib",
                    env.get("LD_LIBRARY_PATH", "")) if x)
    tool = lambda n: os.path.join(a.pixi, n)
    git = subprocess.run(["git", "-C", a.repo, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    host = os.uname().nodename
    coh = [a.julia, f"--project={a.repo}", "-t1",
           os.path.join(a.repo, "bin", "coherent_search.jl"),
           "--threshold", str(a.threshold), "--noprogress"]

    def rseek_cmds(cfgs, inf, nodered=False):
        exe = ([sys.executable, os.path.join(REPO, "mc", "rseek_nodered.py")] if nodered
               else [tool("rseek")])
        return [exe + ["--Pmin", repr(c["Pmin"]), "--Pmax", repr(c["Pmax"]),
                 "--bmin", str(c["bmin"]), "--bmax", str(c["bmax"]), "--smin", "6.0",
                 "-f", "presto", inf] for c in cfgs]

    for k in [int(x) for x in a.log2n.split(",")]:
        N = 1 << k
        T = N * a.dt
        base = f"memlen_2e{k}_DM00.00"
        stem = os.path.join(a.workdir, base)
        log = stem + ".log"
        t0 = time.perf_counter()
        write_series(stem, N, a.dt, a.seed + k)
        tgen = time.perf_counter() - t0
        rec = dict(host=host, commit=git, log2n=k, N=N, dt=a.dt, T=T, t_generate=tgen,
                   dat_bytes=os.path.getsize(stem + ".dat"), arms={})
        steps = {
            "prep": [[tool("realfft"), base + ".dat"], [tool("rednoise"), base + ".fft"]],
            "coherent": [coh + ["-o", base + ".cohout", base + "_red.fft"]],
            "deep": [coh + ["--deep", base + "_red.fft"]],
            "rseek_C": rseek_cmds(MS.rseek_c_config(a.dt), base + ".inf"),
            "rseek_B": rseek_cmds(MS.RSEEK_B, base + ".inf"),
            "rseek_A": rseek_cmds([MS.RSEEK_A], base + ".inf"),
            "rseek_Cnr": rseek_cmds(MS.rseek_c_config(a.dt), base + ".inf", nodered=True),
            "rseek_long": rseek_cmds([dict(Pmin=1.0, Pmax=10.0, bmin=120, bmax=140)],
                                     base + ".inf"),
        }
        # prep is a prerequisite of the coherent arms even when not reported
        order = ["prep"] + [x for x in arms if x != "prep"]
        for arm in order:
            res = dict(wall=0.0, walls=[], rc=[], maxrss_kb=0, anon_kb=0, file_kb=0, nproc=0)
            for cmd in steps[arm]:
                w, rc, rss, an, fi = run_measured(cmd, a.workdir, env, log)
                res["wall"] += w
                res["walls"].append(w)
                res["rc"].append(rc)
                res["maxrss_kb"] = max(res["maxrss_kb"], rss)
                res["anon_kb"] = max(res["anon_kb"], an)
                res["file_kb"] = max(res["file_kb"], fi)
                res["nproc"] += 1
            if arm == "prep":
                if not os.path.isfile(stem + "_red.inf"):
                    shutil.copyfile(stem + ".inf", stem + "_red.inf")
                os.remove(stem + ".fft")
                rec["fft_bytes"] = os.path.getsize(stem + "_red.fft")
                if "prep" not in arms:
                    continue
            rec["arms"][arm] = res
            ok = all(r == 0 for r in res["rc"])
            print(f"2^{k} (T={T:7.0f} s) {arm:>9}: {res['wall']:8.1f} s  peak RSS "
                  f"{res['maxrss_kb'] / 1048576:7.2f} GB  anon {res['anon_kb'] / 1048576:7.2f} GB"
                  f"  file {res['file_kb'] / 1048576:6.2f} GB{'' if ok else '  FAILED rc=' + str(res['rc'])}",
                  flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        for f in os.listdir(a.workdir):
            if f.startswith(base) and not f.endswith(".log"):
                os.remove(os.path.join(a.workdir, f))
    return 0


if __name__ == "__main__":
    sys.exit(main())
