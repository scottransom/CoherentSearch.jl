#!/usr/bin/env python3
"""
mc_s1.py -- referee test S1: narrow duty cycles at low turn counts (2026-12).

The referee asked for the comparison with riptide to be pushed to 5-100 s
periods.  The search depends only on the number of turns in the data
(N = T/P, which is also the Fourier bin of the fundamental), the duty cycle,
and the number of samples across the pulse, so a slow pulsar in a long
observation is the same problem as a faster one in a shorter observation.  This
driver uses one concrete instance of that problem, in physical units that cover
the referee's range directly:

    2^22 samples at 500 us (T = 2097 s), P log-uniform in 2-200 s
    (10.5-1049 turns), FWHM duty log-uniform in 0.1-5%.

The narrowest, fastest pulse (0.1% at 2 s) still spans 4 samples, which keeps
the data's Nyquist frequency about twice the 1/duty harmonic, so the sampling
never limits a search.  Results are meant to be read against turns and duty,
which carry over to any T.

**Duty floor 0.1%, not lower.**  LPT duty cycles (Rea, Hurley-Walker & Caleb
2026, arXiv:2601.10393, Table 2) are mostly 0.5-15%, and their sub-0.1% values
are lower bounds from single narrow pulses.  The TPA width relation,
extrapolated, puts the -2 sigma tail of 100 s pulsars near 0.1%.

Arms (every one on the same data, each with its own false-alarm tail):

    coherent         60 harmonics, maxdecim 6   (120-bin deepest fold; the default depth)
    coherent_deep    120 / 12                   (240 bins; the paper's --deep depth)
    coherent_h240    240 / 12                   (480 bins)        } pilot decides
    coherent_h480    480 / 24                   (960 bins, ~0.1%) } which to keep
    rseek_C,  rseek_Cfix   riptide 120-140 bins, P 2-200 s, stock and PATCHED
    rseek_B,  rseek_Bfix   riptide 960-1040 bins, P 2-200 s, stock and PATCHED
    prepfold         at the known period, 1024 bins, the ceiling

Every coherent arm searches from lofreq = 1/Pmax (10.5 turns, above the 8-turn
interpolation floor) to hifreq = 1/Pmin.  Its decimated folds also report
fundamentals up to maxdecim x hifreq; candidates outside [1/Pmax, 1/Pmin] are
DROPPED for every code before scoring, so all codes are scored over the same
band.  (Our arms still pay for the extra trials in their run times, which is the
conservative way round.)

riptide runs through `rseek_nodered.py`, i.e. with its running median OFF.  Its
default 4 s window would subtract broad pulses at these periods, so this is the
configuration its authors would choose for long periods.  Both builds are
imported from explicit site directories (`--riptide-stock`, `--riptide-fix`),
built from the same riptide commit (86aea2d), so the two arms differ only by the
patch (riptide issue #14).

**Scoring is tighter than the main MC's**, because at 10-100 turns the main
MC's 3-bin window is a 3-30% window in frequency.  A candidate is matched to an
injection if it lies within `--tol-bins` (default 0.5) Fourier bins of n/m times
its frequency with n, m <= 4 (not 8).  That also keeps the fraction of the band
"claimed" by injections, and so hidden from the false-alarm count, to a few per
cent.  Injections in one realisation are drawn at least 4 x tol apart at every
such ratio, and never related under our own harmonic-removal rule (see
`coh_related`).  That rule rejects about a third of the draws at these turn
counts, which is why the default is 2 injections per realisation rather than
the main MC's 6 (6 would reject 81% of draws and skew the population towards
high turn counts).

Phase 2 (red noise) is `--rednoise-knee LO HI`: the coherent arms search the
`rednoise`-whitened FFT as always, and the rseek arms search the same whitened
time series (`realfft -inv`), exactly as `rseek_W` does in the main MC.

Records are one JSON line per realisation, in the main MC's format, so
`mc_analyze.load`/`rows` read them.  Each injection also carries `turns`.
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc_profiles as MP
import mc_simulate as MS

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

NSAMP, DT = 1 << 22, 500e-6
PMIN, PMAX = 2.0, 200.0
DUCY = (1.0e-3, 5.0e-2)
NPH = 1 << 15          # 0.1% duty is 33 phase points (8 at the main MC's 2^13)
NMAX_HARM = 4

COH_S1 = {
    "coherent":      dict(nharms=60,  maxdecim=6),
    "coherent_deep": dict(nharms=120, maxdecim=12),
    "coherent_h240": dict(nharms=240, maxdecim=12),
    "coherent_h480": dict(nharms=480, maxdecim=24),
}
RSEEK_S1 = {"C": dict(bmin=120, bmax=140), "B": dict(bmin=960, bmax=1040)}
GROUPS = ("prepfold", "coherent", "rseek", "rseekfix")
# Referee test S3 (`--fa-turns`): false-alarm tails split by the candidate's turn
# count f*T, so an injection-free run measures false-alarm DENSITY against r.
# The low-r question is `rednoise`'s normalisation, whose blocks are smallest at
# the lowest bins, and with it the analytic sigma; `check_normalisation` samples
# bins 10000-19999 and says nothing about r < 1000.
TURN_EDGES = (10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1050.0)


# `MS.score` looks `harmonic_label` up in its module at call time, so this one
# rebinding applies the n, m <= 4 rule to all scoring done here.
if not hasattr(MS.harmonic_label, "__wrapped__"):
    _orig = MS.harmonic_label

    def _h4(fc, f0, T, tol_bins, nmax=NMAX_HARM):
        return _orig(fc, f0, T, tol_bins, nmax=min(nmax, NMAX_HARM))
    _h4.__wrapped__ = _orig
    MS.harmonic_label = _h4


def coh_related(f1, f2, T, numharm=16, tol=0.5):
    """`CoherentSearch`'s own harmonic-family rule (`_harmonically_related` in
    src/search.jl since c49f3c9: n, m <= min(16, floor(sqrt(r_lo))), 0.25 bins),
    at twice its tolerance.

    Two independent injections related this way would be reduced to one by our
    harmonic removal, so -- as the main MC already does with its own rule --
    such pairs are not injected together.  This keeps the MC's multiple
    injections from manufacturing losses.  It does NOT hide the case that
    matters in real data, a pulsar removed as a "harmonic" of a stronger noise
    candidate: that still happens, and is scored.  (Before c49f3c9 the rule
    matched 36% of random pairs at 100 turns and this filter forced 2 injections
    per realisation; it now matches ~3-6%.)
    """
    lo, hi = sorted((f1 * T, f2 * T))
    N = max(1, min(numharm, math.isqrt(int(lo))))
    for m in range(1, N + 1):
        n = round(m * hi / lo)
        if 1 <= n <= N and abs(m * hi - n * lo) <= tol * m:
            return True
    return False


def draw_pulsar(rng, pop, dt, min_fwhm_samples):
    for _ in range(10000):
        P = float(10.0 ** rng.uniform(math.log10(PMIN), math.log10(PMAX)))
        ducy = float(10.0 ** rng.uniform(math.log10(DUCY[0]), math.log10(DUCY[1])))
        if ducy * P < min_fwhm_samples * dt:
            continue
        return dict(period=P, ducy=ducy, w10_w50=pop._ratio(rng), msp=False,
                    weight=1.0)
    raise RuntimeError("draw failed")


def in_band(cands):
    lo, hi = (1.0 / PMAX) * (1 - 1e-6), (1.0 / PMIN) * (1 + 1e-6)
    return [c for c in cands if lo <= c.freq <= hi]


def realisation(idx, args, pop, tools, seedseq):
    rng = np.random.default_rng(seedseq)
    N, dt = args.nsamp, args.dt
    T = N * dt
    empty = MS.one_in(idx, args.noise_every)
    ninj = 0 if empty else args.injections

    red = None
    if args.rednoise_knee:
        rng_red = MS.rng_for_rednoise(seedseq)
        red = MS.draw_rednoise(rng_red, N, dt, tuple(args.rednoise_knee),
                               tuple(MS.RED_ALPHA), MS.RED_SIGMA_CAP)

    rec = dict(index=idx, host=os.uname().nodename, t_start=time.time(), run="s1",
               N=N, dt=dt, T=T, empty=empty, injections=[], timing={}, results={},
               rednoise=red,
               config=dict(s1=True, Pmin=PMIN, Pmax=PMAX, ducy=list(DUCY),
                           coh={k: COH_S1[k] for k in args.coh_arms},
                           rseek=RSEEK_S1, tol_bins=args.tol_bins,
                           nmax_harm=NMAX_HARM, threshold=args.threshold,
                           rseek_smin=args.rseek_smin, fa_bands=list(MS.FA_BAND_EDGES),
                           fa_top=args.fa_top, ncands=args.ncands,
                           arms=sorted(args.armset), hits_per_inj=args.hits_per_inj,
                           reporting_floor=args.threshold, nph=NPH,
                           riptide_stock=args.riptide_stock,
                           riptide_fix=args.riptide_fix, fa_turns=args.fa_turns,
                           turn_edges=list(TURN_EDGES),
                           rednoise=(list(args.rednoise_knee) if args.rednoise_knee
                                     else 0.0)))

    null_draws = []
    if empty:
        while len(null_draws) < args.injections:
            d = draw_pulsar(rng, pop, dt, args.min_fwhm_samples)
            d["f0"] = 1.0 / d["period"]
            null_draws.append(d)

    draws, redraws = [], 0
    while len(draws) < ninj:
        d = draw_pulsar(rng, pop, dt, args.min_fwhm_samples)
        f0 = 1.0 / d["period"]
        if any(MS.harmonic_label(f0, e["f0"], T, 4 * args.tol_bins) or
               coh_related(f0, e["f0"], T) for e in draws):
            redraws += 1
            continue
        d["f0"] = f0
        d["turns"] = f0 * T
        d["snr"] = float(rng.uniform(*args.snr_range))
        d["phase0"] = float(rng.random())
        draws.append(d)
    rec["redraws"] = redraws

    t0 = time.perf_counter()
    x = rng.normal(size=N)
    if red is not None:
        red["sigma_got"] = MS.add_rednoise(x, dt, red["fknee"], red["alpha"], rng_red)
    for d in draws:
        prof, info = MP.make_profile(d["ducy"], d["w10_w50"], nph=NPH)
        MP.inject(x, dt, d["period"], d["phase0"], prof, d["snr"])
        d["profile"] = dict(tau=info["tau"], ped=info["ped"], ratio_got=info["ratio"],
                            ducy_got=info["ducy"], exact=info["exact"])
        rec["injections"].append(d)
    stem = os.path.join(args.workdir, f"s1{idx:07d}_DM00.00")
    x.astype(np.float32).tofile(stem + ".dat")
    with open(stem + ".inf", "w") as fh:
        fh.write(MS.INF_TEMPLATE.format(stem=os.path.basename(stem), N=N, dt=dt))
    rec["timing"]["generate"] = time.perf_counter() - t0
    try:
        search_all(rec, draws, null_draws, stem, args, tools, T)
    finally:
        if not args.keep:
            for f in glob.glob(stem + "*"):
                try:
                    os.remove(f)
                except OSError:
                    pass
    rec["t_end"] = time.time()
    return rec


def fa_by_turns(fa, T, cap):
    """Per `TURN_EDGES` band: count and the top `cap` statistics of the false
    alarms whose turn count f*T falls in it (`fa_summary`'s form)."""
    out = {}
    for lo, hi in zip(TURN_EDGES[:-1], TURN_EDGES[1:]):
        v = sorted((c.stat for c in fa if lo <= c.freq * T < hi), reverse=True)
        out[f"{lo:g}-{hi:g}"] = dict(n=len(v), top=[round(x, 3) for x in v[:cap]],
                                     truncated=len(v) > cap)
    return out


def _record(rec, name, cands, inj, T, args, t, ok, extra=None):
    cands = in_band(cands)
    hits, fa = MS.score(cands, inj, T, args.tol_bins, keep=args.hits_per_inj)
    rec["timing"][name] = t
    rec["results"][name] = dict(hits=hits, false=MS.fa_summary(fa, args.fa_top),
                                ncand=len(cands), ok=ok, **(extra or {}))
    if args.fa_turns:
        rec["results"][name]["false_turns"] = fa_by_turns(fa, T, args.fa_turns)


def search_all(rec, draws, null_draws, stem, args, tools, T):
    inj = [dict(f0=d["f0"]) for d in draws]
    wd, base = os.path.dirname(stem), os.path.basename(stem)

    t, _, _, rc = MS.run([tools["realfft"], base + ".dat"], cwd=wd)
    rec["timing"]["realfft"] = t
    t, _, _, rc = MS.run([tools["rednoise"], base + ".fft"], cwd=wd)
    rec["timing"]["rednoise"] = t
    if not os.path.isfile(stem + "_red.inf") and os.path.isfile(stem + ".inf"):
        shutil.copyfile(stem + ".inf", stem + "_red.inf")

    # --- prepfold at the known period: the ceiling ---------------------------
    if "prepfold" in args.armset:
        pf, t_pf = [], 0.0
        for i, d in enumerate(draws if draws else null_draws):
            o = f"{stem}_pf{i}"
            cmd = [tools["prepfold"], "-f", repr(d["f0"]), "-nosearch", "-fine",
                   "-noxwin", "-nopdsearch", "-n", str(args.prepfold_bins),
                   "-o", os.path.basename(o), base + ".dat"]
            dtm, _, _, rc = MS.run(cmd, cwd=wd)
            t_pf += dtm
            best = glob.glob(o + "*.bestprof")
            if rc != 0 or not best:
                pf.append(None)
                continue
            sig, prof = MS.read_bestprof(best[0])
            pf.append(MS.score_bestprof(sig, prof, d["f0"], args))
        rec["timing"]["prepfold"] = t_pf
        rec["results"]["prepfold_null" if not draws else "prepfold"] = pf

    # --- rseek, stock and patched, running median off -------------------------
    # White noise: the raw series (riptide normalises it).  Red noise: the
    # series whitened by `rednoise`, as `rseek_W` in the main MC.
    inf = base + ".inf"
    t_inv, rc_inv = 0.0, 0
    if args.rednoise_knee and ({"rseek", "rseekfix"} & args.armset):
        t_inv, _, _, rc_inv = MS.run([tools["realfft"], "-inv", base + "_red.fft"], cwd=wd)
        inf = base + "_red.inf"
    for group, site, suffix in (("rseek", args.riptide_stock, ""),
                                ("rseekfix", args.riptide_fix, "fix")):
        if group not in args.armset:
            continue
        for cname, cfg in RSEEK_S1.items():
            cmd = [sys.executable, os.path.join(HERE, "rseek_nodered.py"),
                   "--riptide-site", site,
                   "--Pmin", repr(PMIN), "--Pmax", repr(PMAX),
                   "--bmin", str(cfg["bmin"]), "--bmax", str(cfg["bmax"]),
                   "--smin", str(args.rseek_smin), "-f", "presto", inf]
            t, out, err, rc = MS.run(cmd, cwd=wd)
            rs = MS.parse_rseek(out) if (rc == 0 and rc_inv == 0) else []
            extra = {} if rc == 0 else dict(stderr=err[-2000:])
            _record(rec, f"rseek_{cname}{suffix}", rs, inj, T, args, t + t_inv,
                    rc == 0 and rc_inv == 0, extra)

    # --- coherent_search arms --------------------------------------------------
    if "coherent" in args.armset:
        for name in args.coh_arms:
            cfg = COH_S1[name]
            out_f = f"{stem}_{name}.cohout"
            cmd = [tools["julia"], f"--project={REPO}", f"-t{args.coh_threads}",
                   os.path.join(REPO, "bin", "coherent_search.jl"),
                   "--threshold", str(args.threshold), "--noprogress",
                   "--lofreq", repr(1.0 / PMAX), "--hifreq", repr(1.0 / PMIN),
                   "--nharms", str(cfg["nharms"]), "--maxdecim", str(cfg["maxdecim"]),
                   "--ncands", str(args.ncands), "-o", out_f, stem + "_red.fft"]
            t, _, err, rc = MS.run(cmd)
            ch = MS.parse_cohout(out_f) if rc == 0 else []
            extra = {} if rc == 0 else dict(stderr=err[-2000:])
            _record(rec, name, ch, inj, T, args, t, rc == 0, extra)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--nreal", type=int, default=10)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--master-seed", type=int, default=20261205)
    ap.add_argument("--injections", type=int, default=6)
    ap.add_argument("--noise-every", type=int, default=10)
    ap.add_argument("--nsamp", type=int, default=NSAMP)
    ap.add_argument("--dt", type=float, default=DT)
    ap.add_argument("--snr-range", type=float, nargs=2, default=[5.5, 11.5])
    ap.add_argument("--min-fwhm-samples", type=float, default=3.0)
    ap.add_argument("--tol-bins", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=5.0)
    ap.add_argument("--rseek-smin", type=float, default=5.0)
    ap.add_argument("--ncands", type=int, default=4000)
    ap.add_argument("--fa-top", type=int, default=4000)
    ap.add_argument("--hits-per-inj", type=int, default=8)
    ap.add_argument("--prepfold-bins", type=int, default=1024)
    ap.add_argument("--fa-turns", type=int, default=0, metavar="CAP",
                    help="also store false-alarm tails per turn band (S3), "
                         "the top CAP per band (0 = off)")
    ap.add_argument("--rednoise-knee", type=float, nargs=2, default=None,
                    metavar=("LO", "HI"))
    ap.add_argument("--arms", default=",".join(GROUPS),
                    help=f"comma-separated subset of {GROUPS}")
    ap.add_argument("--coh-arms", default="coherent,coherent_deep,coherent_h240,coherent_h480",
                    help=f"comma-separated subset of {tuple(COH_S1)}")
    ap.add_argument("--riptide-stock", default="/data1/mc/s1/riptide_stock")
    ap.add_argument("--riptide-fix", default="/data1/mc/s1/riptide_fix")
    ap.add_argument("--coh-threads", type=int, default=1)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--tpa", default=None)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--julia", default="julia")
    ap.add_argument("--presto-bin", default=None)
    args = ap.parse_args(argv)
    args.armset = {a.strip() for a in args.arms.split(",") if a.strip()}
    if not args.armset <= set(GROUPS):
        raise SystemExit(f"--arms: unknown {args.armset - set(GROUPS)}")
    args.coh_arms = [a.strip() for a in args.coh_arms.split(",") if a.strip()]
    if not set(args.coh_arms) <= set(COH_S1):
        raise SystemExit(f"--coh-arms: unknown {set(args.coh_arms) - set(COH_S1)}")
    for g, site in (("rseek", args.riptide_stock), ("rseekfix", args.riptide_fix)):
        if g in args.armset and not os.path.isdir(os.path.join(site, "riptide")):
            raise SystemExit(f"{g}: no riptide build in {site}")
    os.makedirs(args.outdir, exist_ok=True)

    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[v] = "1"

    if args.workers > 0:
        base, rest, skip = list(argv if argv is not None else sys.argv[1:]), [], False
        for a in base:
            if skip:
                skip = False
                continue
            if a == "--workers":
                skip = True
                continue
            if a.startswith("--workers="):
                continue
            rest.append(a)
        procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__)] + rest +
                                  ["--nworkers", str(args.workers), "--worker", str(w)])
                 for w in range(args.workers)]
        rc = 0
        for p in procs:
            rc |= p.wait()
        return rc

    extra = [args.presto_bin] if args.presto_bin else []
    tools = dict(julia=args.julia,
                 realfft=MS.which("realfft", None, extra),
                 rednoise=MS.which("rednoise", None, extra),
                 prepfold=MS.which("prepfold", None, extra))

    def _bye(signum, frame):
        raise SystemExit(f"terminated by signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, _bye)
        except (ValueError, OSError):
            pass

    workdir = args.workdir or ("/dev/shm" if os.path.isdir("/dev/shm") else "/tmp")
    workdir = os.path.join(workdir, f"mcs1_{os.getpid()}")
    os.makedirs(workdir, exist_ok=True)
    args.workdir = workdir

    pop = MP.Population(tpa=MP.load_tpa(args.tpa) if args.tpa else None)
    tag = ("s3" if args.fa_turns else "s1") + ("red" if args.rednoise_knee else "")
    outfile = os.path.join(args.outdir,
                           f"{tag}_{os.uname().nodename}_{args.worker:03d}.jsonl")
    done = set()
    if os.path.isfile(outfile):
        with open(outfile) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["index"])
                except Exception:
                    pass
    root = np.random.SeedSequence(args.master_seed)
    idxs = [args.start + i for i in range(args.nreal)
            if (args.start + i) % args.nworkers == args.worker]
    idxs = [i for i in idxs if i not in done]
    print(f"[worker {args.worker}] {len(idxs)} realisations -> {outfile}", flush=True)
    try:
        with open(outfile, "a", buffering=1) as fh:
            for n, idx in enumerate(idxs):
                seed = np.random.SeedSequence(entropy=root.entropy, spawn_key=(idx,))
                t0 = time.perf_counter()
                try:
                    rec = realisation(idx, args, pop, tools, seed)
                except Exception as exc:
                    rec = dict(index=idx, error=repr(exc), host=os.uname().nodename)
                fh.write(json.dumps(rec) + "\n")
                print(f"[worker {args.worker}] {n + 1}/{len(idxs)} idx={idx} "
                      f"{time.perf_counter() - t0:.1f}s", flush=True)
                # A search that never ran reads as 0% detection, not as an error:
                # stop on the first realisation rather than in the morning.
                if n == 0:
                    dead = [m for m, r in rec.get("results", {}).items()
                            if isinstance(r, dict) and
                            (not r.get("ok", True) or
                             (m.startswith("coherent") and r.get("ncand", 1) == 0))]
                    if dead or "error" in rec:
                        sys.stderr.write(f"\n*** ABORTING: {dead or rec.get('error')} "
                                         "failed on the first realisation.\n")
                        for m in dead:
                            sys.stderr.write(rec["results"][m].get("stderr", "")[-1200:] + "\n")
                        return 2
    finally:
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
