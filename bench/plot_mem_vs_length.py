#!/usr/bin/env python3
"""
plot_mem_vs_length.py -- figure from bench/mem_vs_length.py output: peak memory
and run time against observation length, coherent_search against rseek.

    plot_mem_vs_length.py memlen_eiger.jsonl [memlen2_eiger.jsonl ...] -o mem_vs_length.pdf

Several files (passes on the same host) are merged by length; an arm measured in
more than one pass takes the LAST file's value, and the pass-to-pass ratio is
printed so the reproducibility is on record.

Left: peak memory.  For coherent_search the memory it ALLOCATES (anonymous) is
drawn solid, and its total resident set, which adds the pages of the
memory-mapped .fft (page cache the kernel can share and reclaim), dashed.  For
rseek the two are the same to within its 0.07 GB of shared libraries, so only
the total is drawn.  Middle: wall time per search at one thread, start-up
included.  Right: the same time per hour of data.  A cost linear in T is flat
there; riptide's FFA costs m b log2(m) per transform with m = T / period
(`cpp/transforms.hpp`), so its line rises as log T.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GB = 1048576.0  # kB per GiB
STYLE = {
    "coherent": dict(color="#2a6fbb", marker="o", label="coherent_search (default)"),
    "deep": dict(color="#5aa0e0", marker="s", label="coherent_search --deep"),
    "rseek_A": dict(color="#e8a33d", marker="D", label="rseek, config A (20-120 bins)"),
    "rseek_C": dict(color="#d0602a", marker="^", label="rseek, config C"),
    "rseek_B": dict(color="#8c2d04", marker="v", label="rseek, config B"),
    "prep": dict(color="#888888", marker=".", label="realfft + rednoise"),
}


def load(paths):
    recs = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            k = r["log2n"]
            if k not in recs:
                recs[k] = r
                continue
            for arm, v in r["arms"].items():
                old = recs[k]["arms"].get(arm)
                if old:
                    print("2^%d %-10s pass-to-pass wall %.3f  maxrss %.3f" % (
                        k, arm, v["wall"] / old["wall"], v["maxrss_kb"] / old["maxrss_kb"]))
                recs[k]["arms"][arm] = v
    return [recs[k] for k in sorted(recs)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("-o", "--out", default="mem_vs_length.pdf")
    a = ap.parse_args()
    recs = load(a.jsonl)
    host = recs[0]["host"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.3))
    for arm, st in STYLE.items():
        rs = [r for r in recs if arm in r["arms"]]
        if not rs:
            continue
        T = np.array([r["T"] for r in rs]) / 3600.0
        anon = np.array([r["arms"][arm]["anon_kb"] for r in rs]) / GB
        rss = np.array([r["arms"][arm]["maxrss_kb"] for r in rs]) / GB
        wall = np.array([r["arms"][arm]["wall"] for r in rs])
        if arm in ("coherent", "deep"):
            ax1.plot(T, anon, "-", ms=5, **st)
            ax1.plot(T, rss, "--", color=st["color"], lw=1, marker=st["marker"],
                     ms=3, mfc="none")
        else:
            ax1.plot(T, rss, "-" if arm != "prep" else ":", ms=5, **st)
        if arm != "prep":
            ax2.plot(T, wall, "-", ms=5, **st)
            ax3.plot(T, wall / T, "-", ms=5, **st)
    ax1.plot([], [], "--", color="0.3", lw=1, label="... plus mapped .fft pages")
    for ax in (ax1, ax2, ax3):
        ax.set_xscale("log")
        ax.set_xlabel("observation length (h), 60 µs sampling")
        ax.grid(alpha=0.3, which="major")
    ax1.set_yscale("log")
    ax2.set_yscale("log")
    ax3.set_yscale("log")
    ax1.set_ylabel("peak memory (GiB)")
    ax2.set_ylabel("wall time, one thread (s)")
    ax3.set_ylabel("wall time per hour of data (s/h)")
    ax1.legend(fontsize=7.5, loc="upper left")
    ax1.set_title("memory", fontsize=10)
    ax2.set_title(f"time ({host}, one search at a time)", fontsize=10)
    ax3.set_title("time per hour of data (flat = linear in T)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)
    arms = [k for k in STYLE if any(k in r["arms"] for r in recs)]
    print("%6s %8s " % ("log2N", "T(h)") + " ".join("%22s" % k for k in arms))
    for r in recs:
        print("%6d %8.2f " % (r["log2n"], r["T"] / 3600) + " ".join(
            ("%7.2f/%5.2fG %6.0fs" % (r["arms"][k]["anon_kb"] / GB, r["arms"][k]["maxrss_kb"] / GB,
                                      r["arms"][k]["wall"])) if k in r["arms"] else "%22s" % "--"
            for k in arms))


if __name__ == "__main__":
    main()
