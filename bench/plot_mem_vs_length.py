#!/usr/bin/env python3
"""
plot_mem_vs_length.py -- figure from bench/mem_vs_length.py output: peak memory
and run time against observation length, coherent_search against rseek.

    plot_mem_vs_length.py memlen_eiger.jsonl -o mem_vs_length.pdf

Left: peak memory.  For coherent_search the memory it ALLOCATES (anonymous) is
drawn solid, and its total resident set, which adds the pages of the
memory-mapped .fft (page cache the kernel can share and reclaim), dashed.  For
rseek the two are the same to within its 0.07 GB of shared libraries, so only
the total is drawn.  `prep` (realfft + rednoise, which only the Fourier-domain
search needs) is shown for completeness.  Right: wall time per search at one
thread, start-up included.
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
    "rseek_C": dict(color="#d0602a", marker="^", label="rseek, config C"),
    "rseek_B": dict(color="#8c2d04", marker="v", label="rseek, config B"),
    "prep": dict(color="#888888", marker=".", label="realfft + rednoise"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("jsonl")
    ap.add_argument("-o", "--out", default="mem_vs_length.pdf")
    a = ap.parse_args()
    recs = sorted((json.loads(l) for l in open(a.jsonl)), key=lambda r: r["N"])
    T = np.array([r["T"] for r in recs]) / 3600.0
    host = recs[0]["host"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for arm, st in STYLE.items():
        if arm not in recs[0]["arms"]:
            continue
        anon = np.array([r["arms"][arm]["anon_kb"] for r in recs]) / GB
        rss = np.array([r["arms"][arm]["maxrss_kb"] for r in recs]) / GB
        wall = np.array([r["arms"][arm]["wall"] for r in recs])
        if arm in ("coherent", "deep"):
            ax1.plot(T, anon, "-", ms=5, **st)
            ax1.plot(T, rss, "--", color=st["color"], lw=1, marker=st["marker"],
                     ms=3, mfc="none")
        else:
            ax1.plot(T, rss, "-" if arm != "prep" else ":", ms=5, **st)
        if arm != "prep":
            ax2.plot(T, wall, "-", ms=5, **st)
    ax1.plot([], [], "--", color="0.3", lw=1, label="... plus mapped .fft pages")
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("observation length (h), 60 µs sampling")
        ax.grid(alpha=0.3, which="major")
    ax1.set_ylabel("peak memory (GiB)")
    ax2.set_ylabel("wall time, one thread (s)")
    ax1.legend(fontsize=7.5, loc="upper left")
    ax1.set_title("memory", fontsize=10)
    ax2.set_title(f"time ({host}, one search at a time)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)
    # the numbers the text quotes
    print("%8s %8s " % ("log2N", "T(h)") + " ".join("%22s" % k for k in STYLE))
    for r in recs:
        print("%8d %8.2f " % (r["log2n"], r["T"] / 3600) + " ".join(
            "%7.2f/%5.2fG %6.0fs" % (r["arms"][k]["anon_kb"] / GB, r["arms"][k]["maxrss_kb"] / GB,
                                    r["arms"][k]["wall"]) for k in STYLE))


if __name__ == "__main__":
    main()
