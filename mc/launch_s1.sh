#!/bin/bash
# Referee test S1 (narrow duty, low turn counts) on eiger.  See mc/mc_s1.py.
#   screen -dmS s1 bash mc/launch_s1.sh /data1/mc/s1/pilot 60
#   screen -dmS s1 bash mc/launch_s1.sh /data1/mc/s1/white 6700
#   screen -dmS s1r bash mc/launch_s1.sh /data1/mc/s1/red 6700 --rednoise-knee 0.01 5
# NWORK defaults to 15: one per physical core, leaving one for the system.
set -euo pipefail
PIXI=/data1/environments/pixiPSR/.pixi/envs/default/bin
export LD_LIBRARY_PATH="$PIXI/../lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd /data1/git/CoherentSearch.jl
OUT=$1; NREAL=$2; shift 2
mkdir -p "$OUT"
git log --oneline -1 > "$OUT/commit.txt"
$PIXI/python mc/mc_s1.py --outdir "$OUT" --nreal "$NREAL" --workers "${NWORK:-15}" \
    --presto-bin "$PIXI" --tpa /data1/mc/table_1.csv "$@" 2>&1 | tee -a "$OUT/launch.log"
