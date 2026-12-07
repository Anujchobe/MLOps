#!/usr/bin/env bash
# Runs every experiment in the README, then rebuilds the dashboard.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
COMMON="--epochs 8 --steps-per-epoch 300 --per-worker-batch 64"

$PY launch_cluster.py --workers 1 --run-name workers_1 $COMMON
$PY launch_cluster.py --workers 2 --run-name workers_2 $COMMON
$PY launch_cluster.py --workers 3 --run-name workers_3 $COMMON
$PY launch_cluster.py --workers 2 --run-name preempt_2 --preempt-after-epoch 4 $COMMON
# same as workers_3 but every worker gets all cores (DEVIATIONS.md item 7)
$PY launch_cluster.py --workers 3 --threads 12 --run-name workers_3_oversubscribed $COMMON

$PY make_dashboard.py
