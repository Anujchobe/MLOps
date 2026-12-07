# Multi-worker Training on Fashion-MNIST

My version of Distributed Training Lab 1. The original trains a one-layer CNN on
MNIST with `tf.distribute.MultiWorkerMirroredStrategy`, using two worker processes
on one machine. This version keeps the strategy and changes the rest: a new
dataset and model, a launcher for N workers, scaling and fault-tolerance
experiments, and a results dashboard.

```
launch_cluster.py -> N x train.py (TF_CONFIG per worker) -> runs/<name>/epochs.csv -> make_dashboard.py -> dashboard.png
```

![dashboard](dashboard.png)

## What changed

| | Original lab | This lab |
|---|---|---|
| Dataset | MNIST, train split only | Fashion-MNIST, train + 10k test split |
| Model | 1 conv layer, SGD lr 0.001 | 2 conv blocks + max pool + dropout, Adam |
| Learning rate | fixed | `1e-3 * num_workers` (global batch grows with workers) |
| Sharding | default (FILE fails, falls back to DATA with a warning) | `AutoShardPolicy.DATA`, same shuffle seed on every worker |
| Launch | `%%bash --bg` cells, fixed ports, 2 workers | `launch_cluster.py`: any N, free ports, logs per worker, exit codes checked |
| Logging | Keras progress bar | per-epoch CSV with loss, accuracy, epoch time, images/s |
| Fault tolerance | none | `BackupAndRestore`, tested by killing the cluster after epoch 4 |
| Output | notebook text | `results.csv` and `dashboard.png` |

More detail, including a Keras 3 bug that blocks multi-worker training, is in
[DEVIATIONS.md](DEVIATIONS.md).

## Files

| File | Purpose |
|---|---|
| `Lab1_MultiWorker_FashionMNIST.ipynb` | Walkthrough of the original lab steps with the changes, executed |
| `fashion_data.py` | Dataset pipeline and model (replaces `mnist.py`) |
| `train.py` | Worker script (replaces `main.py`) |
| `launch_cluster.py` | Starts N local workers, each with its own `TF_CONFIG` |
| `run_experiments.sh` | Runs all five runs below, then builds the dashboard |
| `make_dashboard.py` | Builds `results.csv` and `dashboard.png` from the run CSVs |
| `runs/<name>/` | `epochs.csv`, `summary.csv` and one log per worker for each run |
| `results.csv` | One row per run |
| `dashboard.png` | Charts of the results |
| `DEVIATIONS.md` | Differences from the reference lab and problems hit along the way |

## How to run

Tested on macOS (Apple Silicon, 12 cores) with Python 3.11. TensorFlow 2.22 has
no wheels for Python 3.14 yet.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All runs plus the dashboard (about 3 minutes here):

```bash
./run_experiments.sh
```

One run by hand:

```bash
python launch_cluster.py --workers 3 --run-name my_run --epochs 8 --steps-per-epoch 300
python launch_cluster.py --workers 2 --run-name my_preempt --preempt-after-epoch 4
```

Notebook (runs top to bottom in about a minute, reads the results from `run_experiments.sh`):

```bash
jupyter nbconvert --to notebook --execute --inplace Lab1_MultiWorker_FashionMNIST.ipynb
```

## Results

All runs: 8 epochs x 300 steps, 64 images per worker per step, on a 12-core
Apple Silicon Mac. From `results.csv`:

| Run | Workers | Global batch | LR | Images seen | Train time | Images/s (epochs 2+) | Scaling eff. | Test acc |
|---|---|---|---|---|---|---|---|---|
| `workers_1` | 1 | 64 | 0.001 | 153,600 | 12.3 s | 12,943 | 100% | 89.99% |
| `workers_2` | 2 | 128 | 0.002 | 307,200 | 29.1 s | 10,786 | 42% | 91.57% |
| `workers_3` | 3 | 192 | 0.003 | 460,800 | 41.7 s | 11,238 | 29% | 91.33% |
| `preempt_2` | 2 | 128 | 0.002 | 307,200 | two attempts | 10,654 | | 90.90% |
| `workers_3_oversubscribed` | 3 (12 threads each) | 192 | 0.003 | 460,800 | 41.1 s | 11,380 | | 91.39% |

Scaling efficiency is throughput divided by N times the one-worker throughput.

**More workers on one machine made training slower.** Total throughput fell
from 12.9k to about 11k images/s, so efficiency was 42% with 2 workers and 29%
with 3. A step takes about 4.9 ms on one worker and 17 ms with three. The
difference is the gradient all-reduce over gRPC every step. For a model this
small it costs more than the compute. The original lab says the same thing; here
it is measured. With a bigger model on separate machines the compute per step
grows and the all-reduce matters less, but I did not test that here.

**Higher accuracy with more workers is from more data, not from distribution.**
Each step processes `64 x N` images, so in the same 8 epochs 2 workers see twice
the images and 3 workers three times. 3 workers did not beat 2 (91.33% vs
91.57%), which fits the larger LR and batch giving diminishing returns.

**Splitting threads between workers made no difference.** 3 workers with all 12
threads each got 11,380 images/s against 11,238 with 4 each. CPU contention is
not the bottleneck here.

**Fault tolerance works, with one catch.** All workers were killed after epoch
4. The restarted cluster continued at epoch 5, and epochs 1 to 4 match the
uninterrupted run exactly. But the input pipeline restarts from the beginning,
so the resumed run replays batches it has already seen. Its training loss ends
lower (0.195 vs 0.226) while test accuracy is lower (90.90% vs 91.57%). See
DEVIATIONS.md, item 4.
