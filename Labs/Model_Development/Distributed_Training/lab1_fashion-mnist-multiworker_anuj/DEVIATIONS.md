# Deviations from the reference lab

## What changed and why

| Aspect | Reference lab | This lab | Why |
|---|---|---|---|
| Dataset | MNIST | Fashion-MNIST | Same shape, so the pipeline barely changes, but MNIST is too easy to show any difference between runs |
| Evaluation | train accuracy only | 10k test split, evaluated on every worker | Train accuracy with dropout is not a fair score |
| Model | Conv(32) -> Dense(128), SGD lr 0.001 | Conv(32) -> pool -> Conv(64) -> pool -> dropout -> Dense(128) -> dropout, Adam | SGD at 0.001 barely moves in 3 x 70 steps |
| Learning rate | fixed | `1e-3 x num_workers` | Global batch is `64 x num_workers`, so the LR is scaled the same way (linear scaling rule) |
| Shuffle | no seed | `seed=7305` on every worker | See "Sharding" below |
| Shard policy | default | `AutoShardPolicy.DATA` | See "Sharding" below |
| Launching | `%%bash --bg`, ports 12345/23456 | `launch_cluster.py` | Any number of workers, free ports, one log per worker, exit codes checked |
| Thread count | TF default (every core) per worker | `cores / N` per worker | Keeps the hardware the same for every run. Turned out not to matter, see 7 below |
| Fault tolerance | none | `BackupAndRestore`, tested with a simulated preemption | The main reason for multi-worker training on real clusters |
| Keras | Keras 3 (default in TF 2.16+) | `tf_keras` via `TF_USE_LEGACY_KERAS=1` | Keras 3 crashes with 2+ workers, see below |

## Problems found while running it

**1. Keras 3 cannot do multi-worker `fit()`.** TF 2.22 comes with Keras 3.16.
With one worker everything works, which is why the single-worker check in the
notebook passes. With two workers both processes die before the first step:

```
keras/src/backend/tensorflow/trainer.py, line 732, in _maybe_symbolic_build
    data_batch = self.distribute_strategy.reduce("MEAN", maybe_distributed_data_batch, axis=None)
...
ValueError: Attempt to convert a value (PerReplica:{0: <tf.Tensor: shape=(64, 28, 28, 1) ...}) with an unsupported type
```

Before training, Keras 3 grabs one batch to build the model and averages it over
replicas with `strategy.reduce`. That call runs eagerly, and
`CollectiveAllReduceStrategy` (what `MultiWorkerMirroredStrategy` is) cannot
convert a `PerReplica` value to a tensor there. It happens inside `fit()`, so no
change to the model or dataset avoids it. The fix is the one TensorFlow's
multi-worker tutorial uses: install `tf_keras` (Keras 2) and set
`TF_USE_LEGACY_KERAS=1` before TensorFlow is imported. `train.py` and the
notebook both do this.

**2. Sharding.** `model.fit` auto-shards the dataset across workers. The default
policy tries FILE sharding first, which fails on a `from_tensor_slices` dataset,
logs a warning and falls back to DATA. With DATA sharding every worker builds the
whole pipeline and keeps its own slice of each global batch. If the shuffles are
unseeded, each worker slices a *different* random batch, so in one step two
workers can train on the same image while other images get skipped. A fixed
seed makes every worker build the same batch, so the slices never overlap. The
policy is now set to DATA explicitly.

**3. `BackupAndRestore` folder.** In `tf_keras` only the chief writes the
checkpoint. The other workers write to temp folders that get deleted, and on
restart **every** worker reads from `backup_dir`. So all workers must get the
same `backup_dir`. Giving each worker its own folder would leave the non-chief
workers with nothing to restore.

**4. Restarting does not restore the input pipeline position.** In
`preempt_2`, epochs 1 to 4 match `workers_2` to every printed digit (same seed,
same data order). After the restart, the training loss is *lower* than the
uninterrupted run, but test accuracy is lower too (90.90% vs 91.57%). Model
weights and optimizer state come back from the checkpoint, but the `tf.data`
iterator starts from the beginning. So epochs 5 to 8 replay the exact batches
from epochs 1 to 4, which the model has already trained on. Lower loss on data
it has seen, worse on the test set. A real job would need to checkpoint the
iterator, or at least reseed the shuffle on restart.

**5. Python 3.14.** The default `python3` on this Mac is 3.14, which has no
TensorFlow wheels. The venv uses Homebrew's Python 3.11.

**6. Epoch 1 is slow.** It includes graph tracing and the collective setup
between workers, so throughput is averaged over epochs 2 to 8.

**7. Splitting the CPU threads did not help.** I expected 3 workers with 12
threads each (36 threads on 12 cores) to be slower than 4 threads each. It was
not: 11,380 images/s against 11,238, and test accuracy 91.39% against 91.33%
(run `workers_3_oversubscribed`). The bottleneck is not CPU contention. A step
takes about 4.9 ms on one worker and about 17 ms with three
(`global_batch / throughput`). The extra time is the gradient all-reduce over
gRPC every step, which costs more than the compute for a model this small. The
launcher still splits threads so every run gets the same hardware.

**8. Adam warning on Apple Silicon.** `tf_keras` prints that its Adam runs slowly
on M1/M2 Macs and suggests `tf.keras.optimizers.legacy.Adam`. Every run uses the
same optimizer, so the comparisons still hold, but the absolute images/s are
probably lower than they could be on this machine.
