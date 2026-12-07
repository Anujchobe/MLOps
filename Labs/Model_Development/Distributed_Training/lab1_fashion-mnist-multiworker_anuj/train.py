"""Worker script. Every worker in the cluster runs this file.

Without TF_CONFIG it trains on one worker (the baseline run).
"""
import argparse
import csv
import json
import os
import shutil
import tempfile
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # workers would fight over one GPU
# Keras 3 fit() crashes with more than one worker (see DEVIATIONS.md), so use tf_keras.
os.environ["TF_USE_LEGACY_KERAS"] = "1"

parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", required=True)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--steps-per-epoch", type=int, default=150)
parser.add_argument("--per-worker-batch", type=int, default=64)
parser.add_argument("--base-lr", type=float, default=1e-3)
parser.add_argument("--threads", type=int, default=0, help="intra-op threads, 0 = TF default")
parser.add_argument("--preempt-after-epoch", type=int, default=0,
                    help="exit right after this epoch to test BackupAndRestore")
args = parser.parse_args()

import tensorflow as tf  # noqa: E402  (thread settings must come before TF starts)

if args.threads > 0:
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
tf.get_logger().setLevel("ERROR")

import fashion_data  # noqa: E402

tf_config = json.loads(os.environ.get("TF_CONFIG", "{}"))
cluster = tf_config.get("cluster", {})
task = tf_config.get("task", {"type": "worker", "index": 0})
num_workers = len(cluster.get("worker", [])) or 1
worker_index = task["index"]
is_chief = task["type"] == "chief" or (task["type"] == "worker" and worker_index == 0)


def log(msg):
    print(f"[worker {worker_index}] {msg}", flush=True)


# TF_CONFIG has to be set before this line: the gRPC server starts here.
strategy = tf.distribute.MultiWorkerMirroredStrategy()
log(f"replicas in sync: {strategy.num_replicas_in_sync}")

global_batch = args.per_worker_batch * num_workers
# Global batch grows with the number of workers, so scale the LR with it.
lr = args.base_lr * num_workers

tf.keras.utils.set_random_seed(fashion_data.SHUFFLE_SEED)  # same init for every run
with strategy.scope():
    model = fashion_data.build_and_compile_model(learning_rate=lr)

os.makedirs(args.run_dir, exist_ok=True)


class EpochStats(tf.keras.callbacks.Callback):
    """Chief writes one CSV row per epoch: metrics, epoch time, throughput."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        secs = time.perf_counter() - self.start
        imgs = global_batch * args.steps_per_epoch / secs
        log(f"epoch {epoch + 1}: loss={logs['loss']:.4f} acc={logs['accuracy']:.4f} "
            f"time={secs:.1f}s images/s={imgs:.0f}")
        if not is_chief:
            return
        new_file = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["epoch", "loss", "accuracy", "epoch_seconds", "images_per_sec",
                            "num_workers", "global_batch", "lr"])
            w.writerow([epoch + 1, round(logs["loss"], 5), round(logs["accuracy"], 5),
                        round(secs, 3), round(imgs, 1), num_workers, global_batch, lr])


class Preempt(tf.keras.callbacks.Callback):
    """Kills the process after an epoch, like a node being preempted."""

    def on_epoch_end(self, epoch, logs=None):
        if epoch + 1 == args.preempt_after_epoch:
            log(f"simulated preemption after epoch {epoch + 1}")
            os._exit(3)


callbacks = [
    # Same folder for every worker. The chief writes it, the others write to
    # temp folders, and on restart all of them read the chief's copy.
    tf.keras.callbacks.BackupAndRestore(backup_dir=os.path.join(args.run_dir, "backup")),
    EpochStats(os.path.join(args.run_dir, "epochs.csv")),
]
if args.preempt_after_epoch:
    callbacks.append(Preempt())  # last, so the backup for that epoch is already saved

log(f"workers={num_workers} global_batch={global_batch} lr={lr:g}")
t0 = time.perf_counter()
model.fit(fashion_data.train_dataset(global_batch), epochs=args.epochs,
          steps_per_epoch=args.steps_per_epoch, callbacks=callbacks, verbose=0)
train_secs = time.perf_counter() - t0

# evaluate is a collective op too, so every worker has to call it
test_loss, test_acc = model.evaluate(fashion_data.test_dataset(250 * num_workers), verbose=0)
log(f"test loss={test_loss:.4f} test acc={test_acc:.4f} train time={train_secs:.1f}s")

# All workers save (saving can use collectives). Only the chief keeps its copy.
save_dir = args.run_dir if is_chief else tempfile.mkdtemp()
model.save(os.path.join(save_dir, "model.keras"))
if not is_chief:
    shutil.rmtree(save_dir, ignore_errors=True)

if is_chief:
    with open(os.path.join(args.run_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["num_workers", "global_batch", "lr", "epochs", "steps_per_epoch",
                    "train_seconds", "test_loss", "test_accuracy"])
        w.writerow([num_workers, global_batch, lr, args.epochs, args.steps_per_epoch,
                    round(train_secs, 2), round(test_loss, 5), round(test_acc, 5)])
log("done")
