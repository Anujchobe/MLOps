"""Starts N local worker processes, each with its own TF_CONFIG.

Does the same job as the %%bash --bg / %killbgscripts cells in the original
notebook, but as one command that waits for every worker and checks exit codes.

    python launch_cluster.py --workers 2 --run-name workers_2
    python launch_cluster.py --workers 2 --run-name preempt --preempt-after-epoch 2
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def free_ports(n):
    socks, ports = [], []
    for _ in range(n):
        s = socket.socket()
        s.bind(("localhost", 0))
        socks.append(s)
        ports.append(s.getsockname()[1])
    for s in socks:
        s.close()
    return ports


def run_cluster(n, run_dir, train_args, threads, attempt):
    ports = free_ports(n)
    workers = [f"localhost:{p}" for p in ports]
    procs = []
    for i in range(n):
        env = os.environ.copy()
        if n > 1:
            env["TF_CONFIG"] = json.dumps({
                "cluster": {"worker": workers},
                "task": {"type": "worker", "index": i},
            })
        else:
            env.pop("TF_CONFIG", None)  # plain single-worker baseline
        cmd = [sys.executable, os.path.join(HERE, "train.py"), "--run-dir", run_dir,
               "--threads", str(threads)] + train_args
        logf = open(os.path.join(run_dir, f"worker_{i}.log"), "a")
        logf.write(f"===== attempt {attempt}, cluster {workers} =====\n")
        logf.flush()
        procs.append((subprocess.Popen(cmd, cwd=HERE, env=env, stdout=logf,
                                       stderr=subprocess.STDOUT), logf))
        print(f"  started worker {i} on {workers[i]} (pid {procs[-1][0].pid})")
    codes = []
    for p, logf in procs:
        codes.append(p.wait())
        logf.close()
    return codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--threads", type=int, default=0,
                    help="intra-op threads per worker (default: cores / workers)")
    ap.add_argument("--preempt-after-epoch", type=int, default=0)
    args, train_args = ap.parse_known_args()

    run_dir = os.path.join(HERE, "runs", args.run_name)
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir)
    # Split the CPU between workers so they are not all fighting for every core.
    threads = args.threads or max(1, (os.cpu_count() or 1) // args.workers)

    print(f"{args.run_name}: {args.workers} worker(s), {threads} threads each")
    t0 = time.perf_counter()
    first_args = train_args
    if args.preempt_after_epoch:
        first_args = train_args + ["--preempt-after-epoch", str(args.preempt_after_epoch)]
    codes = run_cluster(args.workers, run_dir, first_args, threads, attempt=1)
    print(f"  attempt 1 exit codes: {codes}")

    if args.preempt_after_epoch:
        if any(c != 3 for c in codes):
            sys.exit("expected every worker to exit with code 3 (simulated preemption)")
        print("  restarting the cluster, BackupAndRestore should pick up from the last epoch")
        codes = run_cluster(args.workers, run_dir, train_args, threads, attempt=2)
        print(f"  attempt 2 exit codes: {codes}")

    print(f"  wall time {time.perf_counter() - t0:.1f}s, logs in runs/{args.run_name}/")
    if any(codes):
        sys.exit(1)


if __name__ == "__main__":
    main()
