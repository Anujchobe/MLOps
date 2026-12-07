"""Reads runs/*/epochs.csv and summary.csv, writes results.csv and dashboard.png."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SCALING = [  # (run name, label, color)
    ("workers_1", "1 worker", "#257de0"),
    ("workers_2", "2 workers", "#f47230"),
    ("workers_3", "3 workers", "#00b894"),
]
PREEMPT = ("preempt_2", "2 workers, preempted", "#f2a600")

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def load(name):
    d = os.path.join(RUNS, name)
    return pd.read_csv(os.path.join(d, "epochs.csv")), pd.read_csv(os.path.join(d, "summary.csv")).iloc[0]


def style(ax, ygrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bars(ax, values, fmt, title, ylabel):
    labels = [lab for _, lab, _ in SCALING]
    colors = [c for _, _, c in SCALING]
    b = ax.bar(labels, values, color=colors, width=0.55, edgecolor="white", linewidth=2)
    ax.bar_label(b, labels=[fmt(v) for v in values], padding=3, color=TEXT, fontsize=10)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.18)
    style(ax)


def end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXT)


def main():
    data = {name: load(name) for name, _, _ in SCALING}
    rows = []
    for name, label, _ in SCALING:
        ep, sm = data[name]
        steady = ep[ep.epoch > 1].images_per_sec.mean()  # epoch 1 includes graph tracing
        rows.append({"run": name, "num_workers": int(sm.num_workers),
                     "global_batch": int(sm.global_batch), "lr": sm.lr,
                     "train_seconds": sm.train_seconds, "test_accuracy": sm.test_accuracy,
                     "test_loss": sm.test_loss, "steady_images_per_sec": round(steady, 1)})
    res = pd.DataFrame(rows)
    base = res.steady_images_per_sec.iloc[0]
    res["scaling_efficiency"] = (res.steady_images_per_sec / (base * res.num_workers)).round(3)
    have_preempt = os.path.exists(os.path.join(RUNS, PREEMPT[0], "summary.csv"))
    if have_preempt:
        ep, sm = load(PREEMPT[0])
        res.loc[len(res)] = {"run": PREEMPT[0], "num_workers": int(sm.num_workers),
                             "global_batch": int(sm.global_batch), "lr": sm.lr,
                             "train_seconds": None, "test_accuracy": sm.test_accuracy,
                             "test_loss": sm.test_loss,
                             "steady_images_per_sec": round(ep[ep.epoch > 1].images_per_sec.mean(), 1),
                             "scaling_efficiency": None}
    res.to_csv(os.path.join(HERE, "results.csv"), index=False)
    print(res.to_string(index=False))

    scal = res.iloc[:3]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    fig.subplots_adjust(left=0.05, right=0.93, top=0.835, bottom=0.08, wspace=0.32, hspace=0.42)
    sm1 = data["workers_1"][1]
    fig.suptitle("Fashion-MNIST CNN with MultiWorkerMirroredStrategy (local CPU cluster)",
                 x=0.05, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.05, 0.895,
             f"{int(sm1.epochs)} epochs x {int(sm1.steps_per_epoch)} steps, 64 images per worker per step, "
             f"LR scaled with workers. Every worker gets {os.cpu_count()}/N CPU threads.\n"
             "N workers process N times the images per epoch. "
             "eff. = throughput / (N x one-worker throughput).",
             fontsize=10, color=TEXT_2)

    bars(axes[0, 0], scal.test_accuracy * 100, lambda v: f"{v:.2f}%",
         "Test accuracy", "accuracy on 10k test images (%)")
    bars(axes[0, 1], scal.steady_images_per_sec, lambda v: f"{v:,.0f}",
         "Throughput (epochs 2+)", "images / second")
    for x, eff in enumerate(scal.scaling_efficiency):
        axes[0, 1].text(x, 0, f"{eff:.0%} eff.", ha="center", va="bottom",
                        color="white", fontsize=9, fontweight="bold",
                        transform=axes[0, 1].transData)
    bars(axes[0, 2], scal.train_seconds, lambda v: f"{v:.1f}s",
         "Total training time", "seconds")

    for col, metric, title in [(0, "loss", "Training loss per epoch"),
                               (1, "accuracy", "Training accuracy per epoch")]:
        ax = axes[1, col]
        for name, label, color in SCALING:
            ep = data[name][0]
            ax.plot(ep.epoch, ep[metric], color=color, linewidth=2, marker="o",
                    markersize=5, label=label)
            end_label(ax, ep.epoch.iloc[-1], ep[metric].iloc[-1], label)
        ax.set_title(title)
        ax.set_xlabel("epoch (more workers = more images per epoch)")
        ax.set_xlim(0.7, ep.epoch.max() + 1.6)
        ax.set_xticks(ep.epoch)
        ax.legend(frameon=False, loc="upper right" if metric == "loss" else "lower right", fontsize=9)
        style(ax)

    ax = axes[1, 2]
    ref = data["workers_2"][0]
    ax.plot(ref.epoch, ref.loss, color=SCALING[1][2], linewidth=2, marker="o",
            markersize=5, label="2 workers, no failure")
    if have_preempt:
        pe = load(PREEMPT[0])[0]
        restart = 4
        ax.plot(pe.epoch, pe.loss, color=PREEMPT[2], linewidth=2, linestyle="--",
                marker="s", markersize=7, label=PREEMPT[1])
        ax.axvline(restart + 0.5, color=TEXT_2, linewidth=1, linestyle=":")
        ax.text(restart + 0.6, 0.62, "killed after epoch 4,\nrestarted, resumed at 5",
                va="top", fontsize=9, color=TEXT_2, transform=ax.get_xaxis_transform())
    ax.set_title("Fault tolerance: BackupAndRestore")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    ax.set_xticks(ref.epoch)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    style(ax)

    out = os.path.join(HERE, "dashboard.png")
    fig.savefig(out, dpi=150, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
