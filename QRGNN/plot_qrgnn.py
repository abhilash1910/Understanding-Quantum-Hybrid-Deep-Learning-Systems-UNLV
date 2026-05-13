from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csv(p: Path):
    steps, costs, w_err, b_err = [], [], [], []
    with open(p) as f:
        r = csv.DictReader(f)
        for row in r:
            steps.append(int(row["step"]))
            costs.append(float(row["cost"]))
            w_err.append(float(row["weight_l2_err"]))
            b_err.append(float(row["bias_l2_err"]))
    return steps, costs, w_err, b_err


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True,
                   help="path to metrics.csv produced by qgrnn_cudaq.py")
    p.add_argument("--out", default=None,
                   help="output png prefix (default: same dir as csv)")
    args = p.parse_args()

    csv_path = Path(args.csv)
    out = Path(args.out) if args.out else csv_path.parent / "qgrnn"

    steps, costs, w_err, b_err = load_csv(csv_path)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, costs, label="cost = -mean fidelity")
    ax.set_xlabel("step"); ax.set_ylabel("cost")
    ax.set_title("QGRNN training cost"); ax.grid(True, alpha=0.3); ax.legend()
    fig.savefig(f"{out}_cost.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, w_err, label="||w - w*||")
    ax.plot(steps, b_err, label="||b - b*||")
    ax.set_xlabel("step"); ax.set_ylabel("L2 error")
    ax.set_title("QGRNN parameter error vs target")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.savefig(f"{out}_param_err.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(steps, costs); axes[0].set_title("cost")
    axes[0].set_xlabel("step"); axes[0].grid(True, alpha=0.3)
    axes[1].plot(steps, w_err, label="||w - w*||")
    axes[1].plot(steps, b_err, label="||b - b*||")
    axes[1].set_title("parameter error"); axes[1].set_xlabel("step")
    axes[1].grid(True, alpha=0.3); axes[1].legend()
    fig.savefig(f"{out}_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {out}_cost.png, {out}_param_err.png, {out}_summary.png")


if __name__ == "__main__":
    main()
