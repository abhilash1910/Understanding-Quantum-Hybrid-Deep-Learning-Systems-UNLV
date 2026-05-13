from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_csv(p: Path):
    steps, energy, popt = [], [], []
    with open(p) as f:
        r = csv.DictReader(f)
        for row in r:
            steps.append(int(row["epoch"]))
            energy.append(float(row["energy"]))
            popt.append(float(row["p_optimum"]))
    return steps, energy, popt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", required=True,
                   help="runs/qubo_<timestamp>/ directory from qubo_qaoa_hybrid.py")
    args = p.parse_args()
    d = Path(args.log_dir)

    steps, energy, popt = load_csv(d / "metrics.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, energy)
    ax.set_title("QUBO + QAOA training cost  <H_c>")
    ax.set_xlabel("epoch"); ax.set_ylabel("energy")
    ax.grid(True, alpha=0.3)
    fig.savefig(d / "qubo_cost.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, popt)
    ax.set_title("P( brute-force optimum )")
    ax.set_xlabel("epoch"); ax.set_ylabel("probability")
    ax.set_ylim(0, 1); ax.grid(True, alpha=0.3)
    fig.savefig(d / "qubo_popt.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(steps, energy); axes[0].set_title("cost  <H_c>")
    axes[0].set_xlabel("epoch"); axes[0].grid(True, alpha=0.3)
    axes[1].plot(steps, popt); axes[1].set_title("P(brute-force optimum)")
    axes[1].set_xlabel("epoch"); axes[1].set_ylim(0, 1); axes[1].grid(True, alpha=0.3)
    fig.savefig(d / "qubo_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    init_path = d / "params_init.npy"
    final_path = d / "params_final.npy"
    if init_path.exists() and final_path.exists():
        ip = np.load(init_path); fp = np.load(final_path)
        n_layers = len(ip) // 2
        idx = np.arange(n_layers)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(idx, ip[:n_layers],  "o--", label="gamma init")
        ax.plot(idx, fp[:n_layers],  "o-",  label="gamma learned")
        ax.plot(idx, ip[n_layers:],  "s--", label="beta init")
        ax.plot(idx, fp[n_layers:],  "s-",  label="beta learned")
        ax.set_title("QAOA schedule -- init vs learned")
        ax.set_xlabel("layer k"); ax.set_ylabel("angle"); ax.grid(True, alpha=0.3)
        ax.legend()
        fig.savefig(d / "qubo_schedule.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"wrote:")
    for n in ("qubo_cost.png", "qubo_popt.png", "qubo_summary.png",
              "qubo_schedule.png"):
        if (d / n).exists():
            print(f"  {d / n}")


if __name__ == "__main__":
    main()
