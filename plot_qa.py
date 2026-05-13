from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", required=True)
    args = p.parse_args()
    d = Path(args.log_dir)

    steps, energy, pgs = [], [], []
    with open(d / "metrics.csv") as f:
        r = csv.DictReader(f)
        for row in r:
            steps.append(int(row["epoch"]))
            energy.append(float(row["energy"]))
            pgs.append(float(row["p_ground"]))

    init_s = np.load(d / "schedule_init.npy")
    final_s = np.load(d / "schedule_final.npy")
    n = len(init_s)
    tau = np.linspace(0, 1, n)
    linear = tau

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(steps, energy)
    axes[0].set_title("Training loss   <H_problem>")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("energy")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, pgs)
    axes[1].set_title("P(ground state)")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("probability")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(tau, linear,  "--", label="linear (pure annealing)")
    axes[2].plot(tau, init_s,  ":",  label="MLP init")
    axes[2].plot(tau, final_s, "-",  label="MLP final (learned)")
    axes[2].set_title("Annealing schedule  s(t)")
    axes[2].set_xlabel("t / T"); axes[2].set_ylabel("s")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].legend(); axes[2].grid(True, alpha=0.3)

    out = d / "qa_summary.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
