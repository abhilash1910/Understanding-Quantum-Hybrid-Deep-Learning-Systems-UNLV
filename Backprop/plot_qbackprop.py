from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_bench(p: Path):
    rows = list(csv.DictReader(open(p)))
    by_backend = {"torch": [], "cudaq": []}
    for r in rows:
        by_backend[r["backend"]].append(
            (int(r["n_params"]),
             float(r["forward_s"]),
             float(r["fwd_plus_bwd_s"]),
             float(r["backward_s"]))
        )
    for k in by_backend:
        by_backend[k].sort()
    return by_backend


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", required=True)
    args = p.parse_args()
    d = Path(args.log_dir)
    by = load_bench(d / "bench.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    for k, marker in (("torch", "o"), ("cudaq", "s")):
        arr = np.array(by[k])
        if arr.size == 0:
            continue
        n_p, fwd, fbw, bwd = arr.T
        axes[0].plot(n_p, fwd, marker + "-", label=f"{k} forward")
        axes[0].plot(n_p, fbw, marker + ":", label=f"{k} fwd + bwd")
    axes[0].set_xlabel("number of quantum parameters  p")
    axes[0].set_ylabel("wall time (s)")
    axes[0].set_title("Forward and forward+backward time vs p")
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    for k, marker, fmt in (("torch", "o", "{:.2f} p^{:.2f}"),
                            ("cudaq", "s", "{:.2f} p^{:.2f}")):
        arr = np.array(by[k])
        if arr.size == 0:
            continue
        n_p, _, _, bwd = arr.T
        ratio = bwd / arr[:, 1]
        axes[1].plot(n_p, ratio, marker + "-", label=k)
        if len(n_p) >= 3:
            a, b = np.polyfit(np.log(n_p), np.log(ratio), 1)
            axes[1].plot(n_p, np.exp(b) * n_p ** a, "--", alpha=0.4,
                         label=f"{k} fit: {np.exp(b):.2f} p^{a:.2f}")
    axes[1].set_xlabel("number of quantum parameters  p")
    axes[1].set_ylabel("backward / forward time ratio")
    axes[1].set_title("Scaling of backward pass relative to forward pass")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    out = d / "qbp_bench.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
