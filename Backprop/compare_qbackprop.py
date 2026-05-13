from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_bench(p: Path) -> dict:
    rows = list(csv.DictReader(open(p)))
    out: dict[str, dict[str, np.ndarray]] = {}
    for back in ("torch", "cudaq"):
        sub = [r for r in rows if r["backend"] == back]
        sub.sort(key=lambda r: int(r["n_params"]))
        out[back] = {
            "n_params":  np.array([int(r["n_params"])     for r in sub]),
            "fwd":        np.array([float(r["forward_s"])  for r in sub]),
            "fwd_bwd":    np.array([float(r["fwd_plus_bwd_s"]) for r in sub]),
            "bwd":        np.array([float(r["backward_s"]) for r in sub]),
        }
    return out


COL = {"torch": "#1f4e8a", "cudaq": "#b85c5c"}
LAB = {"torch": "reverse-mode autodiff  (pytorch backprop)",
       "cudaq": "parameter-shift  (cudaq, 2p forwards)"}
MARK = {"torch": "o", "cudaq": "s"}


def _fit_pow(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = (x > 0) & (y > 0)
    if mask.sum() < 2:
        return None
    a, b = np.polyfit(np.log(x[mask]), np.log(y[mask]), 1)
    return a, b


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", required=True,
                   help="runs/qbp_<ts>/ produced by bench_qbackprop.py")
    args = p.parse_args()
    d = Path(args.log_dir)

    data = load_bench(d / "bench.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    for back in ("torch", "cudaq"):
        x, y = data[back]["n_params"], data[back]["fwd"] * 1000.0
        ax.plot(x, y, MARK[back] + "-", color=COL[back], label=LAB[back],
                markersize=7, linewidth=2)
    ax.set_xlabel("number of quantum parameters  p")
    ax.set_ylabel("forward pass  (ms)")
    ax.set_title("Forward pass time vs p")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    ax = axes[0, 1]
    for back in ("torch", "cudaq"):
        x, y = data[back]["n_params"], data[back]["bwd"] * 1000.0
        ax.plot(x, y, MARK[back] + "-", color=COL[back], label=LAB[back],
                markersize=7, linewidth=2)
        fit = _fit_pow(x, y)
        if fit is not None:
            slope, intercept = fit
            xf = np.linspace(x.min(), x.max(), 50)
            ax.plot(xf, np.exp(intercept) * xf ** slope, "--",
                    color=COL[back], alpha=0.5,
                    label=f"   fit: t = {np.exp(intercept):.2f}.p^{slope:.2f}")
    ax.set_xlabel("number of quantum parameters p")
    ax.set_ylabel("backward pass  (ms)")
    ax.set_title("Backward pass time vs p   (the actual story)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 0]
    for back in ("torch", "cudaq"):
        x = data[back]["n_params"]
        ratio = data[back]["bwd"] / np.where(data[back]["fwd"] > 0,
                                              data[back]["fwd"], 1.0)
        ax.plot(x, ratio, MARK[back] + "-", color=COL[back], label=LAB[back],
                markersize=7, linewidth=2)
        fit = _fit_pow(x, ratio)
        if fit is not None:
            slope, intercept = fit
            xf = np.linspace(x.min(), x.max(), 50)
            ax.plot(xf, np.exp(intercept) * xf ** slope, "--",
                    color=COL[back], alpha=0.5,
                    label=f"   fit: ratio = {np.exp(intercept):.2f}.p^{slope:.2f}")
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5,
               label="ratio = 1  (ideal backprop)")
    ax.axhline(2.0, color="gray", linestyle="-.", alpha=0.5)
    ax.set_xlabel("number of quantum parameters  p")
    ax.set_ylabel("backward / forward ratio")
    ax.set_title("Backward / forward scaling   "
                 "(slope 0 = backprop;  slope 1 = parameter-shift)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 1]
    n_t = data["torch"]["n_params"]; t_t = data["torch"]["bwd"]
    n_c = data["cudaq"]["n_params"]; t_c = data["cudaq"]["bwd"]
    if len(n_t) and len(n_c):
        n_common = np.intersect1d(n_t, n_c)
        if len(n_common) >= 2:
            it = {n: i for i, n in enumerate(n_t)}
            ic = {n: i for i, n in enumerate(n_c)}
            speedup = np.array([t_c[ic[n]] / t_t[it[n]] for n in n_common])
            ax.plot(n_common, speedup, "D-", color="#2e7d32",
                    markersize=8, linewidth=2,
                    label="cudaq.bwd / torch.bwd")
            ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
            for n, s in zip(n_common, speedup):
                ax.annotate(f"{s:.1f}x", (n, s),
                            textcoords="offset points", xytext=(5, 5),
                            fontsize=8)
    ax.set_xlabel("number of quantum parameters  p")
    ax.set_ylabel("speedup factor")
    ax.set_title("Wall-clock speedup of backprop over parameter-shift")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)

    fig.suptitle("Parameter-shift vs reverse-mode autodifferentiation--  "
                 "CUDA-Q hybrid backend comparison",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.96))

    out = d / "qbp_compare.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    for back in ("torch", "cudaq"):
        x = data[back]["n_params"]
        ax2.plot(x, data[back]["bwd"] * 1000.0, MARK[back] + "-",
                 color=COL[back], label=LAB[back],
                 markersize=8, linewidth=2.5)
        fit = _fit_pow(x, data[back]["bwd"])
        if fit is not None:
            slope = fit[0]
            ax2.annotate(f"slope = {slope:.2f}",
                         xy=(x[-1], data[back]["bwd"][-1] * 1000.0),
                         xytext=(10, 0), textcoords="offset points",
                         fontsize=11, color=COL[back], fontweight="bold")
    ax2.set_xlabel("number of quantum parameters  p", fontsize=12)
    ax2.set_ylabel("backward pass time  (ms)", fontsize=12)
    ax2.set_title("Gradient computation time:  reverse-mode autodiff vs parameter-shift",
                  fontsize=13)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=11, loc="upper left")
    out2 = d / "qbp_bwd_only.png"
    fig2.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"wrote {out2}")


if __name__ == "__main__":
    main()
