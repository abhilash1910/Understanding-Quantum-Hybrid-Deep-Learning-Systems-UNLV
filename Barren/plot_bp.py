from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(p: Path):
    with open(p) as f:
        return list(csv.DictReader(f))


def _semilog_fit(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ly = np.log(y + 1e-300)
    a, b = np.polyfit(x, ly, 1)
    return a, b, np.exp(a * x + b)


def plot_variance(d: Path) -> None:
    csv_path = d / "metrics.csv"
    if not csv_path.exists():
        return
    rows = _load(csv_path)
    nq_pure   = [int(r["n_qubits"]) for r in rows if r["mode"] == "pure"]
    var_pure  = [float(r["variance"]) for r in rows if r["mode"] == "pure"]
    nq_hyb    = [int(r["n_qubits"]) for r in rows if r["mode"] == "hybrid"]
    var_hyb   = [float(r["variance"]) for r in rows if r["mode"] == "hybrid"]

    fig, ax = plt.subplots(figsize=(8, 5))
    if nq_pure:
        a, b, fit = _semilog_fit(nq_pure, var_pure)
        ax.semilogy(nq_pure, var_pure, "o", label=f"pure  (slope {a:.2f})")
        ax.semilogy(nq_pure, fit, "--", alpha=0.5)
    if nq_hyb:
        if len(nq_hyb) >= 2:
            a, b, fit = _semilog_fit(nq_hyb, var_hyb)
            ax.semilogy(nq_hyb, var_hyb, "s",
                        label=f"hybrid (slope {a:.2f})")
            ax.semilogy(nq_hyb, fit, ":", alpha=0.5)
        else:
            ax.semilogy(nq_hyb, var_hyb, "s", label="hybrid")
    ax.set_xlabel("number of qubits")
    ax.set_ylabel(r"Var$_\theta\,[\,\partial E\,/\,\partial \theta_{\rm last}\,]$")
    ax.set_title("Barren plateau:  gradient variance vs qubit count")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    out = d / "bp_variance.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def plot_fisher(d: Path) -> None:
    csv_path = d / "fisher_metrics.csv"
    if not csv_path.exists():
        return
    rows = _load(csv_path)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for label, marker in (("pure", "o"), ("hybrid", "s")):
        nq = [int(r["n_qubits"]) for r in rows if r["mode"] == label]
        tr = [float(r["trace_F"]) for r in rows if r["mode"] == label]
        lm = [float(r["lambda_max"]) for r in rows if r["mode"] == label]
        er = [float(r["effective_rank"]) for r in rows if r["mode"] == label]
        if not nq:
            continue
        axes[0].semilogy(nq, tr, marker + "-", label=label)
        axes[1].semilogy(nq, lm, marker + "-", label=label)
        axes[2].plot(nq, er, marker + "-", label=label)

    axes[0].set_title(r"Tr( F )"); axes[0].set_xlabel("n_qubits")
    axes[0].set_ylabel("trace"); axes[0].grid(True, which="both", alpha=0.3); axes[0].legend()
    axes[1].set_title(r"$\lambda_{\max}$ ( F )"); axes[1].set_xlabel("n_qubits")
    axes[1].set_ylabel("max eigenvalue"); axes[1].grid(True, which="both", alpha=0.3); axes[1].legend()
    axes[2].set_title("effective rank   exp(  H(p_eig)  )"); axes[2].set_xlabel("n_qubits")
    axes[2].set_ylabel("eff rank"); axes[2].grid(True, alpha=0.3); axes[2].legend()
    out = d / "bp_fisher.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")

    eig_files = sorted(d.glob("eigvals_*.npy"))
    if eig_files:
        fig, ax = plt.subplots(figsize=(8, 5))
        for f in eig_files:
            label = f.stem.replace("eigvals_", "")
            ev = np.load(f)
            ev = np.sort(ev)[::-1]
            ax.semilogy(np.arange(1, len(ev) + 1), ev, "-o",
                        label=label, markersize=4, alpha=0.8)
        ax.set_xlabel("eigenvalue index (descending)")
        ax.set_ylabel("eigenvalue")
        ax.set_title("Empirical Fisher  --  eigenvalue spectrum per (mode, n_qubits)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        out = d / "bp_fisher_eigvals.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", required=True,
                   help="runs/bp_<ts>/ or runs/bp_fisher_<ts>/")
    args = p.parse_args()
    d = Path(args.log_dir)

    plot_variance(d)
    plot_fisher(d)


if __name__ == "__main__":
    main()
