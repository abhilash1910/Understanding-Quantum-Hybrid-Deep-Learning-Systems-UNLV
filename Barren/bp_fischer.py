from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cudaq
import numpy as np
import torch

from bp_variance import (
    make_random_ansatz, make_global_z_observable,
    SmallMLP, SHIFT,
)


def full_gradient(kernel, H, thetas: list[float],
                  gate_codes: list[int]) -> np.ndarray:
    n = len(thetas)
    g = np.empty(n, dtype=np.float64)
    for k in range(n):
        tp = list(thetas)
        tp[k] += SHIFT
        tm = list(thetas)
        tm[k] -= SHIFT
        ep = float(cudaq.observe(kernel, H, tp, gate_codes).expectation())
        em = float(cudaq.observe(kernel, H, tm, gate_codes).expectation())
        g[k] = 0.5 * (ep - em)
    return g


def empirical_fisher(grads: np.ndarray) -> np.ndarray:
    return grads.T @ grads / grads.shape[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--qubits", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    p.add_argument("--samples", type=int, default=120)
    p.add_argument("--mode", choices=["pure", "hybrid", "both"], default="both")
    p.add_argument("--hybrid-scale", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target", default="nvidia")
    p.add_argument("--log-dir", default="runs/bp_fisher_" +
                   datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_f = open(log_dir / "fisher_metrics.csv", "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["mode", "n_qubits", "trace_F", "lambda_max",
                    "lambda_min", "effective_rank", "n_samples"])

    print(f"target  : {cudaq.get_target().name}")
    print(f"qubits  : {args.qubits}    samples : {args.samples}")
    print(f"mode    : {args.mode}\n")
    print(f"empirical Fisher  F_ij = (1/N) sum_s  (dE/dtheta_i)_s  (dE/dtheta_j)_s\n")

    for n_qubits in args.qubits:
        kernel = make_random_ansatz(n_qubits)
        H = make_global_z_observable(n_qubits)

        for label, mode_active in (("pure",   args.mode in ("pure", "both")),
                                    ("hybrid", args.mode in ("hybrid", "both"))):
            if not mode_active:
                continue
            grads = np.empty((args.samples, n_qubits), dtype=np.float64)
            for s in range(args.samples):
                gc = [int(x) for x in rng.integers(0, 3, n_qubits)]
                if label == "pure":
                    th = rng.uniform(0.0, math.pi, n_qubits).tolist()
                else:
                    mlp = SmallMLP(n_qubits, scale=args.hybrid_scale)
                    th = [float(x) for x in mlp().tolist()]
                grads[s] = full_gradient(kernel, H, th, gc)

            F = empirical_fisher(grads)
            eigvals = np.linalg.eigvalsh(F)
            eigvals = np.clip(eigvals, 0.0, None)
            tr_F = float(eigvals.sum())
            lam_max = float(eigvals.max())
            lam_min = float(eigvals.min())
            eff_rank = float(np.exp(-np.sum(
                (eigvals / max(tr_F, 1e-30)) *
                np.log(eigvals / max(tr_F, 1e-30) + 1e-30)
            )))
            csv_w.writerow([label, n_qubits, tr_F, lam_max, lam_min,
                            eff_rank, args.samples])
            print(f"[{label:<6}] n={n_qubits}    "
                  f"Tr(F)={tr_F:.4e}    lambda_max={lam_max:.4e}    "
                  f"lambda_min={lam_min:.4e}    eff_rank={eff_rank:.2f}")
            np.save(log_dir / f"F_{label}_n{n_qubits}.npy", F)
            np.save(log_dir / f"eigvals_{label}_n{n_qubits}.npy", eigvals)

        csv_f.flush()

    csv_f.close()
    print(f"\nlogs : {log_dir / 'fisher_metrics.csv'}")
    print(f"matrices saved per (mode, n_qubits) under {log_dir}")


if __name__ == "__main__":
    main()
