from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cudaq
import numpy as np
import torch

from qbackprop import (
    torch_ansatz, torch_expectation,
    _cnot_full, _global_z_matrix,
    make_cudaq_ansatz, cudaq_global_z, _CudaQObsParamShift,
)


def time_torch(n_qubits: int, n_layers: int, reps: int = 3) -> tuple[float, float]:
    n_params = 3 * n_qubits * n_layers
    thetas = torch.randn(n_params, dtype=torch.float64, requires_grad=True)
    H = _global_z_matrix(n_qubits)
    cnots = [_cnot_full(q, (q + 1) % n_qubits, n_qubits) for q in range(n_qubits)]

    def fwd():
        with torch.no_grad():
            s = torch_ansatz(thetas, n_qubits, n_layers, cnots)
            return torch_expectation(s, H)

    def fwd_bwd():
        if thetas.grad is not None:
            thetas.grad = None
        s = torch_ansatz(thetas, n_qubits, n_layers, cnots)
        e = torch_expectation(s, H)
        e.backward()
        return e

    fwd_times = []
    bwd_times = []
    for _ in range(reps):
        t0 = time.time(); fwd();      fwd_times.append(time.time() - t0)
        t0 = time.time(); fwd_bwd();  bwd_times.append(time.time() - t0)
    return min(fwd_times), min(bwd_times)


def time_cudaq(n_qubits: int, n_layers: int, reps: int = 3) -> tuple[float, float]:
    n_params = 3 * n_qubits * n_layers
    thetas = torch.randn(n_params, dtype=torch.float64, requires_grad=True)
    kernel = make_cudaq_ansatz(n_qubits, n_layers)
    H = cudaq_global_z(n_qubits)

    def fwd():
        with torch.no_grad():
            return _CudaQObsParamShift.apply(thetas, kernel, H)

    def fwd_bwd():
        if thetas.grad is not None:
            thetas.grad = None
        e = _CudaQObsParamShift.apply(thetas, kernel, H)
        e.backward()
        return e

    fwd_times = []
    bwd_times = []
    for _ in range(reps):
        t0 = time.time(); fwd();      fwd_times.append(time.time() - t0)
        t0 = time.time(); fwd_bwd();  bwd_times.append(time.time() - t0)
    return min(fwd_times), min(bwd_times)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--qubits", type=int, default=4)
    p.add_argument("--layers", type=int, nargs="+",
                   default=[1, 2, 3, 5, 8, 12, 15, 20])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--target", default="nvidia")
    p.add_argument("--log-dir", default="runs/qbp_" +
                   datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    print(f"target  : {cudaq.get_target().name}")
    print(f"qubits  : {args.qubits}    layers sweep : {args.layers}\n")

    log_dir = Path(args.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    csv_f = open(log_dir / "bench.csv", "w", newline="")
    cw = csv.writer(csv_f)
    cw.writerow(["backend", "n_layers", "n_params",
                 "forward_s", "fwd_plus_bwd_s", "backward_s"])

    print(f"{'backend':<8} {'L':>3} {'p':>5} {'fwd (s)':>12} {'fwd+bwd (s)':>16} {'bwd (s)':>12}")
    print("-" * 64)
    for L in args.layers:
        n_p = 3 * args.qubits * L
        f_t, fb_t = time_torch(args.qubits, L, reps=args.reps)
        b_t = fb_t - f_t
        cw.writerow(["torch", L, n_p, f_t, fb_t, b_t])
        print(f"{'torch':<8} {L:>3d} {n_p:>5d} {f_t:>12.4f} {fb_t:>16.4f} {b_t:>12.4f}")

        f_c, fb_c = time_cudaq(args.qubits, L, reps=args.reps)
        b_c = fb_c - f_c
        cw.writerow(["cudaq", L, n_p, f_c, fb_c, b_c])
        print(f"{'cudaq':<8} {L:>3d} {n_p:>5d} {f_c:>12.4f} {fb_c:>16.4f} {b_c:>12.4f}")
        csv_f.flush()

    csv_f.close()
    print(f"\nlogs : {log_dir / 'bench.csv'}")


if __name__ == "__main__":
    main()
