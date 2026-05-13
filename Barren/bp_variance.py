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
import torch.nn as nn


INIT_ANGLE = math.pi / 4
SHIFT = math.pi / 2


def make_random_ansatz(n_qubits: int):
    init_angle = INIT_ANGLE

    @cudaq.kernel
    def ansatz(thetas: list[float], gate_codes: list[int]):
        q = cudaq.qvector(n_qubits)
        for i in range(n_qubits):
            ry(init_angle, q[i])
        for i in range(n_qubits):
            code = gate_codes[i]
            theta = thetas[i]
            if code == 0:
                rx(theta, q[i])
            elif code == 1:
                ry(theta, q[i])
            else:
                rz(theta, q[i])
        for i in range(n_qubits - 1):
            z.ctrl(q[i], q[i + 1])
    return ansatz


def make_global_z_observable(n_qubits: int):
    H = cudaq.spin.z(0)
    for i in range(1, n_qubits):
        H = H * cudaq.spin.z(i)
    return H


def grad_last_param(kernel, H, thetas, gate_codes) -> float:
    tp = list(thetas)
    tp[-1] += SHIFT
    tm = list(thetas)
    tm[-1] -= SHIFT
    ep = float(cudaq.observe(kernel, H, tp, gate_codes).expectation())
    em = float(cudaq.observe(kernel, H, tm, gate_codes).expectation())
    return 0.5 * (ep - em)


class SmallMLP(nn.Module):
    def __init__(self, n_qubits: int, hidden: int = 32, scale: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_qubits),
        )
        with torch.no_grad():
            self.net[-1].weight.mul_(scale)
            self.net[-1].bias.zero_()

    def forward(self) -> np.ndarray:
        with torch.no_grad():
            return self.net(torch.zeros(1)).cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--qubits", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--mode", choices=["pure", "hybrid", "both"], default="both")
    p.add_argument("--hybrid-scale", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target", default="nvidia")
    p.add_argument("--log-dir", default="runs/bp_" +
                   datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_f = open(log_dir / "metrics.csv", "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["mode", "n_qubits", "variance", "mean", "n_samples"])

    print(f"target  : {cudaq.get_target().name}")
    print(f"qubits  : {args.qubits}    samples : {args.samples}")
    print(f"mode    : {args.mode}    hybrid_scale : {args.hybrid_scale}\n")
    print(f"observable : H = Z_0 Z_1 ... Z_{{n-1}}   (global; barren-plateau-prone)")
    print(f"init layer : RY(pi/4) on each qubit")
    print(f"ansatz     : random R{{x,y,z}} on each qubit + linear CZ ladder\n")

    for n_qubits in args.qubits:
        kernel = make_random_ansatz(n_qubits)
        H = make_global_z_observable(n_qubits)

        if args.mode in ("pure", "both"):
            grads = np.empty(args.samples)
            for s in range(args.samples):
                gc = [int(x) for x in rng.integers(0, 3, n_qubits)]
                th = rng.uniform(0.0, math.pi, n_qubits).tolist()
                grads[s] = grad_last_param(kernel, H, th, gc)
            var = float(np.var(grads))
            mean = float(np.mean(grads))
            csv_w.writerow(["pure", n_qubits, var, mean, args.samples])
            print(f"[pure]    n={n_qubits}    Var={var:.6e}    mean={mean:+.4e}")

        if args.mode in ("hybrid", "both"):
            grads = np.empty(args.samples)
            for s in range(args.samples):
                mlp = SmallMLP(n_qubits, scale=args.hybrid_scale)
                gc = [int(x) for x in rng.integers(0, 3, n_qubits)]
                th = [float(x) for x in mlp().tolist()]
                grads[s] = grad_last_param(kernel, H, th, gc)
            var = float(np.var(grads))
            mean = float(np.mean(grads))
            csv_w.writerow(["hybrid", n_qubits, var, mean, args.samples])
            print(f"[hybrid]  n={n_qubits}    Var={var:.6e}    mean={mean:+.4e}")

        csv_f.flush()

    csv_f.close()
    print(f"\nlogs : {log_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
