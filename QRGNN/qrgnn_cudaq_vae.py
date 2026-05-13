from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime
from pathlib import Path
from typing import List

import cudaq
import numpy as np
import scipy.linalg


QUBIT_NUMBER  = 4
N_TIMES       = 15
MAX_TIME      = 0.1
TROTTER_STEP  = 0.01
STEPS         = 300
LR            = 0.5
FD_EPS        = 1e-3

TARGET_WEIGHTS: List[float] = [0.56, 1.24, 1.67, -0.79]
TARGET_BIAS:    List[float] = [-1.44, -1.43, 1.18, -0.93]
ISING_EDGES:    List[tuple] = [(0, 1), (0, 3), (1, 2), (2, 3)]

GUESS_EDGES: List[tuple] = [
    (i, j) for i in range(QUBIT_NUMBER) for j in range(i + 1, QUBIT_NUMBER)
]
N_W = len(GUESS_EDGES)
EDGES_FLAT: List[int] = [q for e in GUESS_EDGES for q in e]

LOW_ENERGY_STATE = np.array([
    -0.054661080280306085 + 0.016713907320174026j,
     0.122900036564895450 - 0.037585005911098220j,
     0.364933796644000500 - 0.111588635966574550j,
    -0.820517573262709400 + 0.250932319670928770j,
     0.010369790825776609 - 0.003170638726268600j,
    -0.023315449785447210 + 0.007129899300113728j,
    -0.069231839496945460 + 0.021168434410371300j,
     0.155660948632838360 - 0.047602019162855080j,
     0.014520590919500158 - 0.004441887836078486j,
    -0.032648113364535575 + 0.009988590222879195j,
    -0.096943828111371870 + 0.029655794576205360j,
     0.217968614856527470 - 0.066687766584110190j,
    -0.002754711213501325 + 0.000842628932265290j,
     0.006193695872468649 - 0.001894841896939060j,
     0.018391279795405405 - 0.005625722994009138j,
    -0.041350974715649635 + 0.012650711602265649j,
], dtype=np.complex128)


def make_hamiltonian(n: int, edges, weights, bias) -> np.ndarray:
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    I = np.eye(2, dtype=complex)
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for w, (i, j) in zip(weights, edges):
        op = np.array([[1.0]], dtype=complex)
        for q in range(n):
            op = np.kron(op, Z if q in (i, j) else I)
        H += w * op
    for k in range(n):
        z_op = np.array([[1.0]], dtype=complex)
        x_op = np.array([[1.0]], dtype=complex)
        for q in range(n):
            z_op = np.kron(z_op, Z if q == k else I)
            x_op = np.kron(x_op, X if q == k else I)
        H += bias[k] * z_op + x_op
    return H


TARGET_H = make_hamiltonian(QUBIT_NUMBER, ISING_EDGES, TARGET_WEIGHTS, TARGET_BIAS)


def time_evolved_state(t: float) -> np.ndarray:
    return scipy.linalg.expm(-1j * TARGET_H * t) @ LOW_ENERGY_STATE


@cudaq.kernel
def qgrnn_kernel(joint_state: list[complex],
                 weights: list[float],
                 bias: list[float],
                 layer_count: int,
                 edges_flat: list[int],
                 n_qubits: int,
                 trotter_step: float):
    q = cudaq.qvector(joint_state)
    c = cudaq.qubit()

    n_edges = len(edges_flat) // 2
    for layer in range(layer_count):
        for e in range(n_edges):
            a = edges_flat[2 * e]     + n_qubits
            b = edges_flat[2 * e + 1] + n_qubits
            x.ctrl(q[a], q[b])
            rz(2.0 * weights[e] * trotter_step, q[b])
            x.ctrl(q[a], q[b])
        for i in range(n_qubits):
            rz(2.0 * bias[i] * trotter_step, q[i + n_qubits])
        for i in range(n_qubits):
            rx(2.0 * trotter_step, q[i + n_qubits])

    h(c)
    for i in range(n_qubits):
        swap.ctrl(c, q[i], q[i + n_qubits])
    h(c)


def fidelity_at_time(weights: np.ndarray, bias: np.ndarray, t: float) -> float:
    ev_state = time_evolved_state(t)
    joint = np.kron(ev_state, LOW_ENERGY_STATE).astype(np.complex128)
    depth = int(t / TROTTER_STEP)
    obs = cudaq.spin.z(2 * QUBIT_NUMBER)
    res = cudaq.observe(
        qgrnn_kernel, obs,
        joint.tolist(),
        weights.tolist(), bias.tolist(),
        depth, EDGES_FLAT, QUBIT_NUMBER, TROTTER_STEP,
    )
    return float(res.expectation())


def cost(params: np.ndarray, sample_times: np.ndarray) -> float:
    w = params[:N_W]
    b = params[N_W:]
    return -float(np.mean([fidelity_at_time(w, b, t) for t in sample_times]))


def fd_grad(params: np.ndarray, sample_times: np.ndarray,
            f0: float, eps: float = FD_EPS) -> np.ndarray:
    g = np.zeros_like(params)
    for i in range(len(params)):
        p_plus = params.copy()
        p_plus[i] += eps
        g[i] = (cost(p_plus, sample_times) - f0) / eps
    return g


class Adam:
    def __init__(self, lr=0.5, b1=0.9, b2=0.99, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def report_final(params: np.ndarray) -> None:
    target_set = {tuple(sorted(e)) for e in ISING_EDGES}
    edge_w, noedge_w = [], []
    for i, e in enumerate(GUESS_EDGES):
        (edge_w if tuple(sorted(e)) in target_set else noedge_w).append(params[i])

    print("\n=== Final results ===")
    print(f"{'Target':<12}{'Learned':<12}")
    print("-" * 24, "weights")
    for tgt, lrn in zip(TARGET_WEIGHTS, edge_w):
        print(f"{tgt:<12.4f}{lrn:<12.4f}")
    print("-" * 24, "bias")
    for tgt, lrn in zip(TARGET_BIAS, params[N_W:]):
        print(f"{tgt:<12.4f}{lrn:<12.4f}")
    print(f"\nNon-existing edge weights (should approach 0):")
    for w in noedge_w:
        print(f"  {w:+.6f}")


def _setup_logging(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "metrics.csv"
    csv_f = open(csv_path, "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["step", "cost", "weight_l2_err", "bias_l2_err"])
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(run_dir / "tb"))
    except Exception:
        tb = None
    return csv_f, csv_w, tb


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--target", default="nvidia")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--print-every", type=int, default=5)
    p.add_argument("--log-dir", default="runs/qgrnn_" +
                   datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    rng = np.random.default_rng(args.seed)

    weights0 = rng.random(N_W) - 0.5
    bias0 = rng.random(QUBIT_NUMBER) - 0.5
    params = np.concatenate([weights0, bias0])

    target_set = {tuple(sorted(e)) for e in ISING_EDGES}
    edge_idx = [i for i, e in enumerate(GUESS_EDGES)
                if tuple(sorted(e)) in target_set]
    target_w_full = np.zeros(N_W)
    for k, idx in enumerate(edge_idx):
        target_w_full[idx] = TARGET_WEIGHTS[k]
    target_b = np.array(TARGET_BIAS)

    print(f"target  : {cudaq.get_target().name}")
    print(f"qubits  : {2 * QUBIT_NUMBER + 1}")
    print(f"params  : {len(params)} ({N_W} weights + {QUBIT_NUMBER} biases)")
    print(f"log dir : {args.log_dir}")
    print(f"init w  : {np.round(weights0, 4).tolist()}")
    print(f"init b  : {np.round(bias0, 4).tolist()}")
    print(f"target w: {TARGET_WEIGHTS}")
    print(f"target b: {TARGET_BIAS}\n")

    run_dir = Path(args.log_dir)
    csv_f, csv_w, tb = _setup_logging(run_dir)

    optim = Adam(lr=args.lr)
    try:
        for step in range(args.steps):
            sample_times = rng.random(N_TIMES) * MAX_TIME
            c = cost(params, sample_times)
            g = fd_grad(params, sample_times, f0=c)
            params = optim.step(params, g)

            w = params[:N_W]
            b = params[N_W:]
            w_err = float(np.linalg.norm(w - target_w_full))
            b_err = float(np.linalg.norm(b - target_b))

            csv_w.writerow([step, float(c), w_err, b_err])
            csv_f.flush()
            if tb is not None:
                tb.add_scalar("loss/cost", float(c), step)
                tb.add_scalar("loss/weight_l2_err", w_err, step)
                tb.add_scalar("loss/bias_l2_err", b_err, step)

            if step % args.print_every == 0:
                print(f"step {step:4d}  cost={c:+.6f}  "
                      f"|w-w*|={w_err:.4f}  |b-b*|={b_err:.4f}")
    finally:
        csv_f.close()
        if tb is not None:
            tb.close()

    report_final(params)
    np.save(run_dir / "final_params.npy", params)
    print(f"\nlogs:    {run_dir / 'metrics.csv'}")
    print(f"tb:      {run_dir / 'tb'}")
    print(f"params:  {run_dir / 'final_params.npy'}")


if __name__ == "__main__":
    main()
