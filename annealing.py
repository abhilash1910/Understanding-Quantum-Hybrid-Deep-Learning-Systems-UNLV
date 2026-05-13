from __future__ import annotations

import argparse
from typing import List, Tuple

import cudaq
import numpy as np


N_QUBITS = 4
EDGES: List[Tuple[int, int]] = [(0, 1), (1, 2), (2, 3)]
J_COUPLINGS: List[float] = [1.0, 1.0, 1.0]
H_BIASES: List[float] = [0.0, 0.0, 0.0, 0.0]


def make_anneal_kernel(n_qubits: int, n_steps: int):
    @cudaq.kernel
    def anneal(coupling_angles: list[float],
               field_angles:    list[float],
               driver_angles:   list[float],
               edges_flat:      list[int]):
        q = cudaq.qvector(n_qubits)
        for i in range(n_qubits):
            h(q[i])
        n_edges = len(edges_flat) // 2
        for step in range(n_steps):
            for e in range(n_edges):
                a = edges_flat[2 * e]
                b = edges_flat[2 * e + 1]
                x.ctrl(q[a], q[b])
                rz(2.0 * coupling_angles[step * n_edges + e], q[b])
                x.ctrl(q[a], q[b])
            for i in range(n_qubits):
                rz(2.0 * field_angles[step * n_qubits + i], q[i])
            for i in range(n_qubits):
                rx(2.0 * driver_angles[step * n_qubits + i], q[i])
    return anneal


def build_angles(schedule: List[float], dt: float):
    coupling, field, driver = [], [], []
    for s in schedule:
        for J in J_COUPLINGS:
            coupling.append(float(s * J * dt))
        for h_val in H_BIASES:
            field.append(float(s * h_val * dt))
        for _ in range(N_QUBITS):
            driver.append(float((1.0 - s) * dt))
    return coupling, field, driver


def problem_hamiltonian():
    op = J_COUPLINGS[0] * cudaq.spin.z(EDGES[0][0]) * cudaq.spin.z(EDGES[0][1])
    for k in range(1, len(EDGES)):
        i, j = EDGES[k]
        op += J_COUPLINGS[k] * cudaq.spin.z(i) * cudaq.spin.z(j)
    for i, h_val in enumerate(H_BIASES):
        if h_val != 0.0:
            op += h_val * cudaq.spin.z(i)
    return op


def classical_ground_state():
    Z = np.array([[1.0, 0.0], [0.0, -1.0]])
    I = np.eye(2)
    H = np.zeros((2 ** N_QUBITS, 2 ** N_QUBITS))
    for (i, j), J in zip(EDGES, J_COUPLINGS):
        op = np.array([[1.0]])
        for q in range(N_QUBITS):
            op = np.kron(op, Z if q in (i, j) else I)
        H += J * op
    for i, h_val in enumerate(H_BIASES):
        if h_val == 0.0:
            continue
        op = np.array([[1.0]])
        for q in range(N_QUBITS):
            op = np.kron(op, Z if q == i else I)
        H += h_val * op
    eigvals, eigvecs = np.linalg.eigh(H)
    gs_energy = float(eigvals[0])
    gs_states = []
    for k in range(len(eigvals)):
        if abs(eigvals[k] - gs_energy) > 1e-6:
            continue
        for b in range(2 ** N_QUBITS):
            if abs(eigvecs[b, k]) > 0.5:
                gs_states.append(format(b, f"0{N_QUBITS}b"))
    return gs_energy, sorted(set(gs_states))


def _count(counts, key: str) -> int:
    try:
        return int(counts.count(key))
    except Exception:
        try:
            return int(counts[key])
        except Exception:
            for k, v in counts.items():
                if k == key:
                    return int(v)
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--time", type=float, default=10.0)
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--target", default="nvidia")
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")

    edges_flat = [q for e in EDGES for q in e]
    schedule = [k / (args.steps - 1) for k in range(args.steps)]
    dt = args.time / args.steps
    coupling, field, driver = build_angles(schedule, dt)

    gs_energy, gs_states = classical_ground_state()
    print(f"target  : {cudaq.get_target().name}")
    print(f"qubits  : {N_QUBITS}")
    print(f"steps   : {args.steps}    T = {args.time}    dt = {dt:.4f}")
    print(f"GS energy (classical): {gs_energy:.4f}")
    print(f"GS bitstrings        : {gs_states}")
    print()

    kernel = make_anneal_kernel(N_QUBITS, args.steps)

    counts = cudaq.sample(kernel, coupling, field, driver, edges_flat,
                          shots_count=args.shots)
    print(f"top measurement outcomes ({args.shots} shots):")
    items = sorted(((k, v) for k, v in counts.items()),
                   key=lambda x: -x[1])[:8]
    for bitstr, n in items:
        marker = "   <-- ground state" if bitstr in gs_states else ""
        print(f"  {bitstr}   {n:5d}   ({100 * n / args.shots:5.1f} %){marker}")

    p_gs = sum(_count(counts, s) for s in gs_states) / args.shots
    print(f"\nP(ground state)    = {p_gs:.4f}")

    H_obs = problem_hamiltonian()
    res = cudaq.observe(kernel, H_obs, coupling, field, driver, edges_flat)
    e_final = float(res.expectation())
    print(f"<H_problem>_final  = {e_final:.4f}")
    print(f"residual energy    = {e_final - gs_energy:.4f}")


if __name__ == "__main__":
    main()
