#Knapsack

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Dict, List, Tuple

import cudaq
import numpy as np


def knapsack_problem():
    items_values = [8, 47, 10, 5, 16]
    items_weight = [3, 11, 14, 19, 5]
    maximum_weight = 26
    return items_values, items_weight, maximum_weight


def knapsack_qubo(values: List[int], weights: List[int], max_w: int,
                  lambd: float = 2.0):
    n_items = len(values)
    n_slack = int(np.floor(np.log2(max_w))) + 1
    n = n_items + n_slack
    weights_full = list(weights) + [2 ** k for k in range(n_slack)]

    Q = np.zeros((n, n))
    for i in range(n_items):
        Q[i, i] = -values[i]

    for i in range(n):
        Q[i, i] += lambd * weights_full[i] * (weights_full[i] - 2 * max_w)
        for j in range(i + 1, n):
            Q[i, j] += 2 * lambd * weights_full[i] * weights_full[j]
    offset = lambd * max_w ** 2
    return Q, offset, n_items, n_slack


def qubo_to_ising(Q: np.ndarray, offset: float):
    n = len(Q)
    h: Dict[int, float] = defaultdict(float)
    J: Dict[Tuple[int, int], float] = defaultdict(float)
    new_offset = float(offset)
    for i in range(n):
        h[i] -= Q[i, i] / 2
        new_offset += Q[i, i] / 2
        for j in range(i + 1, n):
            J[(i, j)] += Q[i, j] / 4
            h[i] -= Q[i, j] / 4
            h[j] -= Q[i, j] / 4
            new_offset += Q[i, j] / 4
    return dict(h), dict(J), new_offset


def make_qaoa_kernel(n_qubits: int):
    @cudaq.kernel
    def qaoa(gammas: list[float],
             betas:  list[float],
             h_idx:  list[int],
             h_val:  list[float],
             j_a:    list[int],
             j_b:    list[int],
             j_val:  list[float]):
        q = cudaq.qvector(n_qubits)
        for i in range(n_qubits):
            h(q[i])
        n_layers = len(gammas)
        n_h = len(h_idx)
        n_j = len(j_a)
        for layer in range(n_layers):
            for k in range(n_h):
                rz(2.0 * gammas[layer] * h_val[k], q[h_idx[k]])
            for k in range(n_j):
                x.ctrl(q[j_a[k]], q[j_b[k]])
                rz(2.0 * gammas[layer] * j_val[k], q[j_b[k]])
                x.ctrl(q[j_a[k]], q[j_b[k]])
            for i in range(n_qubits):
                rx(-2.0 * betas[layer], q[i])
    return qaoa


def cost_observable(h: Dict[int, float], J: Dict[Tuple[int, int], float]):
    op = None
    for i, hi in h.items():
        term = float(hi) * cudaq.spin.z(int(i))
        op = term if op is None else op + term
    for (i, j), Jij in J.items():
        term = float(Jij) * cudaq.spin.z(int(i)) * cudaq.spin.z(int(j))
        op = term if op is None else op + term
    return op


def build_kernel_args(h: Dict[int, float], J: Dict[Tuple[int, int], float],
                      normalise: bool = True):
    h_idx = [int(i) for i in h.keys()]
    h_val = [float(v) for v in h.values()]
    j_a = [int(i) for (i, _) in J.keys()]
    j_b = [int(j) for (_, j) in J.keys()]
    j_val = [float(v) for v in J.values()]
    if normalise:
        wmax = max(
            max((abs(v) for v in h_val), default=1.0),
            max((abs(v) for v in j_val), default=1.0),
        )
        if wmax > 0:
            h_val = [v / wmax for v in h_val]
            j_val = [v / wmax for v in j_val]
    return h_idx, h_val, j_a, j_b, j_val


def linear_schedule(p: int):
    gammas = list(np.linspace(0.0, 1.0, p))
    betas  = list(np.linspace(1.0, 0.0, p))
    return gammas, betas


def sum_w(bitstr: str, weights: List[int]) -> int:
    return sum(w for ch, w in zip(bitstr, weights) if ch == "1")


def sum_v(bitstr: str, values: List[int]) -> int:
    return sum(v for ch, v in zip(bitstr, values) if ch == "1")


def brute_force_optimum(values, weights, max_w):
    n = len(values)
    best_v, best_str = 0, "0" * n
    for case in range(2 ** n):
        bs = format(case, f"0{n}b")
        if sum_w(bs, weights) <= max_w:
            v = sum_v(bs, values)
            if v > best_v:
                best_v = v
                best_str = bs
    return best_str, best_v, sum_w(best_str, weights)


def report(counts, n_items: int, values, weights, max_w, top_k: int = 5):
    valid = []
    for bitstr, n in counts.items():
        item_str = bitstr[:n_items]
        w = sum_w(item_str, weights)
        if w <= max_w:
            valid.append((bitstr, int(n), sum_v(item_str, values), w))
    valid.sort(key=lambda x: -x[2])

    print(f"\nValid solutions found: {sum(c for *_, c in [(bs, n, v, w) for bs, n, v, w in valid])}/"
          f"{sum(int(n) for _, n in counts.items())}")
    print(f"Top {top_k} valid solutions (sorted by value):")
    for bs, n, v, w in valid[:top_k]:
        item_str = bs[:n_items]
        taken = [i for i, c in enumerate(item_str) if c == "1"]
        print(f"  {bs}   count={n:4d}   value={v:3d}   weight={w:3d}   items={taken}")
    return valid


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=10)
    p.add_argument("--shots", type=int, default=5000)
    p.add_argument("--lambd", type=float, default=2.0)
    p.add_argument("--target", default="nvidia")
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")

    values, weights, max_w = knapsack_problem()
    Q, offset_q, n_items, n_slack = knapsack_qubo(values, weights, max_w, args.lambd)
    n_qubits = n_items + n_slack
    h, J, offset = qubo_to_ising(Q, offset_q)

    gammas, betas = linear_schedule(args.layers)
    h_idx, h_val_n, j_a, j_b, j_val_n = build_kernel_args(h, J, normalise=True)

    kernel = make_qaoa_kernel(n_qubits)

    print(f"target  : {cudaq.get_target().name}")
    print(f"qubits  : {n_qubits} ({n_items} items + {n_slack} slack)")
    print(f"layers  : {args.layers}    shots : {args.shots}    lambd : {args.lambd}")
    print(f"items   : values={values}   weights={weights}   max W={max_w}")

    bf_str, bf_v, bf_w = brute_force_optimum(values, weights, max_w)
    print(f"\nBrute-force optimum : {bf_str}    value={bf_v}    weight={bf_w}")

    counts = cudaq.sample(kernel, gammas, betas,
                          h_idx, h_val_n, j_a, j_b, j_val_n,
                          shots_count=args.shots)

    valid = report(counts, n_items, values, weights, max_w)

    p_opt = sum(int(n) for bs, n, v, w in valid
                if bs[:n_items] == bf_str) / args.shots
    print(f"\nP(brute-force optimum) = {p_opt:.4f}")


if __name__ == "__main__":
    main()
