from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cudaq
import numpy as np

from qubo_qaoa import (
    knapsack_problem, knapsack_qubo, qubo_to_ising,
    make_qaoa_kernel, build_kernel_args, linear_schedule,
)


def linear_params(p: int):
    g, b = linear_schedule(p)
    return np.array(list(g) + list(b), dtype=np.float64)


def load_params(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 1 or arr.size % 2 != 0:
        raise SystemExit(f"params file must be 1-D with even length, "
                         f"got shape {arr.shape}")
    return arr


def qaoa_qiskit(params: np.ndarray, h, J, n_qubits: int,
                normalise: bool = True, name: str = "QAOA"):
    from qiskit import QuantumCircuit
    p = params.size // 2
    gammas = params[:p].tolist()
    betas  = params[p:].tolist()

    h_idx, h_val, j_a, j_b, j_val = build_kernel_args(h, J, normalise=normalise)

    qc = QuantumCircuit(n_qubits, name=name)
    for i in range(n_qubits):
        qc.h(i)
    for layer in range(p):
        for k in range(len(h_idx)):
            qc.rz(2.0 * gammas[layer] * h_val[k], h_idx[k])
        for k in range(len(j_a)):
            qc.cx(j_a[k], j_b[k])
            qc.rz(2.0 * gammas[layer] * j_val[k], j_b[k])
            qc.cx(j_a[k], j_b[k])
        for i in range(n_qubits):
            qc.rx(-2.0 * betas[layer], i)
        qc.barrier()
    return qc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pure", "hybrid", "both"],
                   default="pure")
    p.add_argument("--params-file", default=None,
                   help="(hybrid|both) path to params_final.npy from qubo_qaoa_hybrid")
    p.add_argument("--layers", type=int, default=10,
                   help="(pure only) number of QAOA layers; ignored if --params-file is provided")
    p.add_argument("--lambd", type=float, default=2.0)
    p.add_argument("--format", choices=["ascii", "mpl", "qasm"], default="mpl")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--target", default="nvidia")
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    values, weights, max_w = knapsack_problem()
    Q, offset_q, n_items, n_slack = knapsack_qubo(values, weights, max_w, args.lambd)
    n_qubits = n_items + n_slack
    h, J, _ = qubo_to_ising(Q, offset_q)

    runs: list[tuple[str, np.ndarray]] = []
    if args.mode in ("pure", "both"):
        runs.append(("pure_linear", linear_params(args.layers)))
    if args.mode in ("hybrid", "both"):
        if args.params_file is None:
            sys.exit("--mode hybrid|both requires --params-file")
        learned = load_params(Path(args.params_file))
        runs.append(("hybrid_learned", learned))
        if args.mode == "both" and runs[0][1].size != learned.size:
            print(f"# resizing pure schedule to match hybrid: {runs[0][1].size} -> {learned.size}")
            runs[0] = ("pure_linear", linear_params(learned.size // 2))

    h_idx, h_val_n, j_a, j_b, j_val_n = build_kernel_args(h, J, normalise=True)

    for tag, params in runs:
        p_layers = params.size // 2
        if args.format == "ascii":
            kernel = make_qaoa_kernel(n_qubits)
            gammas = params[:p_layers].tolist()
            betas  = params[p_layers:].tolist()
            text = cudaq.draw(kernel, gammas, betas,
                              h_idx, h_val_n, j_a, j_b, j_val_n)
            out = out_dir / f"qubo_{tag}_circuit.txt"
            out.write_text(text)
            print(f"wrote {out}    ({p_layers} layers, {n_qubits} qubits)")
            continue

        qc = qaoa_qiskit(params, h, J, n_qubits, normalise=True,
                         name=f"QAOA-{tag}-p{p_layers}")

        if args.format == "qasm":
            try:
                text = qc.qasm()
            except AttributeError:
                from qiskit import qasm2
                text = qasm2.dumps(qc)
            out = out_dir / f"qubo_{tag}_circuit.qasm"
            out.write_text(text)
            print(f"wrote {out}")
            continue

        import matplotlib
        matplotlib.use("Agg")
        out = out_dir / f"qubo_{tag}_circuit.png"
        fig = qc.draw(output="mpl", fold=70, scale=0.85)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"wrote {out}    ({p_layers} layers, {n_qubits} qubits)")


if __name__ == "__main__":
    main()
