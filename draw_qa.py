from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cudaq
import numpy as np

from annealing import (
    N_QUBITS, EDGES, J_COUPLINGS, H_BIASES,
    make_anneal_kernel, build_angles,
)


def linear_schedule(n_steps: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n_steps)


def load_schedule(path: Path) -> np.ndarray:
    s = np.load(path)
    if s.ndim != 1:
        raise SystemExit(f"schedule file must be 1-D, got shape {s.shape}")
    return s


def qa_qiskit(schedule: np.ndarray, total_time: float, name: str = "QA"):
    from qiskit import QuantumCircuit
    n = N_QUBITS
    n_steps = len(schedule)
    dt = total_time / n_steps

    qc = QuantumCircuit(n, name=name)
    for i in range(n):
        qc.h(i)

    for k, s in enumerate(schedule):
        for (i, j), J in zip(EDGES, J_COUPLINGS):
            angle = 2.0 * float(s) * J * dt
            qc.cx(i, j)
            qc.rz(angle, j)
            qc.cx(i, j)
        for i, h_val in enumerate(H_BIASES):
            if h_val != 0.0:
                qc.rz(2.0 * float(s) * h_val * dt, i)
        for i in range(n):
            qc.rx(2.0 * (1.0 - float(s)) * dt, i)
        qc.barrier()
    return qc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pure", "hybrid", "both"],
                   default="pure")
    p.add_argument("--schedule-file", default=None,
                   help="(hybrid) path to schedule_final.npy from qa_hybrid")
    p.add_argument("--steps", type=int, default=5,
                   help="Trotter step count for the picture (small for readability)")
    p.add_argument("--time", type=float, default=10.0)
    p.add_argument("--format", choices=["ascii", "mpl", "qasm"], default="mpl")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--target", default="nvidia")
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    schedules: list[tuple[str, np.ndarray]] = []
    if args.mode in ("pure", "both"):
        schedules.append(("pure_linear", linear_schedule(args.steps)))
    if args.mode in ("hybrid", "both"):
        if args.schedule_file is None:
            sys.exit("--mode hybrid|both requires --schedule-file")
        s = load_schedule(Path(args.schedule_file))
        if len(s) != args.steps:
            print(f"# note: schedule file has {len(s)} steps; "
                  f"setting --steps {len(s)} to match")
            args.steps = len(s)
        schedules.append(("hybrid_learned", s))

    edges_flat = [q for e in EDGES for q in e]

    for tag, sched in schedules:
        if args.format == "ascii":
            kernel = make_anneal_kernel(N_QUBITS, len(sched))
            dt = args.time / len(sched)
            coupling, field, driver = build_angles(sched.tolist(), dt)
            text = cudaq.draw(kernel, coupling, field, driver, edges_flat)
            out = out_dir / f"qa_{tag}_circuit.txt"
            out.write_text(text)
            print(f"wrote {out}")
            print(text[:1500])
            continue

        qc = qa_qiskit(sched, args.time, name=f"QA-{tag}")

        if args.format == "qasm":
            try:
                text = qc.qasm()
            except AttributeError:
                from qiskit import qasm2
                text = qasm2.dumps(qc)
            out = out_dir / f"qa_{tag}_circuit.qasm"
            out.write_text(text)
            print(f"wrote {out}")
            continue

        import matplotlib
        matplotlib.use("Agg")
        out = out_dir / f"qa_{tag}_circuit.png"
        fig = qc.draw(output="mpl", fold=80, scale=0.9)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"wrote {out}    ({len(sched)} Trotter steps, T={args.time})")


if __name__ == "__main__":
    main()
