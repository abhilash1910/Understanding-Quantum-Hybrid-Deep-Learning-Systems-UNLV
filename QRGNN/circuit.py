from __future__ import annotations

import argparse
import sys

import cudaq

#from qppo_cudaq import make_qpolicy_kernel, N_QUBITS, N_LAYERS


def _qpolicy_cudaq_args():
    K = make_qpolicy_kernel(N_QUBITS, N_LAYERS)
    inputs = [0.1 * (i + 1) for i in range(N_QUBITS)]
    weights = [0.2 * (i + 1) for i in range(N_LAYERS * N_QUBITS)]
    gate_codes = [(i % 3) for i in range(N_LAYERS * N_QUBITS)]
    return K, (inputs, weights, gate_codes)


def _deutsch_cudaq_args(fx):
    from deutsch import deutsch
    return deutsch, (fx,)


def _qgrnn_cudaq_args(trotter_steps: int = 5):
    import numpy as np
    from qrgnn_cudaq_vae import (
        qgrnn_kernel, LOW_ENERGY_STATE, EDGES_FLAT, QUBIT_NUMBER,
        TROTTER_STEP, N_W, time_evolved_state,
    )
    t = trotter_steps * TROTTER_STEP
    joint = np.kron(time_evolved_state(t), LOW_ENERGY_STATE).astype(np.complex128)
    weights = [0.0] * N_W
    bias = [0.0] * QUBIT_NUMBER
    return qgrnn_kernel, (
        joint.tolist(), weights, bias,
        trotter_steps, EDGES_FLAT, QUBIT_NUMBER, TROTTER_STEP,
    )


def qpolicy_qiskit():
    from qiskit import QuantumCircuit
    n, L = N_QUBITS, N_LAYERS
    inputs = [0.1 * (i + 1) for i in range(n)]
    weights = [0.2 * (i + 1) for i in range(L * n)]
    gate_codes = [(i % 3) for i in range(L * n)]

    qc = QuantumCircuit(n, name="qpolicy")
    for i in range(n):
        qc.ry(inputs[i], i)
    for layer in range(L):
        for i in range(n):
            idx = layer * n + i
            theta = weights[idx]
            code = gate_codes[idx]
            if code == 0:
                qc.rx(theta, i)
            elif code == 1:
                qc.ry(theta, i)
            else:
                qc.rz(theta, i)
        for i in range(n - 1):
            qc.cz(i, i + 1)
    return qc


def deutsch_qiskit(fx):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2, 1, name="deutsch")
    qc.x(1)
    qc.h(0); qc.h(1)
    if fx[0] == 1:
        qc.cx(0, 1)
        qc.x(1)
    if fx[1] == 1:
        qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def qgrnn_qiskit(trotter_steps: int = 5):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation
    import numpy as np
    from qrgnn_cudaq_vae import (
        LOW_ENERGY_STATE, EDGES_FLAT, QUBIT_NUMBER,
        TROTTER_STEP, N_W, time_evolved_state,
    )
    n = QUBIT_NUMBER
    t = trotter_steps * TROTTER_STEP
    joint = np.kron(time_evolved_state(t), LOW_ENERGY_STATE).astype(np.complex128)
    weights = [0.0] * N_W
    bias = [0.0] * n

    qc = QuantumCircuit(2 * n + 1, 1, name="qgrnn")
    qc.append(StatePreparation(joint), list(range(2 * n)))

    n_edges = len(EDGES_FLAT) // 2
    for layer in range(trotter_steps):
        for e in range(n_edges):
            a = EDGES_FLAT[2 * e] + n
            b = EDGES_FLAT[2 * e + 1] + n
            qc.cx(a, b)
            qc.rz(2.0 * weights[e] * TROTTER_STEP, b)
            qc.cx(a, b)
        for i in range(n):
            qc.rz(2.0 * bias[i] * TROTTER_STEP, i + n)
        for i in range(n):
            qc.rx(2.0 * TROTTER_STEP, i + n)

    ctrl = 2 * n
    qc.h(ctrl)
    for i in range(n):
        qc.cswap(ctrl, i, i + n)
    qc.h(ctrl)
    qc.measure(ctrl, 0)
    return qc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kernel",
                   choices=["qpolicy", "deutsch", "qgrnn"], default="qpolicy")
    p.add_argument("--format",
                   choices=["ascii", "qasm", "mpl"], default="ascii")
    p.add_argument("--fx", type=int, nargs=2, default=[0, 1])
    p.add_argument("--qgrnn-trotter-steps", type=int, default=5)
    p.add_argument("-o", "--out", default=None)
    args = p.parse_args()

    if args.format == "ascii":
        if args.kernel == "qpolicy":
            kernel, kargs = _qpolicy_cudaq_args()
        elif args.kernel == "deutsch":
            kernel, kargs = _deutsch_cudaq_args(args.fx)
        else:
            kernel, kargs = _qgrnn_cudaq_args(args.qgrnn_trotter_steps)
        s = cudaq.draw(kernel, *kargs)
        if args.out:
            open(args.out, "w", encoding="utf-8").write(s)
            print(f"wrote {args.out}", file=sys.stderr)
        print(s)
        return

    if args.kernel == "qpolicy":
        qc = qpolicy_qiskit()
    elif args.kernel == "deutsch":
        qc = deutsch_qiskit(args.fx)
    else:
        qc = qgrnn_qiskit(args.qgrnn_trotter_steps)

    if args.format == "qasm":
        try:
            text = qc.qasm()
        except AttributeError:
            from qiskit import qasm2
            text = qasm2.dumps(qc)
        out = args.out or f"{args.kernel}_circuit.qasm"
        open(out, "w", encoding="utf-8").write(text)
        print(f"wrote {out}", file=sys.stderr)
        print(text)
        return

    if args.format == "mpl":
        import matplotlib
        matplotlib.use("Agg")
        out = args.out or f"{args.kernel}_circuit.png"
        fig = qc.draw(output="mpl", fold=80)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
