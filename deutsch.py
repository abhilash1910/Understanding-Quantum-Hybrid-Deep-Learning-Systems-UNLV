"""
Deutsch Proposition

The interesting thing for the MLIR walk-through is the oracle:
    if fx[0] == 1: x.ctrl(q0, q1); x(q1)
    if fx[1] == 1: x.ctrl(q0, q1)

When `fx` is supplied as a runtime list, those `if`s stay in the Quake IR.
When `quake-synth` is run with concrete arguments the `if`s collapse to
either their bodies or no-ops, and `canonicalize` then folds adjacent
gates.  That's the "no manual optimisation" story we want to show.

Run:
    python deutsch.py --fx 0 1        # constant
    python deutsch.py --fx 0 1 --balanced
"""
from __future__ import annotations

import argparse
import cudaq
import numpy as np
from typing import List


@cudaq.kernel
def deutsch(fx: List[int]):
    """Deutsch's algorithm for f: {0,1} -> {0,1}.

    Args:
        fx: length-2 list, fx[0] = f(0), fx[1] = f(1).
            Supplied at *runtime* so the oracle's if-branches survive
            into raw Quake.  `quake-synth` will fold them when run with
            concrete arguments.
    """
    q0 = cudaq.qubit()
    q1 = cudaq.qubit()

    # |psi_0> = |01>
    x(q1)

    # |psi_1> = H_1 H_0 |psi_0> = |+>|->
    h(q0)
    h(q1)

    # |psi_2> = U_f |psi_1> - oracle implemented from the truth table.
    if fx[0] == 1:
        x.ctrl(q0, q1)
        x(q1)
    if fx[1] == 1:
        x.ctrl(q0, q1)

    # |psi_3> = H_0 |psi_2>
    h(q0)

    mz(q0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fx", type=int, nargs=2, default=[0, 0],
                   metavar=("F0", "F1"),
                   help="Truth table values [f(0) f(1)].")
    p.add_argument("--shots", type=int, default=1)
    p.add_argument("--target", default="nvidia",
                   help="cudaq target: nvidia, nvidia-fp64, qpp-cpu, ...")
    args = p.parse_args()

    if cudaq.num_available_gpus() > 0 and cudaq.has_target(args.target):
        cudaq.set_target(args.target)
    else:
        print("[note] GPU target unavailable, falling back to qpp-cpu.")
        cudaq.set_target("qpp-cpu")

    fx = args.fx
    print(f"target  : {cudaq.get_target().name}")
    print(f"fx      : f(0)={fx[0]}, f(1)={fx[1]}")
    print("expected:",
          "constant" if fx[0] == fx[1] else "balanced")

    print("\ncircuit:")
    print(cudaq.draw(deutsch, fx))

    result = cudaq.sample(deutsch, fx, shots_count=args.shots)
    bit = np.array(result)[0]
    print("measured:", bit)
    print("verdict :",
          "constant" if bit == "0" else "balanced")


if __name__ == "__main__":
    main()
