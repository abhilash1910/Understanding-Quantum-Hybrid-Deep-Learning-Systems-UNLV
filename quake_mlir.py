from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Sequence

import cudaq


QUAKE_OPS: tuple[str, ...] = (
    "quake.alloca", "quake.dealloc",
    "quake.x", "quake.y", "quake.z", "quake.h", "quake.s", "quake.t",
    "quake.swap", "quake.r1",
    "quake.rx", "quake.ry", "quake.rz", "quake.u3", "quake.phased_rx",
    "quake.mx", "quake.my", "quake.mz",
    "cc.if", "cc.loop", "cc.compare",
    "arith.cmpi", "arith.cmpf",
    "func.call", "func.func",
)

QIR_OPS: tuple[str, ...] = (
    "__quantum__qis__h__body",
    "__quantum__qis__x__body", "__quantum__qis__y__body", "__quantum__qis__z__body",
    "__quantum__qis__s__body", "__quantum__qis__t__body",
    "__quantum__qis__cnot__body", "__quantum__qis__cz__body",
    "__quantum__qis__swap__body",
    "__quantum__qis__rx__body", "__quantum__qis__ry__body", "__quantum__qis__rz__body",
    "__quantum__qis__u3__body",
    "__quantum__qis__mz__body", "__quantum__qis__mx__body", "__quantum__qis__my__body",
    "__quantum__rt__qubit_allocate", "__quantum__rt__qubit_release",
    "__quantum__rt__qubit_allocate_array", "__quantum__rt__qubit_release_array",
)


def count_ops(text: str, patterns: Sequence[str]) -> dict[str, int]:
    return {p: len(re.findall(rf"\b{re.escape(p)}\b", text)) for p in patterns}


def fmt_counts(counts: dict[str, int]) -> str:
    nz = [(k, v) for k, v in counts.items() if v]
    return ", ".join(f"{k}={v}" for k, v in nz) or "(none)"


def section(title: str) -> None:
    print(f"\n// ===== {title} =====", flush=True)


_RE_MLIR_BLOCK = re.compile(r"^\s*\^(\w+)[^:]*:\s*$")
_RE_LLVM_BLOCK = re.compile(r"^(\w+):\s*(?:;.*)?$")
_RE_FUNC_MLIR = re.compile(r"func\.func\s+(?:private\s+)?@(\S+?)\s*\(")
_RE_FUNC_LLVM = re.compile(r"^\s*define\s+[^@]*@(\S+?)\s*\(")
_RE_BR_MLIR = re.compile(r"\^(\w+)")
_RE_BR_LLVM = re.compile(r"label\s+%(\w+)")


def to_dot(text: str, name: str) -> str:
    is_llvm = "define " in text and "label %" in text

    funcs: dict[str, list[tuple[str, list[str]]]] = {}
    cur_func = None
    cur_block = "entry"
    cur_lines: list[str] = []

    def flush_block():
        if cur_func is not None and (cur_lines or cur_block == "entry"):
            funcs.setdefault(cur_func, []).append((cur_block, list(cur_lines)))

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith(";"):
            continue

        m = _RE_FUNC_LLVM.match(line) if is_llvm else _RE_FUNC_MLIR.search(line)
        if m and (("{" in line) or is_llvm):
            flush_block()
            cur_func = m.group(1)
            cur_block = "entry"
            cur_lines = []
            continue

        m = _RE_LLVM_BLOCK.match(s) if is_llvm else _RE_MLIR_BLOCK.match(line)
        if m and cur_func is not None:
            flush_block()
            cur_block = m.group(1)
            cur_lines = []
            continue

        if s == "}" and cur_func is not None:
            flush_block()
            cur_func = None
            cur_block = "entry"
            cur_lines = []
            continue

        if cur_func is not None:
            cur_lines.append(s[:80])

    flush_block()

    dot = [f'digraph "{name}" {{',
           '  rankdir=TB;',
           '  graph [fontname=monospace, compound=true];',
           '  node  [shape=box, fontname=monospace, fontsize=10];',
           '  edge  [fontname=monospace, fontsize=9];']

    for fi, (fname, blocks) in enumerate(funcs.items()):
        dot.append(f'  subgraph "cluster_{fi}" {{')
        dot.append(f'    label="@{fname}"; style=rounded; color="#888";')
        for bname, lines in blocks:
            shown = lines[:10]
            extra = len(lines) - len(shown)
            body = "\\l".join(
                re.sub(r'["\\]', "", ln) for ln in shown
            )
            if extra > 0:
                body += f"\\l... (+{extra} more)"
            nid = f"{fname}__{bname}"
            dot.append(f'    "{nid}" [label="{bname}:\\l{body}\\l"];')
        for bname, lines in blocks:
            nid = f"{fname}__{bname}"
            for ln in lines:
                targets = (_RE_BR_LLVM.findall(ln) if is_llvm
                           else _RE_BR_MLIR.findall(ln))
                for t in targets:
                    if any(t == b for b, _ in blocks):
                        dot.append(f'    "{nid}" -> "{fname}__{t}";')
        dot.append("  }")

    dot.append("}")
    return "\n".join(dot)


def write_file(path: Path, content: str) -> None:
    path.write_text(content)


def analyze(
    kernel: Any,
    *runtime_args: Any,
    name: str | None = None,
    out_dir: Path = Path("."),
) -> None:
    label = name or getattr(kernel, "name", None) \
                  or getattr(kernel, "__name__", "kernel")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmds: list[str] = []

    raw = str(kernel)
    raw_mlir = out_dir / f"{label}.raw.quake.mlir"
    raw_dot = out_dir / f"{label}.raw.quake.dot"
    raw_png = out_dir / f"{label}.raw.quake.png"
    write_file(raw_mlir, raw)
    write_file(raw_dot, to_dot(raw, f"{label}.raw"))
    cmds.append(f"dot -Tpng {raw_dot} -o {raw_png}")

    section(f"{label} :: raw Quake  [{raw_mlir}, {raw_dot}]")
    print(f"// ops: {fmt_counts(count_ops(raw, QUAKE_OPS))}")
    print(raw)

    section(f"{label} :: qir")
    try:
        qir = cudaq.translate(kernel, *runtime_args, format="qir")
        qir_ll = out_dir / f"{label}.qir.ll"
        qir_dot = out_dir / f"{label}.qir.dot"
        qir_png = out_dir / f"{label}.qir.png"
        write_file(qir_ll, qir)
        write_file(qir_dot, to_dot(qir, f"{label}.qir"))
        cmds.append(f"dot -Tpng {qir_dot} -o {qir_png}")
        print(f"// files: {qir_ll}, {qir_dot}")
        print(f"// ops:   {fmt_counts(count_ops(qir, QIR_OPS))}")
        print(qir)
    except Exception as exc:
        print(f"// unavailable: {exc}")

    section(f"{label} :: render")
    for c in cmds:
        print(c)


@cudaq.kernel
def deutsch(fx: list[int]):
    q0 = cudaq.qubit()
    q1 = cudaq.qubit()
    x(q1)
    h(q0); h(q1)
    if fx[0] == 1:
        x.ctrl(q0, q1)
        x(q1)
    if fx[1] == 1:
        x.ctrl(q0, q1)
    h(q0)
    mz(q0)


def make_qpolicy(n_qubits: int, n_layers: int):
    @cudaq.kernel
    def qpolicy(inputs: list[float],
                weights: list[float],
                gate_codes: list[int]):
        q = cudaq.qvector(n_qubits)
        for i in range(n_qubits):
            ry(inputs[i], q[i])
        for layer in range(n_layers):
            for i in range(n_qubits):
                idx = layer * n_qubits + i
                code = gate_codes[idx]
                theta = weights[idx]
                if code == 0:   rx(theta, q[i])
                elif code == 1: ry(theta, q[i])
                else:           rz(theta, q[i])
            for i in range(n_qubits - 1):
                z.ctrl(q[i], q[i + 1])
    return qpolicy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", choices=["deutsch", "qpolicy"], required=True)
    p.add_argument("--fx", type=int, nargs=2, default=[0, 1])
    p.add_argument("--qubits", type=int, default=9)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--target", default="nvidia")
    p.add_argument("--out-dir", type=Path, default=Path("./mlir_out"))
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target)
                                  else "qpp-cpu")

    if args.kernel == "deutsch":
        analyze(deutsch, args.fx, name="deutsch", out_dir=args.out_dir)
    else:
        n = args.qubits * args.layers
        kernel = make_qpolicy(args.qubits, args.layers)
        analyze(
            kernel,
            [0.1 * (i + 1) for i in range(args.qubits)],
            [0.0] * n,
            [(i % 3) for i in range(n)],
            name=f"qpolicy_q{args.qubits}_L{args.layers}",
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()
