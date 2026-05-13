from __future__ import annotations

import argparse
import math
import os
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cudaq
import numpy as np
import torch
import torch.nn as nn

SHIFT = math.pi / 2
CDTYPE = torch.complex128


def _Rx(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2).to(CDTYPE)
    s = torch.sin(theta / 2).to(CDTYPE)
    return torch.stack([torch.stack([c, -1j * s]),
                        torch.stack([-1j * s, c])])


def _Ry(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2).to(CDTYPE)
    s = torch.sin(theta / 2).to(CDTYPE)
    return torch.stack([torch.stack([c, -s]),
                        torch.stack([s, c])])


def _Rz(theta: torch.Tensor) -> torch.Tensor:
    half = (theta / 2).to(CDTYPE)
    e_minus = torch.exp(-1j * half)
    e_plus = torch.exp(1j * half)
    z = torch.zeros_like(e_minus)
    return torch.stack([torch.stack([e_minus, z]),
                        torch.stack([z, e_plus])])


def _embed_1q(gate: torch.Tensor, qubit: int, n: int) -> torch.Tensor:
    result = torch.eye(1, dtype=CDTYPE)
    I = torch.eye(2, dtype=CDTYPE)
    for i in range(n):
        result = torch.kron(result, gate if i == qubit else I)
    return result


def _cnot_full(control: int, target: int, n: int) -> torch.Tensor:
    dim = 2 ** n
    M = torch.zeros(dim, dim, dtype=CDTYPE)
    for i in range(dim):
        bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
        if bits[control] == 1:
            bits[target] ^= 1
        j = sum(b << (n - 1 - k) for k, b in enumerate(bits))
        M[j, i] = 1.0 + 0.0j
    return M


def _global_z_matrix(n: int) -> torch.Tensor:
    Z = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=CDTYPE)
    M = torch.eye(1, dtype=CDTYPE)
    for _ in range(n):
        M = torch.kron(M, Z)
    return M


def torch_ansatz(thetas: torch.Tensor, n_qubits: int, n_layers: int,
                 cnot_mats: List[torch.Tensor]) -> torch.Tensor:
    state = torch.zeros(2 ** n_qubits, dtype=CDTYPE)
    state[0] = 1.0 + 0.0j
    g = thetas.view(n_layers, n_qubits, 3)
    for L in range(n_layers):
        for q in range(n_qubits):
            state = _embed_1q(_Rx(g[L, q, 0]), q, n_qubits) @ state
            state = _embed_1q(_Ry(g[L, q, 1]), q, n_qubits) @ state
            state = _embed_1q(_Rz(g[L, q, 2]), q, n_qubits) @ state
        for q in range(n_qubits):
            state = cnot_mats[q] @ state
    return state


def torch_expectation(state: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    return torch.real(torch.vdot(state, H @ state))


def make_cudaq_ansatz(n_qubits: int, n_layers: int):
    @cudaq.kernel
    def ansatz(thetas: list[float]):
        q = cudaq.qvector(n_qubits)
        for L in range(n_layers):
            for qb in range(n_qubits):
                base = (L * n_qubits + qb) * 3
                rx(thetas[base], q[qb])
                ry(thetas[base + 1], q[qb])
                rz(thetas[base + 2], q[qb])
            for qb in range(n_qubits):
                x.ctrl(q[qb], q[(qb + 1) % n_qubits])
    return ansatz


def cudaq_global_z(n_qubits: int):
    H = cudaq.spin.z(0)
    for i in range(1, n_qubits):
        H = H * cudaq.spin.z(i)
    return H


class _CudaQObsParamShift(torch.autograd.Function):
    @staticmethod
    def forward(ctx, thetas: torch.Tensor, kernel, H_obs):
        ctx.save_for_backward(thetas)
        ctx.kernel = kernel
        ctx.H_obs = H_obs
        th = [float(x) for x in thetas.detach().cpu().tolist()]
        res = cudaq.observe(kernel, H_obs, th)
        return torch.tensor(float(res.expectation()),
                            dtype=thetas.dtype, device=thetas.device)

    @staticmethod
    def backward(ctx, grad_out):
        (thetas,) = ctx.saved_tensors
        th = thetas.detach().cpu().numpy().astype(np.float64)
        grad = np.zeros_like(th)
        for i in range(th.size):
            tp = th.copy(); tp[i] += SHIFT
            tm = th.copy(); tm[i] -= SHIFT
            ep = float(cudaq.observe(ctx.kernel, ctx.H_obs, tp.tolist()).expectation())
            em = float(cudaq.observe(ctx.kernel, ctx.H_obs, tm.tolist()).expectation())
            grad[i] = 0.5 * (ep - em)
        return grad_out * torch.from_numpy(grad).to(thetas.device,
                                                     thetas.dtype), None, None


class HybridQNN(nn.Module):
    def __init__(self, n_inputs: int, n_qubits: int, n_layers: int,
                 backend: str = "torch", hidden: int = 32):
        super().__init__()
        if backend not in ("torch", "cudaq"):
            raise ValueError(f"backend must be 'torch' or 'cudaq', got {backend}")
        self.backend = backend
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        n_params = 3 * n_qubits * n_layers
        self.pre = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.Tanh(),
            nn.Linear(hidden, n_params),
        )
        self.post = nn.Sequential(
            nn.Linear(1, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        if backend == "torch":
            self.register_buffer("H_torch", _global_z_matrix(n_qubits))
            for q in range(n_qubits):
                self.register_buffer(f"cnot_{q}",
                                     _cnot_full(q, (q + 1) % n_qubits, n_qubits))
        else:
            self.kernel = make_cudaq_ansatz(n_qubits, n_layers)
            self.H_cudaq = cudaq_global_z(n_qubits)

    def _cnots(self):
        return [getattr(self, f"cnot_{q}") for q in range(self.n_qubits)]

    def quantum(self, thetas: torch.Tensor) -> torch.Tensor:
        if self.backend == "torch":
            th64 = thetas.to(torch.float64)
            state = torch_ansatz(th64, self.n_qubits, self.n_layers,
                                 self._cnots())
            return torch_expectation(state, self.H_torch).to(thetas.dtype)
        else:
            return _CudaQObsParamShift.apply(thetas.to(torch.float64),
                                             self.kernel,
                                             self.H_cudaq).to(thetas.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        thetas_batch = self.pre(x)
        outs = [self.quantum(t).unsqueeze(0) for t in thetas_batch]
        feat = torch.stack(outs)
        return self.post(feat).squeeze(-1)


def synthetic_dataset(n: int = 64, n_inputs: int = 4, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, n_inputs, generator=g, dtype=torch.float64) * 2.0 - 1.0
    y = torch.sin(x.sum(dim=1) * math.pi).unsqueeze(-1).squeeze(-1)
    return x, y


def train_one(model: HybridQNN, x, y, epochs: int, lr: float,
              backend: str, verbose: bool = True):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    import time
    t0 = time.time()
    for epoch in range(epochs):
        pred = model(x)
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            print(f"[{backend:<5}] epoch {epoch:3d}   loss={loss.item():.5f}   "
                  f"elapsed={time.time() - t0:.1f}s")
    return losses, time.time() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["torch", "cudaq", "both"], default="both")
    p.add_argument("--qubits", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target", default="nvidia")
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    torch.manual_seed(args.seed)

    torch.set_default_dtype(torch.float64)
    x, y = synthetic_dataset(n=args.batch, n_inputs=args.qubits, seed=args.seed)

    n_params = 3 * args.qubits * args.layers
    print(f"target        : {cudaq.get_target().name}")
    print(f"qubits        : {args.qubits}    layers : {args.layers}    "
          f"quantum params : {n_params}")
    print(f"batch size    : {args.batch}    epochs : {args.epochs}    lr : {args.lr}\n")

    results: dict[str, tuple[list, float]] = {}
    if args.backend in ("torch", "both"):
        torch.manual_seed(args.seed)
        m = HybridQNN(args.qubits, args.qubits, args.layers, backend="torch").double()
        print(f"=== torch backend (true reverse-mode through state vector) ===")
        results["torch"] = train_one(m, x, y, args.epochs, args.lr, "torch")
        print()

    if args.backend in ("cudaq", "both"):
        torch.manual_seed(args.seed)
        m = HybridQNN(args.qubits, args.qubits, args.layers, backend="cudaq").double()
        print(f"=== cudaq backend (parameter-shift, {2 * n_params} fwd evals / bwd) ===")
        results["cudaq"] = train_one(m, x, y, args.epochs, args.lr, "cudaq")
        print()

    print("\n=== summary ===")
    for k, (losses, t) in results.items():
        print(f"  {k:<5}   final loss = {losses[-1]:.5f}   "
              f"wall = {t:.1f}s   "
              f"per-epoch = {t / args.epochs * 1000:.0f} ms")


if __name__ == "__main__":
    main()
