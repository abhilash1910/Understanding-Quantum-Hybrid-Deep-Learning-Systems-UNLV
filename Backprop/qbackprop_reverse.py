from __future__ import annotations

import argparse
import math
import time
from typing import List

import numpy as np
import torch
import torch.nn as nn

CDTYPE = torch.complex128
RDTYPE = torch.float64


def Rx(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2).to(CDTYPE)
    s = torch.sin(theta / 2).to(CDTYPE)
    return torch.stack([torch.stack([c, -1j * s]),
                        torch.stack([-1j * s, c])])


def Ry(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2).to(CDTYPE)
    s = torch.sin(theta / 2).to(CDTYPE)
    return torch.stack([torch.stack([c, -s]),
                        torch.stack([s, c])])


def Rz(theta: torch.Tensor) -> torch.Tensor:
    half = (theta / 2).to(CDTYPE)
    em = torch.exp(-1j * half)
    ep = torch.exp(1j * half)
    z = torch.zeros_like(em)
    return torch.stack([torch.stack([em, z]),
                        torch.stack([z, ep])])


def embed_1q(gate: torch.Tensor, qubit: int, n: int) -> torch.Tensor:
    result = torch.eye(1, dtype=CDTYPE)
    I = torch.eye(2, dtype=CDTYPE)
    for i in range(n):
        result = torch.kron(result, gate if i == qubit else I)
    return result


def cnot_full(control: int, target: int, n: int) -> torch.Tensor:
    dim = 2 ** n
    M = torch.zeros(dim, dim, dtype=CDTYPE)
    for i in range(dim):
        bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
        if bits[control] == 1:
            bits[target] ^= 1
        j = sum(b << (n - 1 - k) for k, b in enumerate(bits))
        M[j, i] = 1.0 + 0.0j
    return M


def global_z_matrix(n: int) -> torch.Tensor:
    Z = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=CDTYPE)
    M = torch.eye(1, dtype=CDTYPE)
    for _ in range(n):
        M = torch.kron(M, Z)
    return M


def ansatz_state(thetas: torch.Tensor, n_qubits: int, n_layers: int,
                 cnot_mats: List[torch.Tensor]) -> torch.Tensor:
    state = torch.zeros(2 ** n_qubits, dtype=CDTYPE)
    state[0] = 1.0 + 0.0j
    g = thetas.view(n_layers, n_qubits, 3)
    for L in range(n_layers):
        for q in range(n_qubits):
            state = embed_1q(Rx(g[L, q, 0]), q, n_qubits) @ state
            state = embed_1q(Ry(g[L, q, 1]), q, n_qubits) @ state
            state = embed_1q(Rz(g[L, q, 2]), q, n_qubits) @ state
        for q in range(n_qubits):
            state = cnot_mats[q] @ state
    return state


def expectation(state: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    return torch.real(torch.vdot(state, H @ state))


class HybridQNN(nn.Module):
    def __init__(self, n_inputs: int, n_qubits: int, n_layers: int,
                 hidden: int = 32):
        super().__init__()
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

        self.register_buffer("H_obs", global_z_matrix(n_qubits))
        for q in range(n_qubits):
            self.register_buffer(f"cnot_{q}",
                                 cnot_full(q, (q + 1) % n_qubits, n_qubits))

    def _cnots(self):
        return [getattr(self, f"cnot_{q}") for q in range(self.n_qubits)]

    def quantum(self, thetas: torch.Tensor) -> torch.Tensor:
        state = ansatz_state(thetas, self.n_qubits, self.n_layers, self._cnots())
        return expectation(state, self.H_obs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        thetas_batch = self.pre(x)
        outs = [self.quantum(t).unsqueeze(0) for t in thetas_batch]
        feat = torch.stack(outs)
        return self.post(feat).squeeze(-1)


def synthetic_dataset(n: int, n_inputs: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, n_inputs, generator=g, dtype=RDTYPE) * 2.0 - 1.0
    y = torch.sin(x.sum(dim=1) * math.pi)
    return x, y


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--qubits", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.set_default_dtype(RDTYPE)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_params = 3 * args.qubits * args.layers
    print(f"backend       : pytorch reverse-mode autodiff (state-vector simulation)")
    print(f"qubits        : {args.qubits}    layers : {args.layers}    "
          f"quantum params : {n_params}")
    print(f"batch size    : {args.batch}    epochs : {args.epochs}    lr : {args.lr}\n")

    x, y = synthetic_dataset(args.batch, args.qubits, seed=args.seed)
    model = HybridQNN(args.qubits, args.qubits, args.layers)
    assert next(model.parameters()).dtype == RDTYPE, \
        f"expected MLP weights in {RDTYPE}, got {next(model.parameters()).dtype}"
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    n_classical = sum(p.numel() for p in model.pre.parameters()) + \
                  sum(p.numel() for p in model.post.parameters())
    print(f"classical params : {n_classical}")
    print(f"trainable total  : {n_classical} (the quantum ? are produced by the MLP)\n")

    t0 = time.time()
    fwd_times: list[float] = []
    bwd_times: list[float] = []
    for epoch in range(args.epochs):
        opt.zero_grad(set_to_none=True)

        tf = time.time()
        pred = model(x)
        loss = ((pred - y) ** 2).mean()
        fwd_times.append(time.time() - tf)

        tb = time.time()
        loss.backward()
        bwd_times.append(time.time() - tb)

        opt.step()

        if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d}   loss={loss.item():.5f}   "
                  f"fwd={fwd_times[-1] * 1000:6.1f} ms   "
                  f"bwd={bwd_times[-1] * 1000:6.1f} ms   "
                  f"elapsed={time.time() - t0:.1f}s")

    elapsed = time.time() - t0
    print(f"\n=== summary ===")
    print(f"  final loss     : {loss.item():.5f}")
    print(f"  total time     : {elapsed:.1f} s")
    print(f"  per-epoch avg  : {elapsed / args.epochs * 1000:.1f} ms")
    print(f"  forward avg    : {np.mean(fwd_times) * 1000:.1f} ms")
    print(f"  backward avg   : {np.mean(bwd_times) * 1000:.1f} ms")
    print(f"  bwd / fwd      : {np.mean(bwd_times) / np.mean(fwd_times):.2f}x")
    print(f"  param-shift would cost ~ {2 * n_params:d} forwards / backward = "
          f"{2 * n_params * np.mean(fwd_times) * 1000:.0f} ms")
    print(f"  speedup vs param-shift : "
          f"{2 * n_params * np.mean(fwd_times) / np.mean(bwd_times):.1f}x")


if __name__ == "__main__":
    main()
