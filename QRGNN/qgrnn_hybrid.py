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
import torch.nn.functional as F

from qrgnn_cudaq_vae import (
    qgrnn_kernel, LOW_ENERGY_STATE, EDGES_FLAT, QUBIT_NUMBER,
    TROTTER_STEP, N_W, N_TIMES, MAX_TIME,
    TARGET_WEIGHTS, TARGET_BIAS, ISING_EDGES, GUESS_EDGES,
    time_evolved_state,
)

SHIFT = math.pi / 2


class _SwapTestFidelity(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights: torch.Tensor, bias: torch.Tensor,
                joint_state: list, depth: int):
        ctx.save_for_backward(weights, bias)
        ctx.joint = joint_state
        ctx.depth = int(depth)
        w = [float(x) for x in weights.detach().cpu().tolist()]
        b = [float(x) for x in bias.detach().cpu().tolist()]
        res = cudaq.observe(
            qgrnn_kernel, cudaq.spin.z(2 * QUBIT_NUMBER),
            joint_state, w, b, ctx.depth, EDGES_FLAT, QUBIT_NUMBER, TROTTER_STEP,
        )
        return torch.tensor(float(res.expectation()),
                            dtype=weights.dtype, device=weights.device)

    @staticmethod
    def backward(ctx, grad_out):
        weights, bias = ctx.saved_tensors
        w_np = weights.detach().cpu().numpy()
        b_np = bias.detach().cpu().numpy()

        def fidelity_with(w_arr, b_arr):
            res = cudaq.observe(
                qgrnn_kernel, cudaq.spin.z(2 * QUBIT_NUMBER),
                ctx.joint, w_arr.tolist(), b_arr.tolist(),
                ctx.depth, EDGES_FLAT, QUBIT_NUMBER, TROTTER_STEP,
            )
            return float(res.expectation())

        dw = np.zeros_like(w_np)
        for k in range(w_np.size):
            wp, wm = w_np.copy(), w_np.copy()
            wp[k] += SHIFT; wm[k] -= SHIFT
            dw[k] = 0.5 * (fidelity_with(wp, b_np) - fidelity_with(wm, b_np))
        db = np.zeros_like(b_np)
        for k in range(b_np.size):
            bp, bm = b_np.copy(), b_np.copy()
            bp[k] += SHIFT; bm[k] -= SHIFT
            db[k] = 0.5 * (fidelity_with(w_np, bp) - fidelity_with(w_np, bm))

        gw = grad_out * torch.from_numpy(dw).to(weights.device, weights.dtype)
        gb = grad_out * torch.from_numpy(db).to(bias.device, bias.dtype)
        return gw, gb, None, None


class HybridQGRNN(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.param_net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, N_W + QUBIT_NUMBER),
        )
        with torch.no_grad():
            self.param_net[-1].weight.mul_(0.05)
            self.param_net[-1].bias.zero_()

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        params = self.param_net(t.view(-1, 1))
        weights = params[:, :N_W]
        bias = params[:, N_W:]
        fids = []
        for i in range(t.numel()):
            t_val = float(t[i].item())
            joint = np.kron(time_evolved_state(t_val),
                            LOW_ENERGY_STATE).astype(np.complex128).tolist()
            depth = int(t_val / TROTTER_STEP)
            f = _SwapTestFidelity.apply(weights[i], bias[i], joint, depth)
            fids.append(f)
        return torch.stack(fids)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--target", default="nvidia")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--print-every", type=int, default=5)
    p.add_argument("--hidden", type=int, default=32)
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = HybridQGRNN(hidden=args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"target  : {cudaq.get_target().name}")
    print(f"qubits  : {2 * QUBIT_NUMBER + 1}")
    print(f"params  : "
          f"{sum(p.numel() for p in model.parameters())} classical "
          f"(MLP) + 0 directly-learned quantum")
    print(f"hidden  : {args.hidden}\n")

    for step in range(args.steps):
        t = torch.tensor(rng.random(N_TIMES) * MAX_TIME, dtype=torch.float32)
        fids = model(t)
        loss = -fids.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.print_every == 0:
            with torch.no_grad():
                t_grid = torch.linspace(0.0, MAX_TIME, 5)
                p_out = model.param_net(t_grid.view(-1, 1))
                w_avg = p_out[:, :N_W].mean(dim=0)
                b_avg = p_out[:, N_W:].mean(dim=0)
            print(f"step {step:4d}  loss={loss.item():+.6f}  "
                  f"<w>={np.array2string(w_avg.numpy(), precision=3, suppress_small=True)}  "
                  f"<b>={np.array2string(b_avg.numpy(), precision=3, suppress_small=True)}")

    target_set = {tuple(sorted(e)) for e in ISING_EDGES}
    edge_w, noedge_w = [], []
    with torch.no_grad():
        t_grid = torch.linspace(0.0, MAX_TIME, 11)
        avg = model.param_net(t_grid.view(-1, 1)).mean(dim=0)
    final_w = avg[:N_W].numpy()
    final_b = avg[N_W:].numpy()
    for i, e in enumerate(GUESS_EDGES):
        (edge_w if tuple(sorted(e)) in target_set else noedge_w).append(final_w[i])

    print("\n=== Final results (averaged over t in [0, 0.1]) ===")
    print(f"{'Target':<12}{'Learned':<12}")
    print("-" * 24, "weights")
    for tgt, lrn in zip(TARGET_WEIGHTS, edge_w):
        print(f"{tgt:<12.4f}{lrn:<12.4f}")
    print("-" * 24, "bias")
    for tgt, lrn in zip(TARGET_BIAS, final_b):
        print(f"{tgt:<12.4f}{lrn:<12.4f}")
    print("\nNon-existing edge weights (should approach 0):")
    for w in noedge_w:
        print(f"  {w:+.6f}")


if __name__ == "__main__":
    main()
