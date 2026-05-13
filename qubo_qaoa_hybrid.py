from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cudaq
import numpy as np
import torch
import torch.nn as nn

from qubo_qaoa import (
    knapsack_problem, knapsack_qubo, qubo_to_ising,
    make_qaoa_kernel, build_kernel_args, cost_observable,
    linear_schedule, brute_force_optimum, sum_v, sum_w, report,
)


class _QAOAEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, params: torch.Tensor, n_layers: int,
                kernel, H_obs, kernel_args):
        ctx.save_for_backward(params)
        ctx.n_layers = n_layers
        ctx.kernel = kernel
        ctx.H_obs = H_obs
        ctx.kernel_args = kernel_args
        gammas = [float(x) for x in params[:n_layers].detach().cpu().tolist()]
        betas  = [float(x) for x in params[n_layers:].detach().cpu().tolist()]
        res = cudaq.observe(kernel, H_obs, gammas, betas, *kernel_args)
        return torch.tensor(float(res.expectation()),
                            dtype=params.dtype, device=params.device)

    @staticmethod
    def backward(ctx, grad_out):
        (params,) = ctx.saved_tensors
        p_np = params.detach().cpu().numpy().astype(np.float64)
        eps = 1e-3

        def energy(p_arr):
            gammas = p_arr[:ctx.n_layers].tolist()
            betas  = p_arr[ctx.n_layers:].tolist()
            res = cudaq.observe(ctx.kernel, ctx.H_obs,
                                gammas, betas, *ctx.kernel_args)
            return float(res.expectation())

        e0 = energy(p_np)
        grad = np.zeros_like(p_np)
        for k in range(p_np.size):
            pp = p_np.copy()
            pp[k] += eps
            grad[k] = (energy(pp) - e0) / eps
        return (grad_out * torch.from_numpy(grad).to(params.device,
                                                      params.dtype),
                None, None, None, None)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=10)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--shots", type=int, default=5000)
    p.add_argument("--lambd", type=float, default=2.0)
    p.add_argument("--init", choices=["linear", "random"], default="linear")
    p.add_argument("--target", default="nvidia")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-dir", default="runs/qubo_" +
                   datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    values, weights, max_w = knapsack_problem()
    Q, offset_q, n_items, n_slack = knapsack_qubo(values, weights, max_w, args.lambd)
    n_qubits = n_items + n_slack
    h, J, offset = qubo_to_ising(Q, offset_q)
    h_idx, h_val_n, j_a, j_b, j_val_n = build_kernel_args(h, J, normalise=True)
    kernel_args = (h_idx, h_val_n, j_a, j_b, j_val_n)

    kernel = make_qaoa_kernel(n_qubits)
    H_obs = cost_observable(h, J)

    bf_str, bf_v, bf_w = brute_force_optimum(values, weights, max_w)
    print(f"target  : {cudaq.get_target().name}")
    print(f"qubits  : {n_qubits}    layers : {args.layers}    epochs : {args.epochs}")
    print(f"brute-force optimum : {bf_str}    value={bf_v}    weight={bf_w}\n")

    if args.init == "linear":
        g0, b0 = linear_schedule(args.layers)
        params = torch.tensor(list(g0) + list(b0), dtype=torch.float64,
                              requires_grad=True)
    else:
        params = (0.5 * torch.randn(2 * args.layers, dtype=torch.float64)
                  ).requires_grad_(True)

    log_dir = Path(args.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    csv_f = open(log_dir / "metrics.csv", "w", newline="")
    csv_w = csv.writer(csv_f); csv_w.writerow(["epoch", "energy", "p_optimum"])
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(log_dir / "tb"))
    except Exception:
        tb = None

    init_params = params.detach().cpu().numpy().copy()
    np.save(log_dir / "params_init.npy", init_params)

    opt = torch.optim.Adam([params], lr=args.lr)

    for epoch in range(args.epochs):
        e = _QAOAEnergy.apply(params, args.layers, kernel, H_obs, kernel_args)
        opt.zero_grad(set_to_none=True)
        e.backward()
        torch.nn.utils.clip_grad_norm_([params], 1.0)
        opt.step()

        with torch.no_grad():
            gammas = [float(x) for x in params[:args.layers].cpu().tolist()]
            betas  = [float(x) for x in params[args.layers:].cpu().tolist()]
            counts = cudaq.sample(kernel, gammas, betas,
                                  h_idx, h_val_n, j_a, j_b, j_val_n,
                                  shots_count=args.shots)
            p_opt = sum(int(n) for bs, n in counts.items()
                        if bs[:n_items] == bf_str) / args.shots

        csv_w.writerow([epoch, float(e.item()), p_opt]); csv_f.flush()
        if tb is not None:
            tb.add_scalar("loss/energy", float(e.item()), epoch)
            tb.add_scalar("metric/p_optimum", p_opt, epoch)

        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d}   <H>={e.item():+.4f}   "
                  f"P(brute-force)={p_opt:.4f}   "
                  f"|gamma|_max={max(abs(g) for g in gammas):.3f}   "
                  f"|beta|_max={max(abs(b) for b in betas):.3f}")

    csv_f.close()
    if tb is not None:
        tb.close()

    final = params.detach().cpu().numpy()
    np.save(log_dir / "params_final.npy", final)

    print("\nFinal sample histogram (top 5 valid):")
    report(counts, n_items, values, weights, max_w, top_k=5)
    print(f"\nlogs   : {log_dir / 'metrics.csv'}")
    print(f"tb     : {log_dir / 'tb'}")
    print(f"params : {log_dir / 'params_final.npy'}")


if __name__ == "__main__":
    main()
