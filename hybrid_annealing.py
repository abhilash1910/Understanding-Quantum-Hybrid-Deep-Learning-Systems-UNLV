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

from annealing import (
    N_QUBITS, EDGES, J_COUPLINGS, H_BIASES,
    make_anneal_kernel, build_angles, problem_hamiltonian,
    classical_ground_state, _count,
)


class _AnnealEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, schedule: torch.Tensor, total_time: float,
                kernel, H_obs, edges_flat: list):
        ctx.save_for_backward(schedule)
        ctx.total_time = float(total_time)
        ctx.kernel = kernel
        ctx.H_obs = H_obs
        ctx.edges_flat = edges_flat
        s_list = [float(x) for x in schedule.detach().cpu().tolist()]
        n_steps = len(s_list)
        dt = ctx.total_time / n_steps
        coupling, field, driver = build_angles(s_list, dt)
        res = cudaq.observe(kernel, H_obs, coupling, field, driver, edges_flat)
        return torch.tensor(float(res.expectation()),
                            dtype=schedule.dtype, device=schedule.device)

    @staticmethod
    def backward(ctx, grad_out):
        (schedule,) = ctx.saved_tensors
        s_np = schedule.detach().cpu().numpy().astype(np.float64)
        n_steps = s_np.size
        dt = ctx.total_time / n_steps
        eps = 1e-3

        def energy(s_arr):
            coupling, field, driver = build_angles(s_arr.tolist(), dt)
            res = cudaq.observe(ctx.kernel, ctx.H_obs,
                                coupling, field, driver, ctx.edges_flat)
            return float(res.expectation())

        e0 = energy(s_np)
        grad = np.zeros_like(s_np)
        for k in range(n_steps):
            sp = s_np.copy()
            sp[k] = min(1.0, sp[k] + eps)
            grad[k] = (energy(sp) - e0) / eps
        return (grad_out * torch.from_numpy(grad).to(schedule.device,
                                                     schedule.dtype),
                None, None, None, None)


class ScheduleMLP(nn.Module):
    def __init__(self, n_steps: int, hidden: int = 32):
        super().__init__()
        self.n_steps = n_steps
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].bias.zero_()

    def forward(self) -> torch.Tensor:
        tau = torch.linspace(0.0, 1.0, self.n_steps).unsqueeze(-1)
        raw = self.net(tau).squeeze(-1)
        return torch.sigmoid(raw + 4.0 * (tau.squeeze(-1) - 0.5))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--time", type=float, default=10.0)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--target", default="nvidia")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-dir", default="runs/qa_" +
                   datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()

    cudaq.set_target(args.target if cudaq.has_target(args.target) else "qpp-cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    edges_flat = [q for e in EDGES for q in e]
    kernel = make_anneal_kernel(N_QUBITS, args.steps)
    H_obs = problem_hamiltonian()

    gs_energy, gs_states = classical_ground_state()
    print(f"target : {cudaq.get_target().name}")
    print(f"qubits : {N_QUBITS}    schedule steps : {args.steps}    T : {args.time}")
    print(f"GS energy (classical) : {gs_energy:.4f}    GS bitstrings : {gs_states}")
    print(f"log dir : {args.log_dir}\n")

    log_dir = Path(args.log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    csv_f = open(log_dir / "metrics.csv", "w", newline="")
    csv_w = csv.writer(csv_f); csv_w.writerow(["epoch", "energy", "p_ground"])
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(log_dir / "tb"))
    except Exception:
        tb = None

    model = ScheduleMLP(args.steps, hidden=args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    init_schedule = model().detach().cpu().numpy().copy()
    np.save(log_dir / "schedule_init.npy", init_schedule)

    for epoch in range(args.epochs):
        s = model()
        energy = _AnnealEnergy.apply(s, args.time, kernel, H_obs, edges_flat)
        opt.zero_grad(set_to_none=True)
        energy.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            s_eval = [float(x) for x in model().tolist()]
            dt = args.time / args.steps
            coupling, field, driver = build_angles(s_eval, dt)
            counts = cudaq.sample(kernel, coupling, field, driver, edges_flat,
                                  shots_count=args.shots)
            p_gs = sum(_count(counts, b) for b in gs_states) / args.shots

        csv_w.writerow([epoch, float(energy.item()), float(p_gs)])
        csv_f.flush()
        if tb is not None:
            tb.add_scalar("loss/energy", float(energy.item()), epoch)
            tb.add_scalar("metric/p_ground", float(p_gs), epoch)

        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d}   <H>={float(energy):+.4f}   "
                  f"P(GS)={p_gs:.3f}   "
                  f"s[0]={s_eval[0]:.3f}  s[mid]={s_eval[len(s_eval)//2]:.3f}  "
                  f"s[-1]={s_eval[-1]:.3f}")

    csv_f.close()
    if tb is not None:
        tb.close()

    final_schedule = model().detach().cpu().numpy()
    np.save(log_dir / "schedule_final.npy", final_schedule)

    print(f"\nfinal residual energy : {float(energy.item()) - gs_energy:+.4f}")
    print(f"final P(ground state) : {p_gs:.4f}")
    print(f"\nlogs    : {log_dir / 'metrics.csv'}")
    print(f"tb      : {log_dir / 'tb'}")
    print(f"init s  : {log_dir / 'schedule_init.npy'}")
    print(f"final s : {log_dir / 'schedule_final.npy'}")


if __name__ == "__main__":
    main()
