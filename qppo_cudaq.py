from __future__ import annotations

import argparse
import math
import random
from collections import deque
from datetime import datetime

import cudaq
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter


cudaq.set_target("nvidia", option="fp64") if cudaq.has_target("nvidia") \
    else cudaq.set_target("qpp-cpu")
print(f"target = {cudaq.get_target().name}, "
      f"gpus = {cudaq.num_available_gpus()}")

N_QUBITS = 9
N_LAYERS = 2
SHIFT = math.pi / 2


def make_qpolicy_kernel(n_qubits: int, n_layers: int):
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
                if code == 0:
                    rx(theta, q[i])
                elif code == 1:
                    ry(theta, q[i])
                else:
                    rz(theta, q[i])
            for i in range(n_qubits - 1):
                z.ctrl(q[i], q[i + 1])
    return qpolicy


_KERNEL = make_qpolicy_kernel(N_QUBITS, N_LAYERS)
_OBS = [cudaq.spin.z(i) for i in range(N_QUBITS)]


def _observe_batch(inputs_batch: np.ndarray,
                   weights: np.ndarray,
                   gate_codes: np.ndarray) -> np.ndarray:
    w = [float(x) for x in weights.tolist()]
    g = [int(x) for x in gate_codes.tolist()]
    out = np.empty((inputs_batch.shape[0], N_QUBITS), dtype=np.float64)
    for b in range(inputs_batch.shape[0]):
        row = [float(x) for x in inputs_batch[b].tolist()]
        for i in range(N_QUBITS):
            res = cudaq.observe(_KERNEL, _OBS[i], row, w, g)
            out[b, i] = float(res.expectation())
    return out


class QLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights, gate_codes):
        ctx.save_for_backward(inputs, weights, gate_codes)
        out = _observe_batch(
            inputs.detach().cpu().numpy(),
            weights.detach().cpu().numpy(),
            gate_codes.detach().cpu().numpy().astype(np.int64),
        )
        return torch.from_numpy(out).to(inputs.device, dtype=inputs.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        inputs, weights, gate_codes = ctx.saved_tensors
        in_np = inputs.detach().cpu().numpy()
        w_np = weights.detach().cpu().numpy()
        g_np = gate_codes.detach().cpu().numpy().astype(np.int64)
        n = w_np.size
        grad = np.zeros((in_np.shape[0], n, N_QUBITS), dtype=np.float64)
        for k in range(n):
            wp, wm = w_np.copy(), w_np.copy()
            wp[k] += SHIFT
            wm[k] -= SHIFT
            grad[:, k, :] = 0.5 * (
                _observe_batch(in_np, wp, g_np)
                - _observe_batch(in_np, wm, g_np)
            )
        d_w = np.einsum("bi,bki->k",
                        grad_out.detach().cpu().numpy(), grad)
        return None, torch.from_numpy(d_w).to(weights.device,
                                              dtype=weights.dtype), None


class HybridActor(nn.Module):
    def __init__(self, state_size: int, action_size: int):
        super().__init__()
        self.fc_in = nn.Linear(state_size, 64)
        self.fc_to_q = nn.Linear(64, N_QUBITS)
        self.fc_from_q = nn.Linear(N_QUBITS, 64)
        self.fc_out = nn.Linear(64, action_size)
        self.q_weights = nn.Parameter(
            0.1 * torch.randn(N_LAYERS * N_QUBITS, dtype=torch.float64))
        codes = torch.randint(0, 3, (N_LAYERS * N_QUBITS,), dtype=torch.int64)
        self.register_buffer("gate_codes", codes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc_in(x))
        x = math.pi * torch.tanh(self.fc_to_q(x))
        x = QLayer.apply(x.to(torch.float64),
                         self.q_weights,
                         self.gate_codes).to(x.dtype)
        x = F.relu(self.fc_from_q(x))
        return F.softmax(self.fc_out(x), dim=-1)


class Critic(nn.Module):
    def __init__(self, state_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PPOAgent:
    def __init__(self, state_size, action_size, gamma=0.99, lam=0.95,
                 clip_eps=0.2, lr=3e-4, entropy_coef=1e-3, ppo_loss="clip"):
        self.gamma, self.lam = gamma, lam
        self.clip_eps, self.entropy_coef = clip_eps, entropy_coef
        self.ppo_loss = ppo_loss
        self.actor = HybridActor(state_size, action_size)
        self.critic = Critic(state_size)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr)

    @torch.no_grad()
    def act(self, state):
        s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        probs = self.actor(s).squeeze(0)
        a = torch.multinomial(probs, num_samples=1).item()
        return a, math.log(probs[a].item() + 1e-12)

    def gae(self, rewards, values, dones):
        adv = np.zeros(len(rewards), dtype=np.float32)
        g = 0.0
        for t in reversed(range(len(rewards))):
            next_v = 0.0 if t == len(rewards) - 1 or dones[t] else values[t + 1]
            delta = rewards[t] + self.gamma * next_v - values[t]
            g = delta + self.gamma * self.lam * (0.0 if dones[t] else g)
            adv[t] = g
        returns = adv + np.asarray(values, dtype=np.float32)
        return adv, returns

    def update(self, traj, K=4):
        states = torch.as_tensor(np.asarray(traj["s"]), dtype=torch.float32)
        actions = torch.as_tensor(traj["a"], dtype=torch.int64)
        old_logp = torch.as_tensor(traj["logp"], dtype=torch.float32)
        adv = torch.as_tensor(traj["adv"], dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        returns = torch.as_tensor(traj["ret"], dtype=torch.float32)

        for _ in range(K):
            probs = self.actor(states)
            logp = torch.log(probs.gather(1, actions.unsqueeze(1))
                                  .squeeze(1) + 1e-12)
            ratio = torch.exp(logp - old_logp)
            entropy = -(probs * (probs + 1e-12).log()).sum(-1).mean()
            if self.ppo_loss == "clip":
                p1 = ratio * adv
                p2 = torch.clamp(ratio,
                                 1 - self.clip_eps,
                                 1 + self.clip_eps) * adv
                policy_loss = -torch.min(p1, p2).mean()
            else:
                kl = (old_logp - logp).mean()
                policy_loss = -(ratio * adv).mean() + 0.01 * kl
            policy_loss = policy_loss - self.entropy_coef * entropy

            self.opt_a.zero_grad(set_to_none=True)
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.opt_a.step()

            v_pred = self.critic(states)
            value_loss = F.mse_loss(v_pred, returns)
            self.opt_c.zero_grad(set_to_none=True)
            value_loss.backward()
            self.opt_c.step()

        return {"policy_loss": policy_loss.item(),
                "value_loss": value_loss.item(),
                "entropy": entropy.item()}


def train(episodes=200, rollout_len=512, ppo_loss="clip", seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    agent = PPOAgent(env.observation_space.shape[0],
                     env.action_space.n, ppo_loss=ppo_loss)
    log_dir = "runs/qppo_" + datetime.now().strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(log_dir)
    score_window = deque(maxlen=20)

    step = 0
    for ep in range(episodes):
        traj = {"s": [], "a": [], "r": [], "logp": [], "v": [], "d": []}
        state, _ = env.reset(seed=seed + ep)
        ep_ret = 0.0
        for _ in range(rollout_len):
            a, logp = agent.act(state)
            with torch.no_grad():
                v = agent.critic(torch.as_tensor(state,
                                                  dtype=torch.float32)).item()
            next_state, r, term, trunc, _ = env.step(a)
            done = term or trunc
            traj["s"].append(state); traj["a"].append(a)
            traj["r"].append(r); traj["logp"].append(logp)
            traj["v"].append(v); traj["d"].append(done)
            ep_ret += r; state = next_state; step += 1
            if done:
                state, _ = env.reset(seed=seed + ep + step)
                break

        adv, ret = agent.gae(traj["r"], traj["v"], traj["d"])
        traj["adv"], traj["ret"] = adv, ret
        stats = agent.update(traj, K=4)
        score_window.append(ep_ret)

        writer.add_scalar("episode/return", ep_ret, ep)
        writer.add_scalar("episode/return_avg20", np.mean(score_window), ep)
        for k, v in stats.items():
            writer.add_scalar(f"loss/{k}", v, ep)

        print(f"ep {ep:4d}  return={ep_ret:6.1f}  "
              f"avg20={np.mean(score_window):6.1f}  "
              f"pi={stats['policy_loss']:+.3f}  "
              f"v={stats['value_loss']:+.3f}  "
              f"H={stats['entropy']:+.3f}")

    env.close(); writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--ppo-loss", choices=["clip", "kl"], default="clip")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train(episodes=args.episodes, ppo_loss=args.ppo_loss, seed=args.seed)
