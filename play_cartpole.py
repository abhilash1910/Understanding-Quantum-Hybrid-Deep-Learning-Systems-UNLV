from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch


def random_action(_state, n_actions: int) -> int:
    return int(np.random.randint(n_actions))


def trained_action(agent, state) -> int:
    with torch.no_grad():
        s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        probs = agent.actor(s).squeeze(0)
        return int(torch.argmax(probs).item())


def record_episode(env, policy_fn, max_steps: int = 500):
    frames: list[np.ndarray] = []
    state, _ = env.reset()
    total = 0.0
    for _ in range(max_steps):
        frames.append(env.render())
        action = policy_fn(state)
        state, r, term, trunc, _ = env.step(action)
        total += r
        if term or trunc:
            break
    return frames, total


def maybe_train(train_episodes: int):
    if train_episodes <= 0:
        return None
    from qppo_cudaq import PPOAgent
    env = gym.make("CartPole-v1")
    agent = PPOAgent(env.observation_space.shape[0], env.action_space.n)
    print(f"training fresh agent for {train_episodes} episodes...")
    for ep in range(train_episodes):
        traj = {"s": [], "a": [], "r": [], "logp": [], "v": [], "d": []}
        state, _ = env.reset()
        ep_ret = 0.0
        for _ in range(256):
            a, logp = agent.act(state)
            with torch.no_grad():
                v = agent.critic(torch.as_tensor(state, dtype=torch.float32)).item()
            ns, r, term, trunc, _ = env.step(a)
            done = term or trunc
            traj["s"].append(state); traj["a"].append(a)
            traj["r"].append(r); traj["logp"].append(logp)
            traj["v"].append(v); traj["d"].append(done)
            ep_ret += r; state = ns
            if done:
                state, _ = env.reset()
                break
        adv, ret = agent.gae(traj["r"], traj["v"], traj["d"])
        traj["adv"], traj["ret"] = adv, ret
        agent.update(traj, K=4)
        print(f"  ep {ep:3d}  return={ep_ret:.1f}")
    env.close()
    return agent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["random", "trained"], default="random")
    p.add_argument("--train-episodes", type=int, default=20,
                   help="(trained policy only) episodes to train before recording")
    p.add_argument("--episodes", type=int, default=3, help="rollouts to record")
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--out", default="cartpole.mp4")
    p.add_argument("--gif", default="cartpole.gif")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    np.random.seed(args.seed); torch.manual_seed(args.seed)

    env = gym.make("CartPole-v1", render_mode="rgb_array")

    if args.policy == "trained":
        agent = maybe_train(args.train_episodes)
        policy_fn = lambda s: trained_action(agent, s)
    else:
        policy_fn = lambda s: random_action(s, env.action_space.n)

    all_frames: list[np.ndarray] = []
    for ep in range(args.episodes):
        frames, ret = record_episode(env, policy_fn, args.max_steps)
        print(f"episode {ep}: return={ret:.1f}, frames={len(frames)}")
        all_frames.extend(frames)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, all_frames, fps=30, codec="libx264")
    imageio.mimsave(args.gif, all_frames[::2], fps=15)
    print(f"wrote {args.out}  ({len(all_frames)} frames)")
    print(f"wrote {args.gif}")

    env.close()


if __name__ == "__main__":
    main()
