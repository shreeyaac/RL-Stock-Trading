"""Train the DQN agent on CartPole-v1 as a correctness check on the RL code.

CartPole is solved at an average return of 475 over 100 consecutive episodes.
Running this first proves the replay buffer, target network and Double-DQN
update work before the same agent is pointed at a noisier trading signal.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque

import numpy as np

from .dqn import DQNAgent, DQNConfig

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
SOLVED_THRESHOLD = 475.0


def make_env(render: bool = False):
    import gymnasium as gym

    return gym.make("CartPole-v1", render_mode="human" if render else None)


def train(episodes: int = 400, seed: int = 0, target: float = SOLVED_THRESHOLD,
          verbose: bool = True) -> dict:
    env = make_env()
    cfg = DQNConfig(
        state_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        hidden=(128, 128),
        lr=1e-3,
        eps_decay_steps=8_000,
        warmup=1_000,
        target_sync=250,
        seed=seed,
    )
    agent = DQNAgent(cfg)

    os.makedirs(RESULTS, exist_ok=True)
    ckpt = os.path.join(RESULTS, "dqn_cartpole.pt")

    history: list[float] = []
    window: deque = deque(maxlen=100)
    solved_at: int | None = None
    best_avg = -np.inf

    for ep in range(1, episodes + 1):
        state, _ = env.reset(seed=seed + ep)
        total, done = 0.0, False

        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            # Only a real failure should bootstrap to zero; a time-limit
            # truncation is not a terminal state for the value function.
            agent.remember(state, action, reward, next_state, terminated)
            agent.learn()
            state = next_state
            total += reward

        history.append(total)
        window.append(total)
        avg = float(np.mean(window))

        # Checkpoint on the best rolling average, not the last episode — DQN
        # policies oscillate and the final weights are often not the best ones.
        if len(window) >= 20 and avg > best_avg:
            best_avg = avg
            agent.save(ckpt)

        if solved_at is None and len(window) == 100 and avg >= target:
            solved_at = ep
            if verbose:
                print(f"  solved at episode {ep} (100-ep avg {avg:.1f})")
            break

        if verbose and ep % 25 == 0:
            print(f"  ep {ep:4d} | return {total:6.1f} | avg100 {avg:6.1f} "
                  f"| eps {agent.epsilon:.3f}")

    env.close()

    if solved_at is not None or best_avg <= -np.inf:
        agent.save(ckpt)

    summary = {
        "episodes_run": len(history),
        "best_episode_return": float(np.max(history)),
        "best_avg_100": float(best_avg),
        "final_avg_100": float(np.mean(list(window))),
        "solved_at_episode": solved_at,
        "solved": solved_at is not None,
    }
    # Evaluate the checkpoint here so the saved summary is self-contained; the
    # README is generated from this file and must not depend on the caller.
    summary["greedy_eval_avg_20"] = evaluate()

    with open(os.path.join(RESULTS, "cartpole_history.json"), "w") as fh:
        json.dump({"returns": history, "summary": summary}, fh, indent=2)
    return summary


def evaluate(episodes: int = 20, seed: int = 123) -> float:
    """Greedy rollout of the saved policy."""
    env = make_env()
    cfg = DQNConfig(state_dim=env.observation_space.shape[0],
                    n_actions=env.action_space.n, seed=seed)
    agent = DQNAgent(cfg)
    agent.load(os.path.join(RESULTS, "dqn_cartpole.pt"))

    scores = []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            state, reward, term, trunc, _ = env.step(agent.act(state, greedy=True))
            done = term or trunc
            total += reward
        scores.append(total)
    env.close()
    return float(np.mean(scores))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("Training DQN on CartPole-v1")
    summary = train(episodes=args.episodes, seed=args.seed)
    print(json.dumps(summary, indent=2))
