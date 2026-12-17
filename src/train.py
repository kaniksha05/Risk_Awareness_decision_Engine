"""Multi-seed training and 5-policy evaluation pipeline (Blackjack-v1)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import gymnasium as gym
import numpy as np

from src.agent import ACTION_HIT, ACTION_STICK, State, TabularQLearningAgent

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"


def evaluate_policy(
    policy_fn: Callable[[State], int],
    n_episodes: int = 200_000,
    seed: int = 123,
) -> Dict[str, float]:
    """Evaluate a policy on Blackjack-v1, including bust (limit-breach) rate."""
    env = gym.make("Blackjack-v1", sab=True)
    rewards = np.zeros(n_episodes, dtype=np.float64)
    wins = 0
    draws = 0
    losses = 0
    busts = 0
    total_hits = 0

    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed + ep)
        terminated = False
        truncated = False
        ep_reward = 0.0
        while not (terminated or truncated):
            action = policy_fn(state)
            if action == ACTION_HIT:
                total_hits += 1
            state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)

        rewards[ep] = ep_reward
        if state[0] > 21:
            busts += 1
        if ep_reward > 0:
            wins += 1
        elif ep_reward < 0:
            losses += 1
        else:
            draws += 1

    env.close()
    return {
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "win_rate": wins / n_episodes,
        "draw_rate": draws / n_episodes,
        "loss_rate": losses / n_episodes,
        "bust_rate": busts / n_episodes,
        "hits_per_episode": total_hits / n_episodes,
    }


def compute_policy_stability(
    prev_snapshot: Dict[State, int] | None, curr_snapshot: Dict[State, int]
) -> float:
    """Fraction of decision states whose greedy action did not change."""
    if prev_snapshot is None:
        return 0.0
    unchanged = sum(
        1 for s, a in curr_snapshot.items() if prev_snapshot.get(s) == a
    )
    return unchanged / len(curr_snapshot)


def train_single_seed(
    seed: int,
    n_episodes: int = 300_000,
    eval_interval: int = 15_000,
    eval_episodes: int = 10_000,
) -> Tuple[TabularQLearningAgent, List[Dict[str, float]]]:
    """Train one Tabular Q-Learning agent and log greedy checkpoints."""
    env = gym.make("Blackjack-v1", sab=True)
    agent = TabularQLearningAgent(
        n_actions=env.action_space.n,
        learning_rate=0.01,
        discount_factor=0.95,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.99998,
        seed=seed,
    )

    history: List[Dict[str, float]] = []
    init_stats = evaluate_policy(
        lambda s: agent.select_action(s, greedy=True),
        n_episodes=eval_episodes,
        seed=500_000 + seed * 1_000,
    )
    prev_snapshot = agent.get_policy_snapshot()
    history.append(
        {
            "episode": 0,
            "epsilon": agent.epsilon,
            "policy_stability": 0.0,
            **init_stats,
        }
    )

    for ep in range(1, n_episodes + 1):
        state, _ = env.reset(seed=seed * 1_000_000 + ep)
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = agent.select_action(state, greedy=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.update(state, action, float(reward), next_state, terminated)
            state = next_state
        agent.decay_epsilon()

        if ep % eval_interval == 0:
            stats = evaluate_policy(
                lambda s: agent.select_action(s, greedy=True),
                n_episodes=eval_episodes,
                seed=500_000 + seed * 100_000 + ep,
            )
            curr_snapshot = agent.get_policy_snapshot()
            stability = compute_policy_stability(prev_snapshot, curr_snapshot)
            prev_snapshot = curr_snapshot
            history.append(
                {
                    "episode": ep,
                    "epsilon": agent.epsilon,
                    "policy_stability": stability,
                    **stats,
                }
            )

    env.close()
    return agent, history


def train_and_evaluate(
    seeds: Tuple[int, ...] = (42, 100, 2026),
    n_episodes: int = 300_000,
    eval_interval: int = 15_000,
    eval_episodes: int = 10_000,
    final_eval_episodes: int = 200_000,
) -> Dict:
    """Train 3 seeds, aggregate curves, and evaluate 5 policies on 200k episodes."""
    print(f"Training {len(seeds)} seeds x {n_episodes:,} episodes...")
    all_histories: List[List[Dict[str, float]]] = []
    agents: List[TabularQLearningAgent] = []

    for idx, s in enumerate(seeds, start=1):
        agent, hist = train_single_seed(
            seed=s,
            n_episodes=n_episodes,
            eval_interval=eval_interval,
            eval_episodes=eval_episodes,
        )
        agents.append(agent)
        all_histories.append(hist)
        last = hist[-1]
        print(
            f"  Seed {idx} (seed={s}) done | avg_reward={last['avg_reward']:+.4f} | "
            f"win={last['win_rate']*100:.2f}% | bust={last['bust_rate']*100:.2f}% | "
            f"stability={last['policy_stability']*100:.1f}%"
        )

    # Aggregate multi-seed learning curves (mean & std across seeds)
    n_pts = len(all_histories[0])
    agg_history: List[Dict[str, float]] = []
    for i in range(n_pts):
        ep = all_histories[0][i]["episode"]
        eps = all_histories[0][i]["epsilon"]
        rewards = [h[i]["avg_reward"] for h in all_histories]
        wins = [h[i]["win_rate"] for h in all_histories]
        busts = [h[i]["bust_rate"] for h in all_histories]
        stabs = [h[i]["policy_stability"] for h in all_histories]
        agg_history.append(
            {
                "episode": ep,
                "epsilon": eps,
                "avg_reward_mean": float(np.mean(rewards)),
                "avg_reward_std": float(np.std(rewards)),
                "win_rate_mean": float(np.mean(wins)),
                "win_rate_std": float(np.std(wins)),
                "bust_rate_mean": float(np.mean(busts)),
                "bust_rate_std": float(np.std(busts)),
                "stability_mean": float(np.mean(stabs)),
                "stability_std": float(np.std(stabs)),
            }
        )

    # Ensemble-averaged Q-table across the 3 seeds for deployment
    ensemble_agent = TabularQLearningAgent(seed=seeds[0])
    all_states = set().union(*(a.q_table.keys() for a in agents))
    for st in all_states:
        ensemble_agent.q_table[st] = np.mean([a.q_table[st] for a in agents], axis=0)

    print(f"\nEvaluating 5 policies on {final_eval_episodes:,} held-out episodes...")
    rng_rand = np.random.default_rng(777)
    policies = {
        "random_policy": ("Random Policy", lambda _s: int(rng_rand.integers(2))),
        "always_stick": ("Always Stick (Zero-Risk)", lambda _s: ACTION_STICK),
        "aggressive_hit_20": (
            "Aggressive (Hit < 20)",
            lambda s: ACTION_HIT if s[0] < 20 else ACTION_STICK,
        ),
        "rule_based_stick_17": (
            "Rule-Based (Stick ≥ 17)",
            lambda s: ACTION_STICK if s[0] >= 17 else ACTION_HIT,
        ),
        "learned_q_policy": (
            "Learned Q-Policy (3-Seed)",
            lambda s: ensemble_agent.select_action(s, greedy=True),
        ),
    }

    eval_results: Dict[str, Dict[str, float]] = {}
    for key, (label, fn) in policies.items():
        res = evaluate_policy(fn, n_episodes=final_eval_episodes, seed=9_000_000)
        eval_results[key] = {"label": label, **res}
        print(
            f"  {label:<26} | reward={res['avg_reward']:+.4f} | "
            f"win={res['win_rate']*100:5.2f}% | draw={res['draw_rate']*100:5.2f}% | "
            f"loss={res['loss_rate']*100:5.2f}% | bust={res['bust_rate']*100:5.2f}%"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ensemble_agent.save(OUTPUT_DIR / "q_table.pkl")

    # Save CSV comparison table
    csv_path = OUTPUT_DIR / "policy_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["policy", "avg_reward", "win_rate", "draw_rate", "loss_rate", "bust_rate", "hits_per_episode"]
        )
        for key, row in eval_results.items():
            writer.writerow(
                [
                    row["label"],
                    f"{row['avg_reward']:.5f}",
                    f"{row['win_rate']:.5f}",
                    f"{row['draw_rate']:.5f}",
                    f"{row['loss_rate']:.5f}",
                    f"{row['bust_rate']:.5f}",
                    f"{row['hits_per_episode']:.5f}",
                ]
            )

    metrics = {
        "config": {
            "environment": "Blackjack-v1 (sab=True)",
            "algorithm": "Tabular Q-Learning (3-Seed Ensemble)",
            "seeds": list(seeds),
            "episodes_per_seed": n_episodes,
            "final_eval_episodes": final_eval_episodes,
            "learning_rate": 0.01,
            "discount_factor": 0.95,
            "epsilon_start": 1.0,
            "epsilon_end": 0.05,
            "epsilon_decay": 0.99998,
            "states_visited": len(all_states),
        },
        "policies": eval_results,
        "history": agg_history,
    }

    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    train_and_evaluate()
