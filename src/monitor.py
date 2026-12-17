"""Controlled stress-test simulation for production monitoring & safe-mode circuit breaker.

NOTE: This module runs a controlled synthetic stress test inside Gymnasium Blackjack-v1
by artificially injecting adverse outcomes into the simulator. It is NOT a real-world
market experiment; its purpose is to verify that our monitoring alerts, retrain triggers,
and safe-mode circuit breaker work as designed under escalating regime shifts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from src.agent import ACTION_HIT, ACTION_STICK, TabularQLearningAgent

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def run_monitoring_demo(
    n_windows: int = 30,
    window_size: int = 2_000,
    moderate_stress_window: int = 16,
    severe_stress_window: int = 21,
    seed: int = 2026,
) -> Dict:
    """Run a 30-window controlled stress test with two-stage synthetic drift injection.

    Stages (controlled synthetic stress inside Blackjack-v1):
      - Windows 0..15  (Baseline): Normal Blackjack-v1 dynamics.
      - Windows 16..20 (Moderate Stress): Artificially inject 14% adverse breach on Hit
        and 10% margin-loss conversion -> triggers 3-SE reward alert, retrain trigger,
        and +5 pp bust-rate warning.
      - Windows 21..29 (Severe Stress): Escalate synthetic breach injection to 30% on Hit
        -> crosses +10 pp hard bust limit and activates Safe-Mode Fallback (conservative
        Stick >= 15), visibly pulling bust rate back below the hard ceiling.
    """
    with (OUTPUT_DIR / "metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    val_ref = metrics["policies"]["learned_q_policy"]
    ref_reward = val_ref["avg_reward"]
    ref_win = val_ref["win_rate"]
    ref_bust = val_ref["bust_rate"]
    ref_se = val_ref["std_reward"] / np.sqrt(window_size)

    reward_alert_thr = ref_reward - 3.0 * ref_se
    bust_warn_thr = ref_bust + 0.05
    bust_hard_thr = ref_bust + 0.10

    agent = TabularQLearningAgent()
    agent.load(OUTPUT_DIR / "q_table.pkl")

    env = gym.make("Blackjack-v1", sab=True)
    rng = np.random.default_rng(seed)

    windows: List[Dict[str, float]] = []
    first_alert = None
    retrain_trigger = None
    safe_mode_window = None
    consecutive_alerts = 0
    in_safe_mode = False

    for w in range(n_windows):
        if w >= severe_stress_window:
            stress_level = "severe"
            inject_breach_p = 0.30
            inject_spread_loss_p = 0.12
        elif w >= moderate_stress_window:
            stress_level = "moderate"
            inject_breach_p = 0.14
            inject_spread_loss_p = 0.10
        else:
            stress_level = "none"
            inject_breach_p = 0.0
            inject_spread_loss_p = 0.0

        rewards = np.zeros(window_size, dtype=np.float64)
        wins = 0
        busts = 0
        safe_mode_used = in_safe_mode

        for ep in range(window_size):
            state, _ = env.reset(seed=seed * 100_000 + w * window_size + ep)
            terminated = False
            truncated = False
            ep_reward = 0.0
            busted = False

            while not (terminated or truncated):
                if safe_mode_used:
                    # Safe-mode fallback: conservative cap (Stick >= 15) to halt breaches
                    action = ACTION_STICK if state[0] >= 15 else ACTION_HIT
                else:
                    action = agent.select_action(state, greedy=True)

                state, reward, terminated, truncated, _ = env.step(action)
                ep_reward += float(reward)

                # Controlled synthetic stress injection on Hit
                if inject_breach_p > 0 and not terminated and action == ACTION_HIT and rng.random() < inject_breach_p:
                    ep_reward = -1.0
                    busted = True
                    terminated = True

            if state[0] > 21:
                busted = True

            if inject_spread_loss_p > 0 and not busted and ep_reward > 0 and rng.random() < inject_spread_loss_p:
                ep_reward = -1.0

            rewards[ep] = ep_reward
            if ep_reward > 0:
                wins += 1
            if busted:
                busts += 1

        avg_rew = float(np.mean(rewards))
        win_r = wins / window_size
        bust_r = busts / window_size

        is_alert = avg_rew < reward_alert_thr
        if is_alert:
            consecutive_alerts += 1
            if first_alert is None:
                first_alert = w
            if consecutive_alerts >= 2 and retrain_trigger is None:
                retrain_trigger = w
        else:
            consecutive_alerts = 0

        # Trigger safe-mode circuit breaker for subsequent windows when hard bust limit is breached
        triggered_safe_mode_here = False
        if bust_r > bust_hard_thr and safe_mode_window is None:
            safe_mode_window = w
            in_safe_mode = True
            triggered_safe_mode_here = True

        windows.append(
            {
                "window": w,
                "stress_level": stress_level,
                "safe_mode_active": safe_mode_used,
                "triggered_safe_mode": triggered_safe_mode_here,
                "avg_reward": avg_rew,
                "win_rate": win_r,
                "bust_rate": bust_r,
            }
        )

    env.close()

    pre = [x for x in windows if x["stress_level"] == "none"]
    mod = [x for x in windows if x["stress_level"] == "moderate"]
    sev_pre_safe = [x for x in windows if x["stress_level"] == "severe" and not x["safe_mode_active"]]
    sev_safe = [x for x in windows if x["safe_mode_active"]]

    summary = {
        "experiment_type": "Controlled synthetic stress test inside Gymnasium Blackjack-v1 (not real market data)",
        "n_windows": n_windows,
        "window_size": window_size,
        "moderate_stress_window": moderate_stress_window,
        "severe_stress_window": severe_stress_window,
        "first_alert": first_alert,
        "retrain_trigger": retrain_trigger,
        "safe_mode_window": safe_mode_window,
        "safe_mode_active_from": (safe_mode_window + 1) if safe_mode_window is not None else None,
        "ref_reward": ref_reward,
        "ref_win": ref_win,
        "ref_bust": ref_bust,
        "reward_alert_threshold": float(reward_alert_thr),
        "bust_warn_threshold": float(bust_warn_thr),
        "bust_hard_threshold": float(bust_hard_thr),
        "pre_stress_avg_reward": float(np.mean([x["avg_reward"] for x in pre])),
        "pre_stress_bust_rate": float(np.mean([x["bust_rate"] for x in pre])),
        "moderate_stress_bust_rate": float(np.mean([x["bust_rate"] for x in mod])),
        "severe_stress_peak_bust_rate": float(max(x["bust_rate"] for x in sev_pre_safe)) if sev_pre_safe else None,
        "safe_mode_bust_rate": float(np.mean([x["bust_rate"] for x in sev_safe])) if sev_safe else None,
        "windows": windows,
    }

    with (OUTPUT_DIR / "monitoring_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_monitoring_demo(summary, OUTPUT_DIR / "monitoring_demo.png")
    print(
        f"Controlled stress test complete | moderate@{moderate_stress_window} | "
        f"alert@{first_alert} | retrain@{retrain_trigger} | "
        f"severe@{severe_stress_window} | safe_mode_triggered@{safe_mode_window} "
        f"(active from W{summary['safe_mode_active_from']}) | "
        f"peak_bust={summary['severe_stress_peak_bust_rate']*100:.1f}% -> "
        f"safe_mode_bust={summary['safe_mode_bust_rate']*100:.1f}%"
    )
    return summary


def plot_monitoring_demo(summary: Dict, save_path: Path) -> None:
    """Plot 3-panel controlled stress test showing alert, retrain trigger, and safe-mode recovery."""
    wins = summary["windows"]
    xs = [w["window"] for w in wins]
    rewards = [w["avg_reward"] for w in wins]
    win_rates = [w["win_rate"] * 100.0 for w in wins]
    bust_rates = [w["bust_rate"] * 100.0 for w in wins]

    mod_w = summary["moderate_stress_window"]
    sev_w = summary["severe_stress_window"]
    retrain_w = summary["retrain_trigger"]
    safe_start = summary["safe_mode_active_from"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel 1: Rolling Average Reward
    ax = axes[0]
    ax.set_facecolor(LIGHT_BG)
    ax.plot(xs, rewards, color=NAVY, lw=2.2, marker="o", ms=3.5, label="Simulated Avg Reward")
    ax.axhline(summary["ref_reward"], color=SLATE, ls="--", lw=1.4, label="Validation Ref")
    ax.axhline(summary["reward_alert_threshold"], color=CORAL, ls="-", lw=1.6, label="Alert (Ref − 3 SE)")
    ax.axvline(mod_w - 0.5, color=AMBER, ls=":", lw=1.7, label=f"Injected Stress (W{mod_w})")
    if retrain_w is not None:
        ax.axvline(retrain_w, color=CORAL, ls="-", lw=2.2, alpha=0.45, label=f"Retrain Trigger (W{retrain_w})")
    if safe_start is not None:
        ax.axvspan(safe_start - 0.5, xs[-1] + 0.5, color=TEAL, alpha=0.11, label=f"Safe-Mode Active (W{safe_start}+)")
    ax.set_title("Rolling Average Reward", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Monitoring Window (2,000 simulated decisions)", fontsize=9.6)
    ax.set_ylabel("Mean Reward", fontsize=9.6)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.4, loc="lower left", framealpha=0.92)

    # Panel 2: Rolling Win Rate
    ax = axes[1]
    ax.set_facecolor(LIGHT_BG)
    ax.plot(xs, win_rates, color=TEAL, lw=2.2, marker="o", ms=3.5, label="Simulated Win Rate")
    ax.axhline(summary["ref_win"] * 100.0, color=SLATE, ls="--", lw=1.4, label="Validation Ref")
    ax.axvline(mod_w - 0.5, color=AMBER, ls=":", lw=1.7, label=f"Moderate Stress (W{mod_w})")
    ax.axvline(sev_w - 0.5, color=CORAL, ls=":", lw=1.7, label=f"Severe Stress (W{sev_w})")
    if safe_start is not None:
        ax.axvspan(safe_start - 0.5, xs[-1] + 0.5, color=TEAL, alpha=0.11, label=f"Safe-Mode Active (W{safe_start}+)")
    ax.set_title("Rolling Profitable Outcome (Win) Rate", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Monitoring Window (2,000 simulated decisions)", fontsize=9.6)
    ax.set_ylabel("Win Rate (%)", fontsize=9.6)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.4, loc="lower left", framealpha=0.92)

    # Panel 3: Rolling Bust (Limit-Breach) Rate
    ax = axes[2]
    ax.set_facecolor(LIGHT_BG)
    ax.plot(xs, bust_rates, color=NAVY, lw=2.2, marker="o", ms=3.5, label="Simulated Bust Rate")
    ax.axhline(summary["ref_bust"] * 100.0, color=SLATE, ls="--", lw=1.4, label="Validation Ref")
    ax.axhline(summary["bust_warn_threshold"] * 100.0, color=AMBER, ls="-", lw=1.6, label="Warning (+5 pp)")
    ax.axhline(summary["bust_hard_threshold"] * 100.0, color=CORAL, ls="-", lw=1.6, label="Hard Limit (+10 pp)")
    ax.axvline(mod_w - 0.5, color=AMBER, ls=":", lw=1.7)
    ax.axvline(sev_w - 0.5, color=CORAL, ls=":", lw=1.7)
    if safe_start is not None:
        ax.axvspan(safe_start - 0.5, xs[-1] + 0.5, color=TEAL, alpha=0.13, label=f"Safe-Mode Fallback (W{safe_start}+)")
    ax.set_title("Bust / Limit-Breach Rate (Circuit Breaker)", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Monitoring Window (2,000 simulated decisions)", fontsize=9.6)
    ax.set_ylabel("Bust Rate (%)", fontsize=9.6)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.4, loc="upper left", framealpha=0.92)

    fig.suptitle(
        "Controlled Stress Test (Synthetic Drift Injection in Blackjack-v1) — Alert, Retrain & Safe-Mode Fallback",
        fontsize=12.6,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_monitoring_demo()
