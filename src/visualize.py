"""Visualization suite: learning curves, baseline comparison, policy heatmaps, and system architecture."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.agent import ACTION_HIT, TabularQLearningAgent

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
PURPLE = "#6D28D9"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def plot_learning_curves(metrics_path: Path, save_path: Path) -> None:
    """Plot 3-seed mean ± std greedy learning curves and policy stability."""
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    history = metrics["history"]
    episodes = np.array([h["episode"] / 1000.0 for h in history])
    rew_mean = np.array([h["avg_reward_mean"] for h in history])
    rew_std = np.array([h["avg_reward_std"] for h in history])
    win_mean = np.array([h["win_rate_mean"] * 100.0 for h in history])
    win_std = np.array([h["win_rate_std"] * 100.0 for h in history])
    stab_mean = np.array([h["stability_mean"] * 100.0 for h in history])
    stab_std = np.array([h["stability_std"] * 100.0 for h in history])
    epsilons = np.array([h["epsilon"] for h in history])

    rule_rew = metrics["policies"]["rule_based_stick_17"]["avg_reward"]
    rand_rew = metrics["policies"]["random_policy"]["avg_reward"]
    rule_win = metrics["policies"]["rule_based_stick_17"]["win_rate"] * 100.0
    rand_win = metrics["policies"]["random_policy"]["win_rate"] * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel 1: Average Reward
    ax = axes[0]
    ax.set_facecolor(LIGHT_BG)
    ax.plot(episodes, rew_mean, color=NAVY, lw=2.4, marker="o", ms=3.2, label="Q-Learning (3-Seed Mean)")
    ax.fill_between(episodes, rew_mean - rew_std, rew_mean + rew_std, color=NAVY, alpha=0.16, label="±1 SD across seeds")
    ax.axhline(rule_rew, color=TEAL, ls="--", lw=1.6, label=f"Rule Stick≥17 ({rule_rew:+.3f})")
    ax.axhline(rand_rew, color=CORAL, ls=":", lw=1.6, label=f"Random ({rand_rew:+.3f})")
    ax.set_title("Greedy Average Reward", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Training Episodes (thousands)", fontsize=10)
    ax.set_ylabel("Mean Episode Reward", fontsize=10)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower right", framealpha=0.92)

    # Panel 2: Win Rate
    ax = axes[1]
    ax.set_facecolor(LIGHT_BG)
    ax.plot(episodes, win_mean, color=TEAL, lw=2.4, marker="o", ms=3.2, label="Q-Learning Win Rate")
    ax.fill_between(episodes, win_mean - win_std, win_mean + win_std, color=TEAL, alpha=0.18)
    ax.axhline(rule_win, color=NAVY, ls="--", lw=1.6, label=f"Rule Stick≥17 ({rule_win:.1f}%)")
    ax.axhline(rand_win, color=CORAL, ls=":", lw=1.6, label=f"Random ({rand_win:.1f}%)")
    ax.set_title("Greedy Profitable Outcome (Win) Rate", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Training Episodes (thousands)", fontsize=10)
    ax.set_ylabel("Win Rate (%)", fontsize=10)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower right", framealpha=0.92)

    # Panel 3: Policy Stability & Epsilon Decay
    ax = axes[2]
    ax.set_facecolor(LIGHT_BG)
    l1 = ax.plot(episodes[1:], stab_mean[1:], color=AMBER, lw=2.4, marker="s", ms=3.2, label="Policy Stability (%)")
    ax.fill_between(
        episodes[1:],
        np.clip(stab_mean[1:] - stab_std[1:], 0, 100),
        np.clip(stab_mean[1:] + stab_std[1:], 0, 100),
        color=AMBER,
        alpha=0.18,
    )
    ax.set_title("Policy Stability & Exploration (ε)", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Training Episodes (thousands)", fontsize=10)
    ax.set_ylabel("Unchanged States (%)", fontsize=10, color=AMBER)
    ax.set_ylim(55, 103)
    ax.grid(True, alpha=0.35)

    ax2 = ax.twinx()
    l2 = ax2.plot(episodes, epsilons, color=SLATE, ls="--", lw=1.8, label="Exploration Rate (ε)")
    ax2.set_ylabel("Epsilon (ε)", fontsize=10, color=SLATE)
    ax2.set_ylim(0, 1.05)

    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8.0, loc="center right", framealpha=0.92)

    fig.suptitle(
        "Risk-Aware Decision Engine — Multi-Seed Tabular Q-Learning Progress (Blackjack-v1)",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_comparison(metrics_path: Path, save_path: Path) -> None:
    """Compare all 5 policies on Avg Reward, Win Rate, and Bust (Limit-Breach) Rate."""
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    order = [
        ("random_policy", "Random"),
        ("aggressive_hit_20", "Aggressive\n(Hit < 20)"),
        ("always_stick", "Always\nStick"),
        ("rule_based_stick_17", "Rule-Based\n(Stick ≥ 17)"),
        ("learned_q_policy", "Learned\nQ-Policy"),
    ]
    labels = [lbl for _, lbl in order]
    rewards = [metrics["policies"][k]["avg_reward"] for k, _ in order]
    wins = [metrics["policies"][k]["win_rate"] * 100.0 for k, _ in order]
    busts = [metrics["policies"][k]["bust_rate"] * 100.0 for k, _ in order]
    colors = [SLATE, CORAL, AMBER, NAVY, TEAL]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel 1: Mean Reward (closer to 0 is better)
    ax = axes[0]
    ax.set_facecolor(LIGHT_BG)
    bars = ax.bar(labels, rewards, color=colors, width=0.58, edgecolor="white", lw=1.2)
    ax.axhline(0, color="#334155", lw=1.0)
    ax.set_ylim(-0.46, 0.04)
    ax.set_title("Mean Episode Reward (Higher = Better)", fontsize=11.2, fontweight="bold", color=NAVY)
    ax.set_ylabel("Average Reward", fontsize=10)
    ax.grid(axis="y", alpha=0.35)
    for b, v in zip(bars, rewards):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.025, f"{v:+.3f}", ha="center", va="top", fontsize=8.8, fontweight="bold", color=NAVY)

    # Panel 2: Win Rate
    ax = axes[1]
    ax.set_facecolor(LIGHT_BG)
    bars = ax.bar(labels, wins, color=colors, width=0.58, edgecolor="white", lw=1.2)
    ax.set_ylim(0, 52)
    ax.set_title("Profitable Outcome (Win) Rate", fontsize=11.2, fontweight="bold", color=NAVY)
    ax.set_ylabel("Win Rate (%)", fontsize=10)
    ax.grid(axis="y", alpha=0.35)
    for b, v in zip(bars, wins):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)

    # Panel 3: Bust (Limit-Breach) Rate
    ax = axes[2]
    ax.set_facecolor(LIGHT_BG)
    bars = ax.bar(labels, busts, color=colors, width=0.58, edgecolor="white", lw=1.2)
    ax.set_ylim(0, 72)
    ax.set_title("Bust / Limit-Breach Rate (Lower = Safer)", fontsize=11.2, fontweight="bold", color=NAVY)
    ax.set_ylabel("Limit-Breach Rate (%)", fontsize=10)
    ax.grid(axis="y", alpha=0.35)
    for b, v in zip(bars, busts):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)

    fig.suptitle(
        "5-Policy Risk vs. Reward Comparison (200,000 Held-Out Evaluation Cycles)",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_policy_heatmap(q_table_path: Path, save_path: Path) -> None:
    """Plot crisp HIT vs. STICK policy heatmaps (sums 12..21, Dealer 2..10, A)."""
    agent = TabularQLearningAgent()
    agent.load(q_table_path)

    dealer_cards = list(range(2, 11)) + [1]
    dealer_labels = [str(c) for c in range(2, 11)] + ["A"]
    player_sums = list(range(21, 11, -1))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)
    fig.patch.set_facecolor("white")

    panels = [
        (0, "No Usable Ace (No Safety Buffer / Hard Exposure)"),
        (1, "Usable Ace (Flexible Collateral Buffer / Soft Exposure)"),
    ]

    for ax, (usable_ace, title) in zip(axes, panels):
        grid = np.zeros((len(player_sums), len(dealer_cards)), dtype=int)
        for r, p_sum in enumerate(player_sums):
            for c, d_card in enumerate(dealer_cards):
                grid[r, c] = agent.select_action((p_sum, d_card, usable_ace), greedy=True)

        cmap = plt.matplotlib.colors.ListedColormap([NAVY, TEAL])
        ax.imshow(grid, cmap=cmap, aspect="auto", vmin=0, vmax=1)

        for r in range(len(player_sums)):
            for c in range(len(dealer_cards)):
                txt = "HIT" if grid[r, c] == ACTION_HIT else "STICK"
                ax.text(c, r, txt, ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")

        ax.set_xticks(range(len(dealer_cards)))
        ax.set_xticklabels(dealer_labels, fontsize=9.5)
        ax.set_yticks(range(len(player_sums)))
        ax.set_yticklabels([str(s) for s in player_sums], fontsize=9.5)
        ax.set_xlabel("Dealer Showing Card (External Market Risk Signal)", fontsize=10)
        ax.set_ylabel("Player Sum (Current Credit Exposure Level)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY, pad=10)

        ax.set_xticks(np.arange(-0.5, len(dealer_cards), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(player_sums), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)

    stick_patch = mpatches.Patch(color=NAVY, label="STICK — Stop / Cap Credit Exposure")
    hit_patch = mpatches.Patch(color=TEAL, label="HIT — Continue / Extend Credit Line")
    fig.legend(handles=[stick_patch, hit_patch], loc="lower center", ncol=2, fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(
        "Learned Risk-Aware Decision Policy (3-Seed Tabular Q-Learning Ensemble)",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_system_architecture(save_path: Path) -> None:
    """Draw a clean 9-step Offline/Online System Architecture diagram with zero overlaps."""
    fig, ax = plt.subplots(figsize=(15.0, 6.8), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    # Header
    ax.text(0.4, 6.8, "End-to-End System Architecture: Credit Exposure Decision Engine", ha="left", va="center", fontsize=15, fontweight="bold", color=NAVY)
    ax.text(0.4, 6.38, "OFFLINE PIPELINE (Batch Training, Validation & Governance — Monthly / Event-Driven)", ha="left", va="center", fontsize=9.5, fontweight="bold", color=SLATE)

    # Dashed divider between Offline and Online
    ax.plot([0.35, 15.25], [3.55, 3.55], color="#CBD5E1", ls="--", lw=1.4)
    ax.text(2.45, 3.25, "ONLINE PIPELINE (Real-Time Inference, Human Oversight, Logging & Drift Monitoring)", ha="left", va="center", fontsize=9.5, fontweight="bold", color=SLATE)

    def draw_box(x, y, w, h, title, body, fc, ec, tc="white", bc="#F1F5F9"):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.10,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h / 2 - 0.24, body, ha="center", va="center", fontsize=8.4, color=bc, linespacing=1.35)

    def draw_arrow(x1, y1, x2, y2, color=NAVY, ls="-", label=None, lx=None, ly=None):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.6,head_width=0.35",
                color=color,
                lw=2.1,
                linestyle=ls,
            ),
        )
        if label:
            ax.text(
                lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2,
                label,
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
            )

    # Top row (Offline): 5 boxes
    y_top, h_top, w_top = 4.05, 1.95, 2.55
    xs_top = [0.4, 3.45, 6.5, 9.55, 12.6]

    draw_box(xs_top[0], y_top, w_top, h_top, "1. Data Layer", "Historical credit cycles,\nexposure levels, market\nsignals & outcomes", NAVY, NAVY)
    draw_box(xs_top[1], y_top, w_top, h_top, "2. Environment", "Calibrated Simulator\n(Gymnasium Blackjack-v1)\nRisk-adjusted rewards", "#1E4E79", "#1E4E79")
    draw_box(xs_top[2], y_top, w_top, h_top, "3. Training", "Tabular Q-Learning\n3 seeds × 300k episodes\nε-greedy, α=0.01, γ=0.95", AMBER, AMBER, "white", "#FFFBEB")
    draw_box(xs_top[3], y_top, w_top, h_top, "4. Validation", "vs. 4 baselines, bust rate,\npolicy stability (≥95%),\nRisk Committee sign-off", "#C2410C", "#C2410C", "white", "#FFF7ED")
    draw_box(xs_top[4], y_top, w_top, h_top, "5. Policy Registry", "Versioned Q-Table\n(~280 states), guardrails\n& rollback snapshot", TEAL, TEAL, "white", "#F0FDFA")

    for i in range(4):
        draw_arrow(xs_top[i] + w_top + 0.12, y_top + h_top / 2, xs_top[i + 1] - 0.12, y_top + h_top / 2, color=NAVY)

    # Bottom row (Online): 4 boxes (right-to-left operational flow: 6 -> 7 -> 8 -> 9)
    y_bot, h_bot, w_bot = 0.75, 1.95, 3.1
    xs_bot = [0.4, 4.2, 8.0, 11.8]

    draw_box(xs_bot[0], y_bot, w_bot, h_bot, "9. Monitoring & Alerts", "Rolling avg reward, win &\nbust rate, 3-SE drift alerts\n& auto safe-mode trigger", CORAL, CORAL, "white", "#FEF2F2")
    draw_box(xs_bot[1], y_bot, w_bot, h_bot, "8. Decision Logging", "Immutable audit log:\nstate, action, Q-values,\npolicy version & overrides", NAVY, NAVY)
    draw_box(xs_bot[2], y_bot, w_bot, h_bot, "7. Human Oversight", "Underwriter review queue,\nmanual overrides, fairness\naudits & kill-switch", PURPLE, PURPLE, "white", "#F5F3FF")
    draw_box(xs_bot[3], y_bot, w_bot, h_bot, "6. Decision System", "Real-time inference API\n(<1 ms lookup: HIT / STICK)\nHard caps & fallback policy", TEAL, TEAL, "white", "#F0FDFA")

    # Right-to-left arrows on bottom row (6 -> 7 -> 8 -> 9)
    for i in (3, 2, 1):
        draw_arrow(xs_bot[i] - 0.12, y_bot + h_bot / 2, xs_bot[i - 1] + w_bot + 0.12, y_bot + h_bot / 2, color=NAVY)

    # Deploy arrow: 5. Policy Registry -> 6. Decision System
    draw_arrow(
        xs_top[4] + w_top / 2, y_top - 0.12,
        xs_bot[3] + w_bot * 0.65, y_bot + h_bot + 0.12,
        color=TEAL, label="Deploy Policy", lx=14.65, ly=3.55,
    )

    # Feedback & Retrain arrow: 9. Monitoring -> 1. Data Layer (placed cleanly on far left, zero overlap!)
    draw_arrow(
        xs_bot[0] + 0.9, y_bot + h_bot + 0.12,
        xs_top[0] + 0.9, y_top - 0.12,
        color=CORAL, ls="--", label="Feedback &\nRetrain Trigger", lx=1.3, ly=3.55,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots() -> None:
    plot_learning_curves(OUTPUT_DIR / "metrics.json", OUTPUT_DIR / "learning_curve.png")
    plot_baseline_comparison(OUTPUT_DIR / "metrics.json", OUTPUT_DIR / "baseline_comparison.png")
    plot_policy_heatmap(OUTPUT_DIR / "q_table.pkl", OUTPUT_DIR / "policy_heatmap.png")
    plot_system_architecture(OUTPUT_DIR / "system_architecture.png")
    print("Generated all core plots in:", OUTPUT_DIR)


if __name__ == "__main__":
    generate_all_plots()
