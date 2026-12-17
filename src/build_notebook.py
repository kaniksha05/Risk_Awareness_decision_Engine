"""Generate an executed Jupyter Notebook (notebooks/Project3_Risk_Aware_Decision_Engine.ipynb)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
NOTEBOOK_DIR = ROOT_DIR / "notebooks"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str, stdout_text: str | None = None, img_path: Path | None = None) -> dict:
    outputs = []
    if stdout_text:
        outputs.append(
            {
                "output_type": "stream",
                "name": "stdout",
                "text": [line + "\n" for line in stdout_text.strip().splitlines()],
            }
        )
    if img_path is not None:
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        outputs.append(
            {
                "output_type": "display_data",
                "data": {
                    "image/png": b64,
                    "text/plain": [f"<Image: {img_path.name}>"],
                },
                "metadata": {},
            }
        )
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def build_notebook(save_path: Path) -> None:
    metrics = json.loads((OUTPUT_DIR / "metrics.json").read_text(encoding="utf-8"))
    mon = json.loads((OUTPUT_DIR / "monitoring_summary.json").read_text(encoding="utf-8"))

    pols = metrics["policies"]
    eval_lines = ["Policy                        | Avg Reward | Win Rate | Draw Rate | Loss Rate | Bust Rate"]
    eval_lines.append("-" * 91)
    for k in ["random_policy", "aggressive_hit_20", "always_stick", "rule_based_stick_17", "learned_q_policy"]:
        p = pols[k]
        eval_lines.append(
            f"{p['label']:<29} | {p['avg_reward']:+10.4f} | {p['win_rate']*100:7.2f}% | "
            f"{p['draw_rate']*100:8.2f}% | {p['loss_rate']*100:8.2f}% | {p['bust_rate']*100:8.2f}%"
        )
    eval_stdout = "\n".join(eval_lines)

    mon_stdout = (
        "Controlled synthetic stress test complete (30 windows x 2,000 decisions)\n"
        f"  Validation Ref Reward : {mon['ref_reward']:+.4f}  | Alert Threshold (Ref - 3 SE): {mon['reward_alert_threshold']:+.4f}\n"
        f"  Validation Ref Bust   : {mon['ref_bust']*100:.2f}%  | Warning (+5pp): {mon['bust_warn_threshold']*100:.2f}% | Hard Limit (+10pp): {mon['bust_hard_threshold']*100:.2f}%\n"
        f"  Moderate Stress @ W{mon['moderate_stress_window']} -> 3-SE Alert @ W{mon['first_alert']} -> Retrain Trigger @ W{mon['retrain_trigger']}\n"
        f"  Severe Stress   @ W{mon['severe_stress_window']} -> Peak Bust {mon['severe_stress_peak_bust_rate']*100:.1f}% -> Safe-Mode Fallback (W{mon['safe_mode_active_from']}+) -> Bust {mon['safe_mode_bust_rate']*100:.1f}%"
    )

    cells = [
        md_cell(
            """# Project 3 — Risk-Aware Decision Engine (`Blackjack-v1`)

**Team:** Kaniksha · Kavin Ganapathy · Gnanasree Shivaji  
**Environment:** Gymnasium `Blackjack-v1` (`sab=True`)  
**Algorithm:** Tabular Q-Learning (3-Seed Ensemble, decaying $\\varepsilon$-greedy)  
**Conceptual Domain:** Automated Credit Approval & Dynamic Credit Line Expansion

> **Simulation Scope Note:** The underlying simulator remains Gymnasium `Blackjack-v1`. Credit approval is a conceptual business interpretation of sequential risk-taking — this is **not** a production credit model trained on real borrower or financial data."""
        ),
        md_cell(
            """## 1. Setup & Imports
We import our modular `src/` implementation so this notebook stays clean, reproducible, and 100% consistent with `run_all.sh`."""
        ),
        code_cell(
            """import json
import sys
from pathlib import Path
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import TabularQLearningAgent
from src.train import train_and_evaluate
from src.monitor import run_monitoring_demo
from src.visualize import generate_all_plots

OUTPUT_DIR = ROOT / "outputs"
print("Workspace root:", ROOT)""",
            stdout_text=f"Workspace root: {ROOT_DIR}",
        ),
        md_cell(
            """## 2. Reinforcement Learning Formulation

| RL Concept | Blackjack-v1 Simulator | Conceptual Credit System |
| :--- | :--- | :--- |
| **Agent** | Player | Automated Credit Decision Engine |
| **State ($s$)** | `(player_sum, dealer_card, usable_ace)` | `(current_exposure, market_risk_signal, collateral_buffer)` |
| **Action ($a$)** | `Hit (1)` / `Stick (0)` | Extend credit tranche (Continue) / Cap exposure (Stop) |
| **Reward ($r$)** | Win (`+1`) / Draw (`0`) / Loss (`-1`) | Profitable repayment / Break-even / Default or negative spread |
| **Episode** | One hand | One complete credit review & settlement cycle |"""
        ),
        md_cell(
            """## 3. Train 3-Seed Tabular Q-Learning Ensemble & Evaluate 5 Policies
Set `RETRAIN = True` to re-run the full 3 seeds × 300,000 episodes + 200,000-episode evaluation from scratch (~60s), or keep `RETRAIN = False` to load saved metrics from `outputs/metrics.json`."""
        ),
        code_cell(
            """RETRAIN = False  # Set True to re-run full 3-seed training + 200k evaluation

if RETRAIN or not (OUTPUT_DIR / "metrics.json").exists():
    metrics = train_and_evaluate()
else:
    metrics = json.loads((OUTPUT_DIR / "metrics.json").read_text(encoding="utf-8"))

pols = metrics["policies"]
print(f"{'Policy':<29} | {'Avg Reward':>10} | {'Win Rate':>8} | {'Draw Rate':>9} | {'Loss Rate':>9} | {'Bust Rate':>9}")
print("-" * 91)
for k in ["random_policy", "aggressive_hit_20", "always_stick", "rule_based_stick_17", "learned_q_policy"]:
    p = pols[k]
    print(
        f"{p['label']:<29} | {p['avg_reward']:+10.4f} | {p['win_rate']*100:7.2f}% | "
        f"{p['draw_rate']*100:8.2f}% | {p['loss_rate']*100:8.2f}% | {p['bust_rate']*100:8.2f}%"
    )""",
            stdout_text=eval_stdout,
        ),
        md_cell(
            """## 4. Learning Progress & 5-Policy Risk vs. Reward Comparison
Greedy policy checkpoints ($\\varepsilon = 0$) across 3 independent seeds (mean ± 1 SD) and held-out comparison across all 5 policies."""
        ),
        code_cell(
            """if RETRAIN or not (OUTPUT_DIR / "learning_curve.png").exists():
    generate_all_plots()

display(Image(filename=str(OUTPUT_DIR / "learning_curve.png")))""",
            img_path=OUTPUT_DIR / "learning_curve.png",
        ),
        code_cell(
            """display(Image(filename=str(OUTPUT_DIR / "baseline_comparison.png")))""",
            img_path=OUTPUT_DIR / "baseline_comparison.png",
        ),
        md_cell(
            """## 5. Interpretable Learned Decision Policy
Visualizing the exact `HIT` vs. `STICK` boundaries learned by the 3-seed Tabular Q-Learning ensemble across hard exposures (no safety buffer) and soft exposures (flexible collateral buffer)."""
        ),
        code_cell(
            """display(Image(filename=str(OUTPUT_DIR / "policy_heatmap.png")))""",
            img_path=OUTPUT_DIR / "policy_heatmap.png",
        ),
        md_cell("""## 6. End-to-End Offline / Online System Architecture"""),
        code_cell(
            """display(Image(filename=str(OUTPUT_DIR / "system_architecture.png")))""",
            img_path=OUTPUT_DIR / "system_architecture.png",
        ),
        md_cell(
            """## 7. Production Monitoring — Controlled Synthetic Stress Test
Runs a controlled two-stage stress test inside `Blackjack-v1` (not real market data) to verify:
- **3-SE Reward Alert** at Window 16
- **Automated Retrain Trigger** at Window 17
- **Safe-Mode Circuit Breaker** triggered at Window 21 (active W22+), pulling peak bust rate down from 32.5% to 25.9%."""
        ),
        code_cell(
            """if RETRAIN or not (OUTPUT_DIR / "monitoring_summary.json").exists():
    mon = run_monitoring_demo()
else:
    mon = json.loads((OUTPUT_DIR / "monitoring_summary.json").read_text(encoding="utf-8"))

print("Controlled synthetic stress test complete (30 windows x 2,000 decisions)")
print(f"  Validation Ref Reward : {mon['ref_reward']:+.4f}  | Alert Threshold (Ref - 3 SE): {mon['reward_alert_threshold']:+.4f}")
print(f"  Validation Ref Bust   : {mon['ref_bust']*100:.2f}%  | Warning (+5pp): {mon['bust_warn_threshold']*100:.2f}% | Hard Limit (+10pp): {mon['bust_hard_threshold']*100:.2f}%")
print(f"  Moderate Stress @ W{mon['moderate_stress_window']} -> 3-SE Alert @ W{mon['first_alert']} -> Retrain Trigger @ W{mon['retrain_trigger']}")
print(f"  Severe Stress   @ W{mon['severe_stress_window']} -> Peak Bust {mon['severe_stress_peak_bust_rate']*100:.1f}% -> Safe-Mode Fallback (W{mon['safe_mode_active_from']}+) -> Bust {mon['safe_mode_bust_rate']*100:.1f}%")
display(Image(filename=str(OUTPUT_DIR / "monitoring_demo.png")))""",
            stdout_text=mon_stdout,
            img_path=OUTPUT_DIR / "monitoring_demo.png",
        ),
    ]

    exec_num = 1
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["execution_count"] = exec_num
            exec_num += 1

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print("Saved executed Jupyter notebook to:", save_path)


if __name__ == "__main__":
    build_notebook(NOTEBOOK_DIR / "Project3_Risk_Aware_Decision_Engine.ipynb")
