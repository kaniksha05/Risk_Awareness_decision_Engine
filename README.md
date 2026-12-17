# Project 3 — Risk-Aware Decision Engine (Credit Approval)

**Team:** Kaniksha · Kavin Ganapathy · Gnanasree Shivaji (M.S. students)  
**Environment:** Gymnasium `Blackjack-v1` (`sab=True`)  
**Algorithm:** Tabular Q-Learning (3-Seed Ensemble, ε-greedy exploration)  
**Business Domain:** Automated Credit Approval & Dynamic Credit Line Expansion *(conceptual interpretation of `Blackjack-v1`, not a credit model trained on real borrower/financial data)*

---

## Quickstart

```bash
# Run the complete pipeline (train -> monitor -> visualize -> build report -> build slides)
./run_all.sh
```

Or run individual stages with `.venv/bin/python`:
```bash
python -m src.train               # 3 seeds × 300k episodes + 5-policy eval (200k episodes)
python -m src.monitor             # Production drift-injection & alerting demo
python -m src.visualize           # Learning curves, baseline comparison, heatmap, architecture
python -m src.build_report        # Formatted Word report (report/Technical_Report.docx)
python -m src.build_presentation  # 12-slide 10-minute presentation (.pptx)
```

## Repository Layout

| Path | Description |
| :--- | :--- |
| `src/agent.py` | Tabular Q-Learning agent (ε-greedy decay, α=0.01, γ=0.95) |
| `src/train.py` | 3-seed × 300k training, 200k evaluation vs. 4 baselines, CSV/JSON metrics |
| `src/monitor.py` | Controlled synthetic stress test: two-stage drift injection, 3-SE reward alert, retrain trigger & safe-mode fallback (`W21 -> W22+`) |
| `src/visualize.py` | Generates learning curves, 5-policy comparison, policy heatmap, and 9-step architecture diagram |
| `src/build_report.py` | Pure-Python generator for `report/Technical_Report.docx` |
| `src/build_presentation.py` | Pure-Python generator for `presentation/Project3_Risk_Aware_Decision_Engine.pptx` |
| `outputs/` | All 5 high-res plots, `policy_comparison.csv`, `metrics.json`, `monitoring_summary.json`, `q_table.pkl` |
| `notebooks/Project3_Risk_Aware_Decision_Engine.ipynb` | Interactive end-to-end Jupyter notebook with pre-rendered tables & inline charts |
| `report/Technical_Report.docx` | Submission-ready formatted technical report (also mirrored in `REPORT.md`) |
| `presentation/Project3_Risk_Aware_Decision_Engine.pptx` | Clean 13-slide presentation deck (no embedded notes) |
| `presentation/Speaker_Notes.pdf` | Separate formatted 10-minute speaker notes PDF |

## Headline Results (200,000 Held-Out Evaluation Cycles)

| Policy | Mean Reward | Win Rate | Draw Rate | Loss Rate | Bust (Limit-Breach) Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Policy | −0.3947 | 28.22% | 4.09% | 67.69% | 31.24% |
| Aggressive (`Hit < 20`) | −0.3481 | 29.83% | 5.52% | 64.64% | 62.06% |
| Always Stick (Zero-Risk) | −0.1825 | 38.47% | 4.81% | 56.72% | 0.00% |
| Rule-Based (`Stick ≥ 17`) | −0.0759 | 41.18% | 10.05% | 48.77% | 28.16% |
| **Learned Q-Policy (3-Seed)** | **−0.0441** | **43.25%** | **9.09%** | **47.66%** | **18.99%** |

*Note: `Blackjack-v1` carries a structural house edge (theoretical optimum ≈ −0.043 to −0.050). The learned Q-policy achieves near-optimal expected reward while cutting catastrophic limit-breach (bust) rate by **32.6%** compared to `Stick ≥ 17` and converging to **97.0%** policy stability.*
