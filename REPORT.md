# Project 3 — Risk-Aware Decision Engine (Credit Approval)

**Technical Report**  
**Team:** Kaniksha · Kavin Ganapathy · Gnanasree Shivaji (M.S. students)  
**Environment:** Gymnasium `Blackjack-v1` (`sab=True`)  
**Algorithm:** Tabular Q-Learning (3-Seed Ensemble, ε-greedy exploration)  
**Business Domain:** Automated Credit Approval & Dynamic Credit Line Expansion

*(A formatted Word version of this report is available at [`report/Technical_Report.docx`](report/Technical_Report.docx).)*

---

## 1. Executive Summary & Simulation Scope

We use Gymnasium's `Blackjack-v1` simulator as a **conceptual proxy environment** to design an automated **Credit Approval & Dynamic Credit Line Expansion** decision engine operating under uncertainty. **Important distinction:** the actual environment remains `Blackjack-v1` — the credit approval framing is a business interpretation of the sequential risk-taking problem, **not** a production credit model trained on real borrower or financial data.

A **3-seed Tabular Q-Learning ensemble** (3 × 300,000 simulated cycles) achieves an average reward of **−0.0441**, a **43.25%** profitable-outcome (win) rate, and cuts catastrophic limit-breach (**bust**) rate from **28.16%** (static `Stick ≥ 17` rule) down to **18.99%** across 200,000 held-out test cycles — while converging to **97.0%** policy stability. Beyond model training, we specify a 9-step Offline/Online production architecture, a **controlled synthetic stress test** (`src/monitor.py`) verifying alert, retrain, and safe-mode fallback behavior, and ethical governance mitigations.

---

## 2. Reinforcement Learning Formulation

- **Agent:** Automated Credit Decision Engine.
- **Environment:** Calibrated credit portfolio & macroeconomic risk simulator (`Blackjack-v1`, `sab=True`).
- **State ($s$):** `(player_sum, dealer_showing_card, usable_ace)` — cumulative credit exposure, external market risk signal, and flexible collateral buffer.
- **Actions ($a$):** `0` = **Stick** (Stop / cap exposure), `1` = **Hit** (Continue / extend credit tranche).
- **Reward ($r$):** Sparse terminal settlement outcome: `+1` (profitable repayment), `0` (break-even), `−1` (default / negative spread).
- **Episode:** One complete credit review and settlement cycle.

| RL Concept | Blackjack (`Blackjack-v1`) | Real System (Credit Exposure Engine) |
| :--- | :--- | :--- |
| **Agent** | Player | Automated Credit Decision Engine |
| **Environment** | Blackjack simulator | Calibrated portfolio & macro simulator |
| **State** | Player sum + dealer card + usable ace | Current exposure + market risk signal + collateral buffer |
| **Action** | Hit / Stick | Extend credit line (Continue) / Cap exposure (Stop) |
| **Reward** | Win (+1) / Draw (0) / Loss (−1) | Profitable repayment (+1) / Break-even (0) / Default (−1) |
| **Episode** | One game | One complete credit review & settlement cycle |

---

## 3. Business Interpretation (Stakeholder View)

- **What does Hit represent?** Approving an additional credit tranche — capturing more potential interest revenue while accepting higher proximity to the borrower's default cliff.
- **What does Stick represent?** Holding the credit limit at its current level — securing expected return and halting additional exposure.
- **What does Reward correspond to?** Realized net outcome at cycle settlement (`+1` profitable repayment above hurdle rate, `0` break-even, `−1` default or negative net spread).
- **What is considered a Failure?** (1) **Catastrophic limit breach ("busting" > 21)**: over-extending credit past repayment capacity, triggering immediate default (`−1`); and (2) **Under-utilization / negative spread**: capping too early against a demanding market benchmark (`−1`).

---

## 4. Model Implementation (Option A — Tabular Q-Learning)

With ~280 reachable discrete states, Tabular Q-Learning is exact, auditable by risk officers, and runs sub-millisecond `O(1)` lookups in production without requiring deep learning. We train **3 independent seeds × 300,000 episodes** and ensemble-average their Q-tables.

- **Exploration Strategy (Decaying $\varepsilon$-Greedy):** $\varepsilon$ decays from `1.0` to `0.05` (`×0.99998`/episode) offline so rare risk states are explored; live evaluation is strictly greedy ($\varepsilon = 0$).
- **Learning Rate ($\alpha = 0.01$):** Small constant step size smooths high outcome variance in stochastic credit cycles.
- **Discount Factor ($\gamma = 0.95$):** Propagates downstream default risk back to early extension decisions across short (1–4 step) episodes.

---

## 5. Results & Qualitative Behavior

### 5-Policy Comparison (200,000 Held-Out Evaluation Cycles)

| Policy | Mean Reward | Win Rate | Draw Rate | Loss Rate | Bust (Breach) Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Policy | −0.3947 | 28.22% | 4.09% | 67.69% | 31.24% |
| Aggressive (`Hit < 20`) | −0.3481 | 29.83% | 5.52% | 64.64% | 62.06% |
| Always Stick (Zero-Risk) | −0.1825 | 38.47% | 4.81% | 56.72% | 0.00% |
| Rule-Based (`Stick ≥ 17`) | −0.0759 | 41.18% | 10.05% | 48.77% | 28.16% |
| **Learned Q-Policy (3-Seed)** | **−0.0441** | **43.25%** | **9.09%** | **47.66%** | **18.99%** |

![Learning Curves](outputs/learning_curve.png)
![Baseline Comparison](outputs/baseline_comparison.png)
![Policy Heatmap](outputs/policy_heatmap.png)

**Qualitative Behavior:**
1. **High-Exposure Discipline:** On hard exposures ≥ 17 (no safety buffer), the engine always caps exposure (*Stick*), cutting limit-breach rate by **32.6%** vs. `Stick ≥ 17`.
2. **Market-Aware Adaptation:** On hard exposures 13–16, it caps conservatively against weak market signals (2–6) and extends selectively against strong external pressure (7–A).
3. **Collateral Buffer Effect:** With a flexible collateral buffer (usable ace), it safely extends up to 17–18 because the buffer absorbs adverse shocks.

---

## 6. End-to-End System Design

![System Architecture](outputs/system_architecture.png)

- **Offline Pipeline (Steps 1–5):** Historical cycles calibrate the simulator; 3-seed batch Q-learning trains offline (never exploring live on borrowers); Step 4 validates reward, bust rate, and policy stability (≥95%) before Risk Committee sign-off and versioning in the Policy Registry.
- **Online Pipeline (Steps 6–9):** Real-time inference API serves `<1 ms` lookups wrapped in hard regulatory caps; Human Oversight handles borderline/high-value overrides; immutable Decision Logging captures `(state, action, Q-values, version, override)` for delayed outcome attribution (30–90 days); Monitoring detects drift and triggers retraining.

---

## 7. Monitoring, Maintenance & Controlled Stress Test

`src/monitor.py` runs a **controlled synthetic stress test** (30 windows × 2,000 simulated decisions = 60,000 cycles) inside Gymnasium `Blackjack-v1` by artificially injecting adverse outcomes in two stages: moderate stress at **Window 16** and severe stress at **Window 21**. *(This is a controlled stress test to verify alerting and fallback logic, not a real-world market experiment.)*

![Monitoring Demo](outputs/monitoring_demo.png)

- **Degradation Detection (Window 16):** Rolling average reward immediately drops below the `Ref − 3 SE` alert threshold (`−0.1078`); Win Rate falls from ~43% to ~36%; Bust Rate crosses the **+5 pp Warning threshold** (`24.0%`).
- **Retraining Trigger (Window 17):** Automatically fires after 2 consecutive windows below the 3-SE reward threshold, alongside monthly/quarterly scheduled batch retrains.
- **Safe-Mode Circuit Breaker Demonstrated (Window 21 → Window 22+):** Under escalated synthetic stress at **Window 21**, bust rate spikes to **32.5%**, breaching the **+10 pp Hard Limit** (`29.0%`). Safe-Mode Fallback (`Stick ≥ 15`) activates automatically from **Window 22 onward** (`safe_mode_window: 21`), visibly pulling the bust rate back below the hard limit to **25.9%** (a −6.6 pp reduction under severe stress).

---

## 8. Ethics and Risk Analysis

| Risk Area | Core Concern | Mitigation Strategy |
| :--- | :--- | :--- |
| **Bias & Fairness** | Historical disparities in collateral access could cause disproportionate credit denials (*Stick*) for protected groups. | Exclude protected attributes & proxies; run quarterly disparate-impact audits; use tabular transparency for clear adverse-action notices. |
| **Risk Appetite** | Symmetric (`+1/−1`) rewards can be overly aggressive when one default wipes out 10–20 performing loans. | Calibrate asymmetric Loss-Given-Default (LGD) reward weights with the Risk Committee; validate VaR/CVaR; enforce hard exposure ceilings. |
| **Reward Hacking** | Rewarding short-term origination volume causes reckless *Hitting*; penalizing only defaults causes universal *Sticking*. | Tie rewards strictly to full-cycle risk-adjusted net profit with delayed default attribution; enforce multi-metric release gates. |
| **Human Oversight** | Unchecked automation violates regulatory accountability (EU AI Act, ECOA) on edge cases. | Underwriters override borderline/high-value cases with logged reason codes; Risk Committee approves policies; MLOps holds emergency kill-switch. |
