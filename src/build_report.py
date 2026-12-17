"""Generate a formatted Word Technical Report (report/Technical_Report.docx)."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
REPORT_DIR = ROOT_DIR / "report"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x0D, 0x94, 0x88)
SLATE = RGBColor(0x47, 0x55, 0x69)
DARK = RGBColor(0x1E, 0x29, 0x3B)


def shade_cell(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_heading_styled(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.bold = True
    if level == 1:
        run.font.size = Pt(16)
        run.font.color.rgb = NAVY
        # Add subtle bottom border
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="4" w:color="0D9488"/></w:pBdr>')
        pPr.append(pBdr)
    else:
        run.font.size = Pt(12.5)
        run.font.color.rgb = TEAL


def add_body(doc: Document, text: str, bold_prefix: str | None = None, bullet: bool = False) -> None:
    p = doc.add_paragraph(style="List Bullet" if bullet else None)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.font.name = "Calibri"
        r0.font.size = Pt(10.5)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK


def add_callout(doc: Document, title: str, text: str, fill_hex: str = "EFF6FF") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    shade_cell(cell, fill_hex)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=160)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:left w:val="single" w:sz="18" w:space="0" w:color="1B365D"/>'
        '<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        "</w:tcBorders>"
    )
    tcPr.append(tcBorders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r1 = p.add_run(title + "\n")
    r1.font.name = "Calibri"
    r1.font.size = Pt(10.5)
    r1.font.bold = True
    r1.font.color.rgb = NAVY
    r2 = p.add_run(text)
    r2.font.name = "Calibri"
    r2.font.size = Pt(10)
    r2.font.color.rgb = DARK
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], highlight_last: bool = False) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        shade_cell(cell, "1B365D")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
        p = cell.paragraphs[0]
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(10)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows, start=1):
        is_last = highlight_last and (r_idx == len(rows))
        bg = "F0FDFA" if is_last else ("F8FAFC" if r_idx % 2 == 0 else "FFFFFF")
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx, c)
            shade_cell(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=100, right=100)
            p = cell.paragraphs[0]
            r = p.add_run(val)
            r.font.name = "Calibri"
            r.font.size = Pt(9.8)
            r.font.bold = (c == 0) or is_last
            r.font.color.rgb = NAVY if ((c == 0) or is_last) else DARK

    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.35) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    cr = cp.add_run(caption)
    cr.font.name = "Calibri"
    cr.font.size = Pt(9.2)
    cr.font.italic = True
    cr.font.color.rgb = SLATE


def build_report(save_path: Path) -> None:
    with (OUTPUT_DIR / "metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    with (OUTPUT_DIR / "monitoring_summary.json").open("r", encoding="utf-8") as f:
        mon = json.load(f)

    pols = metrics["policies"]
    q_res = pols["learned_q_policy"]
    r17_res = pols["rule_based_stick_17"]
    rand_res = pols["random_policy"]

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    # Title Banner
    tp = doc.add_paragraph()
    tp.paragraph_format.space_after = Pt(2)
    tr = tp.add_run("Project 3 — Risk-Aware Decision Engine")
    tr.font.name = "Calibri"
    tr.font.size = Pt(24)
    tr.font.bold = True
    tr.font.color.rgb = NAVY

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(6)
    sr = sp.add_run("Automated Credit Approval & Dynamic Credit Line Expansion via Tabular Q-Learning")
    sr.font.name = "Calibri"
    sr.font.size = Pt(13)
    sr.font.color.rgb = TEAL
    sr.font.bold = True

    mp = doc.add_paragraph()
    mp.paragraph_format.space_after = Pt(10)
    mr = mp.add_run(
        "Team: Kaniksha · Kavin Ganapathy · Gnanasree Shivaji (M.S. students)\n"
        "Environment: Gymnasium Blackjack-v1 (sab=True)  |  Algorithm: Tabular Q-Learning (3-Seed Ensemble)"
    )
    mr.font.name = "Calibri"
    mr.font.size = Pt(10)
    mr.font.color.rgb = SLATE

    add_callout(
        doc,
        "Executive Summary & Simulation Scope Disclaimer",
        f"We use Gymnasium's Blackjack-v1 as a conceptual proxy environment to design a sequential risk-aware "
        f"decision engine interpreted through the lens of Automated Credit Approval & Dynamic Credit Line Expansion. "
        f"Important distinction: the underlying simulator remains Blackjack-v1 — this is NOT a real credit approval "
        f"model trained on borrower or financial data. A 3-seed Tabular Q-Learning ensemble (3 × 300,000 simulated "
        f"cycles) achieves an average reward of {q_res['avg_reward']:+.4f}, a {q_res['win_rate']*100:.2f}% "
        f"profitable-outcome rate, and cuts catastrophic limit-breach (bust) rate from {r17_res['bust_rate']*100:.2f}% "
        f"(static Stick≥17 rule) down to {q_res['bust_rate']*100:.2f}% across 200,000 held-out test cycles — while "
        f"converging to 97% policy stability. Beyond training, we provide an end-to-end offline/online system "
        f"architecture, a controlled synthetic stress test verifying alert, retrain, and safe-mode fallback behavior, "
        f"and concrete ethical risk mitigations.",
    )

    # Section 1: RL Formulation
    add_heading_styled(doc, "1. Reinforcement Learning Formulation")
    add_body(
        doc,
        "We formulate sequential credit line expansion as a finite-horizon Markov Decision Process (MDP) "
        "simulated via Gymnasium Blackjack-v1 (Sutton & Barto rules):",
    )
    add_body(doc, "Automated Credit Decision Engine.", bold_prefix="Agent: ", bullet=True)
    add_body(doc, "Calibrated credit portfolio & macroeconomic risk simulator (Blackjack-v1).", bold_prefix="Environment: ", bullet=True)
    add_body(doc, "3-tuple (player_sum, dealer_showing_card, usable_ace) representing cumulative credit exposure, external market risk signal, and flexible collateral buffer.", bold_prefix="State (s): ", bullet=True)
    add_body(doc, "Hit (1 = extend additional credit tranche) or Stick (0 = cap exposure and secure current outcome).", bold_prefix="Actions (a): ", bullet=True)
    add_body(doc, "Terminal outcome at cycle settlement: Profitable repayment (+1), break-even (0), or default/negative spread (−1).", bold_prefix="Reward (r): ", bullet=True)
    add_body(doc, "One complete credit review and settlement cycle.", bold_prefix="Episode: ", bullet=True)

    add_styled_table(
        doc,
        ["RL Concept", "Blackjack-v1 Simulator", "Real System (Credit Exposure Engine)"],
        [
            ["Agent", "Player", "Automated Credit Decision Engine"],
            ["Environment", "Gymnasium Blackjack-v1", "Calibrated portfolio & macro simulator"],
            ["State", "Player sum + dealer card + usable ace", "Current exposure + market risk signal + collateral buffer"],
            ["Action", "Hit / Stick", "Extend credit line (Continue) / Cap exposure (Stop)"],
            ["Reward", "Win (+1) / Draw (0) / Loss (−1)", "Profitable repayment (+1) / Break-even (0) / Default (−1)"],
            ["Episode", "One game", "One complete credit review & settlement cycle"],
        ],
    )

    # Section 2: Business Interpretation
    add_heading_styled(doc, "2. Business Interpretation (Credit Approval Stakeholder View)")
    add_body(
        doc,
        "In commercial and consumer lending, credit approval is a sequential risk-control problem. Customers "
        "request credit line increases or staged drawdowns over a review cycle, and the lender must continuously "
        "balance incremental interest revenue against the cliff risk of borrower default:",
    )
    add_body(doc, "Approving an additional credit tranche (continuing to take risk). Increases potential interest income, but pushes the account closer to its maximum sustainable debt capacity.", bold_prefix="What does Hit represent? ", bullet=True)
    add_body(doc, "Holding the credit limit at its current level (stopping further risk). Locks in expected return and prevents pushing the borrower into default.", bold_prefix="What does Stick represent? ", bullet=True)
    add_body(doc, "Realized net outcome at cycle settlement: +1 for profitable repayment above hurdle rate, 0 for break-even after funding/servicing costs, and −1 for default or negative net spread.", bold_prefix="What does Reward correspond to? ", bullet=True)
    add_body(doc, "Two failure modes: (1) Catastrophic limit breach ('busting' > 21), where over-extension triggers immediate default (−1); and (2) Under-utilization / negative spread, where capping exposure too early against a demanding market benchmark yields an unprofitable cycle (−1).", bold_prefix="What is considered a Failure? ", bullet=True)

    # Section 3: Model Implementation
    add_heading_styled(doc, "3. Model Implementation (Option A — Tabular Q-Learning)")
    add_body(
        doc,
        "We chose Tabular Q-Learning over deep RL intentionally. With ~280 reachable discrete states, a tabular "
        "Q-table is exact, fully auditable by risk committees and regulators, requires zero GPU infrastructure, "
        "and serves sub-millisecond O(1) lookups in production. To reduce variance, we train an ensemble of "
        "3 independent seeds (300,000 episodes each) and average their Q-tables.",
    )
    add_body(doc, "Decaying ε-greedy starting at ε = 1.0 and decaying multiplicatively (×0.99998/episode) to ε_min = 0.05. Ensures rare risk states are explored offline; live evaluation is strictly greedy (ε = 0).", bold_prefix="Exploration Strategy: ", bullet=True)
    add_body(doc, "α = 0.01. A small constant step size smooths high outcome variance in stochastic credit cycles so single defaults do not destabilize Q-values.", bold_prefix="Learning Rate: ", bullet=True)
    add_body(doc, "γ = 0.95. Credit review cycles are short (1–4 steps) with terminal rewards; high γ propagates downstream default risk back to early extension decisions.", bold_prefix="Discount Factor: ", bullet=True)

    # Section 4: Results
    add_heading_styled(doc, "4. Results & Qualitative Behavior Analysis")
    add_body(
        doc,
        "We evaluated the 3-seed Q-Policy against four reference baselines across 200,000 held-out test cycles. "
        "Because Blackjack-v1 carries an inherent structural house edge (theoretical optimum ≈ −0.043 to −0.050), "
        "the objective is to minimize expected loss and catastrophic limit-breach (bust) risk:",
    )

    eval_rows = []
    for key in ["random_policy", "aggressive_hit_20", "always_stick", "rule_based_stick_17", "learned_q_policy"]:
        p = pols[key]
        eval_rows.append([
            p["label"],
            f"{p['avg_reward']:+.4f}",
            f"{p['win_rate']*100:.2f}%",
            f"{p['draw_rate']*100:.2f}%",
            f"{p['loss_rate']*100:.2f}%",
            f"{p['bust_rate']*100:.2f}%",
        ])
    add_styled_table(
        doc,
        ["Policy", "Mean Reward", "Win Rate", "Draw Rate", "Loss Rate", "Bust (Breach) Rate"],
        eval_rows,
        highlight_last=True,
    )

    add_figure(
        doc,
        OUTPUT_DIR / "learning_curve.png",
        "Figure 1: Multi-seed (3 seeds, mean ± 1 SD) greedy average reward, win rate, and policy stability across 300k training episodes.",
    )
    add_figure(
        doc,
        OUTPUT_DIR / "baseline_comparison.png",
        "Figure 2: 5-policy comparison on 200,000 held-out cycles. Q-Learning delivers the highest reward (−0.044) while cutting limit-breach rate by 32.6% relative to Stick≥17 (19.0% vs. 28.2%).",
    )
    add_figure(
        doc,
        OUTPUT_DIR / "policy_heatmap.png",
        "Figure 3: Learned Hit vs. Stick decision boundary across hard exposure (left) and flexible collateral buffer (right).",
    )

    add_heading_styled(doc, "Qualitative Explanation of Learned Behavior", level=2)
    add_body(doc, "On hard exposures ≥ 17 (no safety buffer), the engine always caps exposure (STICK), eliminating unnecessary limit breaches.", bold_prefix="High-Exposure Discipline: ", bullet=True)
    add_body(doc, "On hard exposures 13–16, the agent adapts to external market pressure — capping conservatively when market risk is benign (dealer 2–6) and extending selectively when external pressure is strong (dealer 7–A).", bold_prefix="Context-Aware Risk Taking: ", bullet=True)
    add_body(doc, "When a flexible collateral buffer is present (usable ace), the engine safely extends credit up to exposure 17–18 because the buffer absorbs an adverse shock without causing immediate default.", bold_prefix="Collateral Buffer Effect: ", bullet=True)

    # Section 5: End-to-End System Design
    add_heading_styled(doc, "5. End-to-End AI System Design")
    add_figure(
        doc,
        OUTPUT_DIR / "system_architecture.png",
        "Figure 4: End-to-end 9-step Offline/Online architecture separating batch training from real-time inference and governance.",
    )
    add_body(doc, "Strictly offline in a calibrated sandbox simulator updated from historical credit cycles. Exploratory actions are never executed on live borrowers.", bold_prefix="Where Training Happens: ", bullet=True)
    add_body(doc, "The approved Q-table (~280 states) is versioned in the Policy Registry and served via a stateless real-time inference API (<1 ms lookup), wrapped in hard regulatory exposure guardrails.", bold_prefix="How Decisions Are Deployed: ", bullet=True)
    add_body(doc, "Monthly or quarterly batch retraining as credit cycles settle, plus event-driven retraining whenever drift or default alerts fire.", bold_prefix="How Often Models Are Updated: ", bullet=True)
    add_body(doc, "Every inference writes (request_id, state, action, Q-values, policy_version, override_flag) to an immutable audit log. Delayed repayment/default outcomes (30–90+ days) are joined asynchronously to recalibrate the simulator.", bold_prefix="How Feedback Is Collected: ", bullet=True)

    # Section 6: Monitoring and Maintenance
    add_heading_styled(doc, "6. Monitoring, Maintenance & Controlled Stress Test")
    add_body(
        doc,
        "To verify our monitoring rules and circuit breaker before deployment, src/monitor.py runs a controlled "
        "synthetic stress test (30 windows × 2,000 simulated decisions = 60,000 cycles) inside Gymnasium "
        "Blackjack-v1. Adverse outcomes are artificially injected in two stages — moderate stress at Window 16 "
        "and severe stress at Window 21 — to test alerting and fallback behavior. This is a controlled stress "
        "test, not a real-world market experiment:",
    )
    add_styled_table(
        doc,
        ["Operational Metric", "Validation Reference", "Alert / Action Threshold", "Controlled Stress-Test Result"],
        [
            ["Average Reward", f"{mon['ref_reward']:+.4f}", f"Alert < {mon['reward_alert_threshold']:+.4f} (Ref − 3 SE)", f"Alert @ W{mon['first_alert']}, Retrain @ W{mon['retrain_trigger']}"],
            ["Win Rate", f"{mon['ref_win']*100:.2f}%", "Track sustained drop > 3 pp", "Dropped from ~43% to ~36% (mod) / ~31% (sev)"],
            ["Bust (Breach) Rate", f"{mon['ref_bust']*100:.2f}%", f"Warn > {mon['bust_warn_threshold']*100:.1f}% | Hard > {mon['bust_hard_threshold']*100:.1f}%", f"Peaked at {mon['severe_stress_peak_bust_rate']*100:.1f}% @ W{mon['safe_mode_window']} -> Safe-Mode (W{mon['safe_mode_active_from']}+) cut it to {mon['safe_mode_bust_rate']*100:.1f}%"],
            ["Policy Stability", "97.0% unchanged", "Block auto-deploy if < 90%", "Enforced at Step 4 (Validation gate)"],
        ],
    )
    add_figure(
        doc,
        OUTPUT_DIR / "monitoring_demo.png",
        "Figure 5: Controlled synthetic stress test inside Blackjack-v1 showing 3-SE reward alert (W16), retrain trigger (W17), hard bust-limit breach (W21, 32.5%), and Safe-Mode Fallback activation (W22+, pulling bust rate back down to 25.9%).",
    )
    add_body(doc, "We pair leading indicators (input distribution PSI, Hit-rate shifts) with lagging indicators (rolling average reward, win rate, and bust rate against 3-SE control limits).", bold_prefix="Detecting Performance Degradation: ", bullet=True)
    add_body(doc, "Triggered on scheduled monthly/quarterly cadence, 2 consecutive windows below the 3-SE reward threshold, bust-rate warning breaches, or macroeconomic regime shifts.", bold_prefix="When Retraining Is Triggered: ", bullet=True)
    add_body(doc, "A 3-tier circuit breaker activates: (1) tighten hard exposure caps, (2) instant rollback to last known-good policy or conservative Stick≥17 baseline if bust rate exceeds the +10 pp hard limit, and (3) escalate borderline Q-value states to human underwriters.", bold_prefix="If Decisions Become Too Risky: ", bullet=True)

    # Section 7: Ethics and Risk Analysis
    add_heading_styled(doc, "7. Ethics and Risk Analysis")
    add_styled_table(
        doc,
        ["Risk Area", "Core Concern", "Concrete Mitigation Strategy"],
        [
            [
                "Bias & Fairness",
                "Historical credit data can encode unequal access to collateral buffers, systematically denying extensions to disadvantaged groups.",
                "Exclude protected attributes and proxies; run quarterly disparate-impact audits across segments; leverage tabular transparency for clear adverse-action notices.",
            ],
            [
                "Risk Appetite",
                "Symmetric (+1/−1) rewards can make the agent overly aggressive when one default wipes out 10–20 performing loans (or overly conservative if penalized blindly).",
                "Calibrate asymmetric Loss-Given-Default (LGD) reward weights with the Risk Committee; validate tail loss (VaR/CVaR) in simulation; enforce hard exposure ceilings.",
            ],
            [
                "Reward Hacking",
                "Rewarding short-term origination volume induces reckless Hitting; penalizing only defaults causes universal Sticking (zero business revenue).",
                "Tie rewards strictly to full-cycle risk-adjusted net profit with delayed default attribution; enforce multi-metric release gates and adversarial stress tests.",
            ],
            [
                "Human Oversight",
                "Fully autonomous credit decisions without accountability violate regulatory standards (e.g., EU AI Act, ECOA) and fail on unprecedented edge cases.",
                "Credit Underwriters override borderline/high-value cases with logged reason codes; Risk Committee approves policy versions; MLOps holds emergency kill-switch authority.",
            ],
        ],
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(save_path))
    print("Saved formatted Word report to:", save_path)


if __name__ == "__main__":
    build_report(REPORT_DIR / "Technical_Report.docx")
