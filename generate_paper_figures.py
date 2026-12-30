"""Generate clean publication figures for the revised DTM-RSPD paper.

Reads exclusively from verified JSON artifacts on disk:
  - dtm_rspd_v1/results.json
  - dtm_rspd_neural_bridge_results.json
  - paper_final_eval_results.json
  - strictpara_mega_independent_audit.json
Writes PNG figures (300 DPI) into paper/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def fig1_conservation_and_collision(root: Path, out_dir: Path, v1: dict, bridge: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))

    # Panel A: Collision reduction C_+- vs C_indep across Discrete Exact & Continuous Bridge
    ax = axes[0]
    regimes = [
        "Finite Exact\n(DTM-RSPD v1)",
        "Continuous Bridge\n(Exact Path Dist.)",
        "Continuous Bridge\n(Empirical Samples)",
    ]
    c_ind = [
        v1["collision_independent"],
        bridge["paired_generation"]["exact_collision_independent"],
        bridge["paired_generation"]["empirical_collision_independent"],
    ]
    c_pair = [
        v1["collision_paired"],
        bridge["paired_generation"]["exact_collision_paired"],
        bridge["paired_generation"]["empirical_collision_paired"],
    ]
    x = np.arange(len(regimes))
    w = 0.34
    b1 = ax.bar(x - w / 2, c_ind, w, label=r"Independent Sampling ($C_{\mathrm{ind}}$)", color="#64748b")
    b2 = ax.bar(x + w / 2, c_pair, w, label=r"Complementary Paired ($C_{\pm}$)", color="#0f766e")
    for bar, v in zip(b1, c_ind):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    for bar, v, vi in zip(b2, c_pair, c_ind):
        pct = 100.0 * (v - vi) / vi
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.4f}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=7.8, color="#0f766e", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Same-Realization Collision Probability")
    ax.set_ylim(0, max(c_ind) * 1.24)
    ax.set_title("(a) Complementary Antithetic Variance Reduction")
    ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")

    # Panel B: Conservation TV & Prefix-Depth Identification Accuracy
    ax2 = axes[1]
    depths = ["1", "2", "4", "8"]
    accs = [v1["accuracy"][d] * 100.0 for d in depths]
    ax2.plot(depths, accs, marker="o", linewidth=2.4, markersize=7, color="#1d4ed8", label="Prefix Disambiguation Acc (%)")
    for d, a in zip(depths, accs):
        ax2.annotate(f"{a:.2f}%", (d, a), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1d4ed8", fontweight="bold")
    ax2.set_xlabel("Disjoint Trajectory Horizon ($T$ utterances)")
    ax2.set_ylabel("Equivalence-Class Identification Acc (%)")
    ax2.set_ylim(82, 103.5)
    ax2.set_title("(b) Exact Conservation & Identifiability Verification")

    txt = (
        f"Discrete EM Mean TV: {v1['mean_tv']:.4f}\n"
        f"Max Gate Error: {v1['max_gate_error']:.2e}\n"
        f"Max Cov Identity Error: {v1['max_covariance_error']:.2e}\n"
        f"Bridge Marginal TV: {bridge['paired_generation']['exact_marginal_conservation_tv']:.4f}\n"
        f"Bridge Exact JS: {bridge['paired_generation']['exact_viewpoint_js_bits']:.3f} bits"
    )
    ax2.text(
        0.96,
        0.12,
        txt,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_conservation_and_collision.png", bbox_inches="tight")
    plt.close(fig)


def fig2_exp1_matched_length_probe(root: Path, out_dir: Path, bridge: dict, eval_res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1))

    # Panel A: Neural Bridge MultiFact-Para (Matched fixed t=3 vs all steps)
    ax = axes[0]
    m_bridge = bridge["matched_length_probe"]
    labels_a = ["Uniform-\nTimer", "Discrete\nID $R_t$", "Coverage\n(Mi/Tu)", "Continuous\nDTM-RSPD", "Oracle Base\nHidden"]
    keys_a = ["Uniform-Timer", "Discrete Thought-ID R_t", "Coverage Baseline (Mi/Tu)", "Continuous DTM-RSPD R_t", "Base LM Decoder Hidden"]
    all_ex = [m_bridge[k]["all_exact4"] * 100.0 for k in keys_a]
    t3_ex = [m_bridge[k]["t3_exact4"] * 100.0 for k in keys_a]
    x = np.arange(len(labels_a))
    w = 0.35
    b1 = ax.bar(x - w / 2, all_ex, w, label="All Prefix Lengths (Exact-4)", color="#94a3b8")
    b2 = ax.bar(x + w / 2, t3_ex, w, label="Matched Fixed Length t=3 (Exact-4)", color="#2563eb")
    for bars, offset_x in ((b1, -2), (b2, 2)):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if abs(h - 100.0) < 0.05 else f"{h:.1f}%"
            ax.annotate(lbl, (bar.get_x() + bar.get_width() / 2, h), textcoords="offset points", xytext=(offset_x, 3), ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Joint 4-Fact Exact Probe Accuracy (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(a) Controlled Neural Bridge (MultiFact-Para)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    # Panel B: Full Pure-BART Models (StrictPara + MultiFact English held-out t=5)
    ax2 = axes[1]
    exp1 = eval_res["exp1_matched_length_probe"]
    labels_b = ["Uniform-\nTimer", "BART+Timer\n$R_t$", "Continuous\nDTM-RSPD $R_t$", "BART+Cov.\nHidden", "BART-Std\nHidden"]
    keys_b = ["Uniform-Timer", "BART+Timer R_t", "Continuous DTM-RSPD R_t", "BART+Coverage", "BART-Std Hidden"]
    all5 = [exp1[k]["all_exact5_acc"] * 100.0 for k in keys_b]
    auroc = [exp1[k]["all_auroc"] * 100.0 for k in keys_b]
    x2 = np.arange(len(labels_b))
    b3 = ax2.bar(x2 - w / 2, all5, w, label="All Prefixes Exact-5 Acc (%)", color="#0f766e")
    b4 = ax2.bar(x2 + w / 2, auroc, w, label="Mean Fact Probe AUROC (%)", color="#d97706")
    for bars, offset_x in ((b3, -2), (b4, 2)):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if abs(h - 100.0) < 0.05 else f"{h:.1f}%"
            ax2.annotate(lbl, (bar.get_x() + bar.get_width() / 2, h), textcoords="offset points", xytext=(offset_x, 3), ha="center", va="bottom", fontsize=7.3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) Pure-BART Prefix Probing (5-Fact Held-Out)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_exp1_matched_length_probe.png", bbox_inches="tight")
    plt.close(fig)


def fig3_exp2_causal_intervention(out_dir: Path, eval_res: dict) -> None:
    exp2 = eval_res["exp2_causal_intervention"]
    conds = ["original", "delete_place", "restore_place", "swap_place", "random_ctrl"]
    labels = ["Original\n(No Edit)", "Delete Target\nSlots (k=2)", "Restore Target\nSlots", "Swap Target\nSlots (k=2)", "Random Off-Target\nControl (k=2)"]

    src_r = [exp2[c]["src_place_rate"] * 100.0 for c in conds]
    tgt_r = [exp2[c]["tgt_place_rate"] * 100.0 for c in conds]
    ret_r = [exp2[c]["other_facts_retention"] * 100.0 for c in conds]

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    x = np.arange(len(conds))
    w = 0.25
    b1 = ax.bar(x - w, src_r, w, label="Source Location Rate (%)", color="#2563eb")
    b2 = ax.bar(x, tgt_r, w, label="Swapped Target Location Rate (%)", color="#dc2626")
    b3 = ax.bar(x + w, ret_r, w, label="Non-Target Facts Retention (%)", color="#0f766e")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Realized Entity / Fact Rate (%)")
    ax.set_ylim(0, 115)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.set_title("Exp 2: Causal Semantic Bottleneck Intervention (2 of 12 Slots Edited)", y=1.15)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_exp2_causal_intervention.png", bbox_inches="tight")
    plt.close(fig)


def fig4_exp3_pareto_frontier(out_dir: Path, eval_res: dict) -> None:
    pb = eval_res["exp3_pareto_and_viewpoints"]["pareto_buckets"]
    buckets = ["Medium (12-22w)", "Long (23+w)", "Cross-Len Short", "Cross-Len Long"]

    families = [
        ("BART-Std (Temp 0.55–1.15)", ["bart_std_T0.55", "bart_std_T0.75", "bart_std_T0.95", "bart_std_T1.15"], "#475569", "s", "--"),
        ("BART+Coverage (Temp 0.75, 0.95)", ["bart_coverage_T0.75", "bart_coverage_T0.95"], "#d97706", "^", "-."),
        ("BART+Timer Bottleneck (Temp 0.75, 0.95)", ["bart_timer_T0.75", "bart_timer_T0.95"], "#dc2626", "D", ":"),
        (r"DTM-RSPD ($\lambda \in \{0.00, 0.45, 0.75, 0.92\}$)", ["dtm_rspd_lam0.00", "dtm_rspd_lam0.45", "dtm_rspd_lam0.75", "dtm_rspd_lam0.92"], "#0f766e", "o", "-"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), sharey=True)
    for idx, bname in enumerate(buckets):
        ax = axes[idx // 2][idx % 2]
        for fname, keys, color, marker, ls in families:
            xs = [pb[k][bname]["one_minus_self_bleu2"] * 100.0 for k in keys]
            ys = [pb[k][bname]["nli_bidir"] * 100.0 for k in keys]
            yields = [pb[k][bname]["noncopy_valid_yield"] * 100.0 for k in keys]
            ax.plot(xs, ys, marker=marker, color=color, linestyle=ls, linewidth=2.0, markersize=6.5, label=fname)
            if "DTM-RSPD" in fname:
                offsets = {"Medium (12-22w)": (-10, -18), "Long (23+w)": (-36, 12), "Cross-Len Short": (-28, -18), "Cross-Len Long": (12, 6)}
                ox, oy = offsets.get(bname, (8, 8))
                ax.annotate(
                    f"yield {yields[1]:.1f}%",
                    (xs[1], ys[1]),
                    textcoords="offset points",
                    xytext=(ox, oy),
                    fontsize=7.8,
                    color=color,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
                )
            elif "BART-Std" in fname:
                ax.annotate(f"yield {yields[1]:.1f}%", (xs[1], ys[1]), textcoords="offset points", xytext=(8, -10), fontsize=7.5, color=color)
        ax.set_title(bname)
        ax.set_xlabel("Lexical Diversity (1 - Self-BLEU-2, %)")
        if idx % 2 == 0:
            ax.set_ylabel("Bidirectional NLI Fidelity (%)")
        ax.set_ylim(25, 98)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Exp 3: Pure-BART Fidelity-Diversity Operating Regimes Across Held-Out Buckets", y=1.06, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_exp3_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)


def fig5_crn_viewpoints_and_audit(out_dir: Path, eval_res: dict, audit: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))

    # Panel A: Causal CRN Complementary Viewpoint Divergence vs lambda
    ax = axes[0]
    lams = [0.00, 0.45, 0.75, 0.92]
    tags = [f"dtm_rspd_lam{l:.2f}" for l in lams]
    flips = [eval_res["exp3_pareto_and_viewpoints"]["paired_pos_neg_distinct_rate"][t] * 100.0 for t in tags]
    pb = eval_res["exp3_pareto_and_viewpoints"]["pareto_buckets"]
    cl_div = [pb[t]["Cross-Len Long"]["one_minus_self_bleu2"] * 100.0 for t in tags]
    long_d2 = [pb[t]["Long (23+w)"]["distinct_2"] * 100.0 for t in tags]

    l1 = ax.plot(lams, flips, marker="o", linewidth=2.4, color="#2563eb", label=r"CRN Viewpoint Flip Rate $I(Z;Y|M)$ (%)")
    for lx, fy in zip(lams, flips):
        y_off = -13 if abs(lx - 0.75) < 0.05 else 7
        ax.annotate(f"{fy:.1f}%", (lx, fy), textcoords="offset points", xytext=(0, y_off), ha="center", fontsize=8, color="#2563eb", fontweight="bold")
    ax.set_xlabel(r"Doob Lookahead Viewpoint Guidance Scale $\lambda$")
    ax.set_ylabel("CRN Viewpoint Flip Rate (%)", color="#2563eb")
    ax.set_ylim(-2, 36)
    ax.set_xticks(lams)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    l2 = ax_r.plot(lams, cl_div, marker="^", linestyle="--", linewidth=1.8, color="#0f766e", label="Cross-Len Long 1-SelfBLEU2 (%)")
    l3 = ax_r.plot(lams, long_d2, marker="s", linestyle=":", linewidth=1.8, color="#d97706", label="Long (23+w) Distinct-2 (%)")
    ax_r.set_ylabel("Corpus Diversity (%)", color="#0f766e")
    ax_r.set_ylim(44, 57)

    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.8)
    ax.set_title(r"(a) Monotonic Causal Viewpoint Effect $I(Z;Y \mid M) > 0$")

    # Panel B: Non-DeBERTa Independent Audit of StrictPara-EN-Mega
    ax2 = axes[1]
    tiers = ["gold_085", "silver_080", "discovered_fp_hard_neg", "verified_neg"]
    tlabels = ["Gold Pos.\n(>=0.85)", "Silver Pos.\n(0.80-0.85)", "Discovered FP\nHard Neg.", "Verified\nNeg."]
    by_t = audit["independent_cross_audit_n1200"]["by_tier"]
    bge_means = [by_t[t]["bge_large_cos_mean"] for t in tiers]
    rob_means = [by_t[t]["roberta_bertscore_f1_mean"] for t in tiers]

    x = np.arange(len(tiers))
    w = 0.34
    b1 = ax2.bar(x - w / 2, bge_means, w, label="BGE-base-en-v1.5 Cosine", color="#0284c7")
    b2 = ax2.bar(x + w / 2, rob_means, w, label="RoBERTa BERTScore F1", color="#7c3aed")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)
    unrel = audit["independent_cross_audit_n1200"]["unrelated_pair_bge_cos_mean"]
    ax2.axhline(unrel, color="#64748b", linestyle="--", linewidth=1.3, label=f"Unrelated BGE Mean ({unrel:.3f})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tlabels)
    ax2.set_ylabel("Independent Semantic Score")
    ax2.set_ylim(0.2, 1.24)
    ax2.set_title("(b) Non-DeBERTa Cross-Audit of StrictPara-EN-Mega")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_crn_viewpoints_and_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).parent
    out_dir = root / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    v1 = json.loads((root / "dtm_rspd_v1" / "results.json").read_text(encoding="utf-8"))
    bridge = json.loads((root / "dtm_rspd_neural_bridge_results.json").read_text(encoding="utf-8"))
    eval_res = json.loads((root / "paper_final_eval_results.json").read_text(encoding="utf-8"))
    audit = json.loads((root / "strictpara_mega_independent_audit.json").read_text(encoding="utf-8"))

    fig1_conservation_and_collision(root, out_dir, v1, bridge)
    fig2_exp1_matched_length_probe(root, out_dir, bridge, eval_res)
    fig3_exp2_causal_intervention(out_dir, eval_res)
    fig4_exp3_pareto_frontier(out_dir, eval_res)
    fig5_crn_viewpoints_and_audit(out_dir, eval_res, audit)
    print(f"Generated 5 publication figures in {out_dir}")


if __name__ == "__main__":
    main()
