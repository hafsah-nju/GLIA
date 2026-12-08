"""
Generates the GLIA paper figures from the measured experimental values.

Every number below is transcribed from the reported results; nothing is simulated.
Outputs vector PDFs into ./figures/ for inclusion in the manuscript.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.size": 8,
    "font.family": "serif",
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

C_TAB = "#2b5d8c"     # tabular detector
C_GNN = "#c1553b"     # graph model
C_NEG = "#c1553b"
C_POS = "#3f7d54"
C_GREY = "#8a8a8a"

# ----------------------------------------------------------------------------
# Figure 2 — Detection performance and Causal Relevance across the three datasets
# ----------------------------------------------------------------------------
def fig_detection_and_cr():
    datasets = ["IEEE-CIS", "Elliptic", "YelpChi"]
    det = [0.4575, 0.7919, 0.8168]
    gnn = [0.3094, 0.3278, 0.4799]
    cr = [-0.0005, -0.0134, -0.1209]
    homophily = [0.950, 0.954, 0.770]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))

    # (a) PR-AUC comparison
    ax = axes[0]
    x = np.arange(len(datasets))
    w = 0.36
    ax.bar(x - w/2, det, w, label="Tabular detector", color=C_TAB)
    ax.bar(x + w/2, gnn, w, label="GAT retriever", color=C_GNN)
    for xi, (d, g) in enumerate(zip(det, gnn)):
        ax.text(xi - w/2, d + 0.018, f"{d:.3f}", ha="center", fontsize=6)
        ax.text(xi + w/2, g + 0.018, f"{g:.3f}", ha="center", fontsize=6)
        # gap annotation placed above both bars so it cannot overlap them
        ax.text(xi, max(d, g) + 0.115, f"{g-d:+.3f}", ha="center",
                fontsize=6.2, color=C_GNN)
        ax.annotate("", xy=(xi - w/2, max(d, g) + 0.085),
                    xytext=(xi + w/2, max(d, g) + 0.085),
                    arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.6))
    ax.set_xticks(x); ax.set_xticklabels(datasets)
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1.05)
    ax.set_title("(a) Detection performance", fontsize=8)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(axis="y", alpha=0.22, linewidth=0.4)
    ax.set_axisbelow(True)

    # (b) Causal Relevance with decision thresholds
    ax = axes[1]
    bars = ax.bar(x, cr, 0.5, color=C_NEG)
    ax.axhline(0, color="black", lw=0.7)
    ax.axhline(0.1, color=C_GREY, ls="--", lw=0.8)
    ax.axhline(0.3, color=C_GREY, ls=":", lw=0.8)
    ax.text(-0.45, 0.112, "inert threshold (0.1)", fontsize=5.8,
            color=C_GREY, ha="left", va="bottom")
    ax.text(-0.45, 0.312, "causally relevant threshold (0.3)", fontsize=5.8,
            color=C_GREY, ha="left", va="bottom")
    for xi, (v, h) in enumerate(zip(cr, homophily)):
        ax.text(xi, v - 0.018, f"{v:.4f}", ha="center", va="top", fontsize=6.2)
        ax.text(xi, 0.415, f"$h$={h:.3f}", ha="center", fontsize=6, color=C_GREY)
    ax.set_xticks(x); ax.set_xticklabels(datasets)
    ax.set_ylabel("Causal Relevance  CR")
    ax.set_ylim(-0.20, 0.47)
    ax.set_title("(b) Causal Relevance (Module 1)", fontsize=8)
    ax.grid(axis="y", alpha=0.22, linewidth=0.4)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig("figures/detection_and_cr.pdf")
    plt.close(fig)
    print("wrote figures/detection_and_cr.pdf")


# ----------------------------------------------------------------------------
# Figure 3 — Architecture comparison (stratified protocol)
# ----------------------------------------------------------------------------
def fig_architecture():
    labels = [
        "XGBoost (tabular)",
        "Proposed hybrid",
        "GraphSAGE",
        "GCN",
        "Proposed retriever v1",
        "LightGBM (tabular)",
    ]
    prauc = [0.6772, 0.6681, 0.4011, 0.3129, 0.2741, 0.2620]
    is_graph = [False, True, True, True, True, False]

    order = np.argsort(prauc)
    labels = [labels[i] for i in order]
    prauc = [prauc[i] for i in order]
    is_graph = [is_graph[i] for i in order]

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    colors = [C_GNN if g else C_TAB for g in is_graph]
    y = np.arange(len(labels))
    ax.barh(y, prauc, 0.62, color=colors)
    for yi, v in enumerate(prauc):
        ax.text(v + 0.012, yi, f"{v:.4f}", va="center", fontsize=6)
    ax.axvline(0.6772, color=C_TAB, ls="--", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("PR-AUC")
    ax.set_xlim(0, 0.80)
    ax.grid(axis="x", alpha=0.22, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=C_TAB, label="Structure-free"),
                       Patch(color=C_GNN, label="Graph model")],
              fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig("figures/architecture.pdf")
    plt.close(fig)
    print("wrote figures/architecture.pdf")


# ----------------------------------------------------------------------------
# Figure 4 — Component ablation
# ----------------------------------------------------------------------------
def fig_ablation():
    comps = [
        "- residual connections",
        "- multi-relational edges",
        "- graph structural feats.",
        "- velocity features",
        "- focal loss ($\\rightarrow$ BCE)",
    ]
    delta = [-0.0644, -0.0416, -0.0099, -0.0017, +0.0715]

    order = np.argsort(delta)
    comps = [comps[i] for i in order]
    delta = [delta[i] for i in order]

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    colors = [C_POS if d > 0 else C_NEG for d in delta]
    y = np.arange(len(comps))
    ax.barh(y, delta, 0.6, color=colors)
    ax.axvline(0, color="black", lw=0.7)
    for yi, d in enumerate(delta):
        off = 0.004 if d > 0 else -0.004
        ax.text(d + off, yi, f"{d:+.4f}", va="center",
                ha="left" if d > 0 else "right", fontsize=6)
    ax.set_yticks(y); ax.set_yticklabels(comps, fontsize=6.5)
    ax.set_xlabel("$\\Delta$ PR-AUC vs. ablation reference run")
    ax.set_xlim(-0.095, 0.105)
    ax.grid(axis="x", alpha=0.22, linewidth=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("figures/ablation.pdf")
    plt.close(fig)
    print("wrote figures/ablation.pdf")


# ----------------------------------------------------------------------------
# Figure 5 — Confabulation signature (Module 2, IEEE-CIS)
# ----------------------------------------------------------------------------
def fig_confabulation():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))

    # (a) measured quantities vs what a grounded reasoner would produce
    ax = axes[0]
    names = ["Grounding\nGS", "Verdict flip\nVF", "Confidence\nshift $\\Delta C$"]
    measured = [0.007, 0.600, 0.006]
    x = np.arange(len(names))
    bars = ax.bar(x, measured, 0.5,
                  color=[C_NEG, C_NEG, C_NEG])
    for xi, v in enumerate(measured):
        ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=6.5)
    ax.axhline(0.5, color=C_GREY, ls="--", lw=0.8)
    ax.text(-0.42, 0.515, "grounded GS threshold (0.5)", fontsize=5.8,
            color=C_GREY, ha="left", va="bottom")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=6.5)
    ax.set_ylabel("Value")
    ax.set_ylim(0, 0.78)
    ax.set_title("(a) Measured audit quantities", fontsize=8)
    ax.grid(axis="y", alpha=0.22, linewidth=0.4)
    ax.set_axisbelow(True)

    # (b) CI on a log scale against the interpretation bands
    ax = axes[1]
    ci = 100.0
    ax.bar([0], [ci], 0.4, color=C_NEG)
    ax.text(0, ci * 1.15, f"CI = {ci:.1f}", ha="center", fontsize=7)
    ax.axhline(2, color=C_POS, ls="--", lw=0.9)
    ax.axhline(10, color=C_GREY, ls=":", lw=0.9)
    # labels sit just above their lines, clear of the bar
    ax.text(0.30, 2.35, "grounded (CI < 2)", fontsize=6, color=C_POS,
            va="bottom", ha="left")
    ax.text(0.30, 11.8, "confabulated (CI > 10)", fontsize=6, color=C_GREY,
            va="bottom", ha="left")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 600)
    ax.set_xlim(-0.45, 1.5)
    ax.set_xticks([0]); ax.set_xticklabels(["IEEE-CIS"], fontsize=7)
    ax.set_ylabel("Confabulation Index  CI  (log scale)")
    ax.set_title("(b) Confabulation Index", fontsize=8)
    ax.grid(axis="y", alpha=0.22, linewidth=0.4)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig("figures/confabulation.pdf")
    plt.close(fig)
    print("wrote figures/confabulation.pdf")


if __name__ == "__main__":
    fig_detection_and_cr()
    fig_architecture()
    fig_ablation()
    fig_confabulation()
    print("\nAll figures generated from measured values.")
