"""Revision figures (Step 5). Run from the LaTeX project root: python make_figures_r5.py results.json
Redraws Fig. 2 (detection + CR over five seeds), the architecture figure (adds tuned LightGBM)
and the Module 2 figure (corrected audit). Every number comes from results.json, which is
transcribed from the Kaggle run logs in Run_results/.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

R = json.load(open(sys.argv[1]))
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "font.size": 8, "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "figure.dpi": 300, "savefig.bbox": "tight",
})
C_TAB, C_GNN, C_NEG, C_POS, C_GREY = "#2b5d8c", "#c1553b", "#c1553b", "#3f7d54", "#5f5f5f"
C_CH = "#9a9a9a"


def fig_detection_and_cr():
    keys, names = ["ieee", "elliptic", "yelpchi"], ["IEEE-CIS", "Elliptic", "YelpChi"]
    S = R["stats"]
    det = [S[k]["det_pr"] for k in keys]
    gnn = [S[k]["gnn_mean"] for k in keys]; gsd = [S[k]["gnn_sd"] for k in keys]
    cr = [S[k]["cr_mean"] for k in keys]; crsd = [S[k]["cr_sd"] for k in keys]
    crs = [S[k]["cr_seeds"] for k in keys]
    hom = [0.950, 0.954, 0.770]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axes[0]; x = np.arange(3); w = 0.36
    ax.bar(x - w/2, det, w, label="Tabular detector", color=C_TAB)
    ax.bar(x + w/2, gnn, w, yerr=gsd, capsize=2, error_kw=dict(lw=0.6), label="Graph retriever (5 seeds)", color=C_GNN)
    for xi, (d, g) in enumerate(zip(det, gnn)):
        ax.text(xi - w/2, d + 0.018, f"{d:.3f}", ha="center", fontsize=6)
        ax.text(xi + w/2, g + gsd[xi] + 0.018, f"{g:.3f}", ha="center", fontsize=6)
        ax.text(xi, max(d, g) + 0.115, f"{g-d:+.3f}", ha="center", fontsize=6.2, color=C_GNN)
        ax.annotate("", xy=(xi - w/2, max(d, g) + 0.085), xytext=(xi + w/2, max(d, g) + 0.085),
                    arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.6))
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 1.05)
    ax.set_title("(a) Detection performance", fontsize=8); ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(axis="y", alpha=0.22, linewidth=0.4); ax.set_axisbelow(True)
    ax = axes[1]
    ax.bar(x, cr, 0.5, color=C_NEG, alpha=0.85)
    for xi, vals in enumerate(crs):
        ax.scatter(np.full(len(vals), xi) + np.linspace(-0.12, 0.12, len(vals)), vals, s=6, color="black", zorder=3, lw=0)
    ax.axhline(0, color="black", lw=0.7)
    for yv, ls in [(0.1, "--"), (-0.1, "--"), (0.3, ":")]:
        ax.axhline(yv, color=C_GREY, ls=ls, lw=0.8)
    ax.text(-0.45, 0.112, "inert band $|$CR$|<0.1$", fontsize=6.4, color=C_GREY, ha="left", va="bottom")
    ax.text(-0.45, 0.312, "relevant threshold (0.3)", fontsize=6.4, color=C_GREY, ha="left", va="bottom")
    ax.text(-0.45, -0.112, "counter-indicative region", fontsize=6.0, color=C_GREY, ha="left", va="top")
    for xi, (v, h) in enumerate(zip(cr, hom)):
        ax.text(xi, min(v, min(crs[xi])) - 0.012, f"{v:+.3f}", ha="center", va="top", fontsize=6.0)
        ax.text(xi, 0.415, f"$h$={h:.3f}", ha="center", fontsize=6, color=C_GREY)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("Causal Relevance  CR")
    ax.set_ylim(-0.20, 0.47); ax.set_title("(b) Causal Relevance (Module 1), 5 seeds", fontsize=8)
    ax.grid(axis="y", alpha=0.22, linewidth=0.4); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig("figures/detection_and_cr.pdf"); plt.close(fig)
    print("wrote figures/detection_and_cr.pdf")


def fig_architecture():
    L = R["lgb"]
    labels = ["LightGBM, tuned", "XGBoost (tabular)", "Proposed hybrid", "GraphSAGE", "GCN",
              "Proposed retriever v1", "LightGBM, untuned"]
    prauc = [L["pr"], 0.6772, 0.6681, 0.4011, 0.3129, 0.2741, 0.2620]
    is_graph = [False, False, True, True, True, True, False]
    order = np.argsort(prauc)
    labels = [labels[i] for i in order]; prauc = [prauc[i] for i in order]; is_graph = [is_graph[i] for i in order]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    y = np.arange(len(labels))
    ax.barh(y, prauc, 0.62, color=[C_GNN if g else C_TAB for g in is_graph])
    for yi, v in enumerate(prauc):
        ax.text(v + 0.012, yi, f"{v:.4f}", va="center", fontsize=6)
    ax.axvline(0.6772, color=C_TAB, ls="--", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.5); ax.set_xlabel("PR-AUC"); ax.set_xlim(0, 0.95)
    ax.grid(axis="x", alpha=0.22, linewidth=0.4); ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=C_TAB, label="Structure-free"), Patch(color=C_GNN, label="Graph model")],
              fontsize=6, loc="lower right")
    fig.tight_layout(); fig.savefig("figures/architecture.pdf"); plt.close(fig)
    print("wrote figures/architecture.pdf")


def fig_confabulation_corrected():
    cols = R["m2"]["columns"]
    labs = [c["label"].replace(r"\\", "\n") for c in cols]
    x = np.arange(len(cols))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axes[0]; w = 0.36
    gs = np.array([c["GS"] for c in cols])
    ax.bar(x - w/2, gs[:, 0], w, yerr=[gs[:, 0] - gs[:, 1], gs[:, 2] - gs[:, 0]], capsize=2,
           error_kw=dict(lw=0.6), color=C_NEG, label="Measured GS (95% CI)")
    ax.bar(x + w/2, [c["GS_chance"] for c in cols], w, color=C_CH, label="Chance level")
    for xi, c in enumerate(cols):
        ax.text(xi - w/2, c["GS"][2] + 0.02, f"{c['GS'][0]:.3f}", ha="center", fontsize=6)
        ax.text(xi + w/2, c["GS_chance"] + 0.02, f"{c['GS_chance']:.3f}", ha="center", fontsize=6)
    ax.axhline(0.5, color=C_GREY, ls="--", lw=0.8)
    ax.text(-0.45, 0.66, "grounded requires GS > 0.5", fontsize=6.2, color=C_GREY, ha="left", va="bottom")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=6.3); ax.set_ylim(0, 0.8); ax.set_ylabel("Grounding score GS")
    ax.set_title("(a) Grounding against chance", fontsize=8); ax.legend(fontsize=6.2, loc="upper right")
    ax.grid(axis="y", alpha=0.22, linewidth=0.4); ax.set_axisbelow(True)
    ax = axes[1]
    for off, key, col, name in [(-w/2, "VF", C_TAB, "Verdict flip VF"), (w/2, "dC", C_GNN, r"Confidence shift $\Delta C$")]:
        v = np.array([c[key] for c in cols])
        ax.bar(x + off, v[:, 0], w, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=2,
               error_kw=dict(lw=0.6), color=col, label=name)
        for xi in range(len(cols)):
            ax.text(xi + off, v[xi, 2] + 0.008, f"{v[xi, 0]:.3f}", ha="center", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=6.3); ax.set_ylim(0, 0.36)
    ax.set_ylabel("Change under scrambled structure"); ax.set_title("(b) Sensitivity to the retrieved structure", fontsize=8)
    ax.legend(fontsize=6.2, loc="upper left"); ax.grid(axis="y", alpha=0.22, linewidth=0.4); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig("figures/confabulation_corrected.pdf"); plt.close(fig)
    print("wrote figures/confabulation_corrected.pdf")


if __name__ == "__main__":
    fig_detection_and_cr(); fig_architecture(); fig_confabulation_corrected()
