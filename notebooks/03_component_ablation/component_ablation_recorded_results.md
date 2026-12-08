# Component ablation — recorded results (paper Table 7)

**Code:** `gnn_temporal_complete.ipynb`, Cell 17 (`ABLATION STUDY`).
**Protocol:** full IEEE-CIS (590,540 transactions), 60/20/20 stratified split, identical
preprocessing and random seed across all six configurations; one component removed per row.

The notebook in this folder was saved with its outputs cleared, so the figures below are
transcribed from the run record in `Comparison_Report.docx` (Section 1.2, "Table 2 —
Ablation Study"), which is the report written directly from that run. They are the
numbers printed in Table 7 of the manuscript, unchanged.

| Configuration | ROC-AUC | PR-AUC | F1 | Prec. | Recall | MCC | ΔPR-AUC |
|---|---|---|---|---|---|---|---|
| Proposed retriever v1 (ablation reference) | 0.8105 | 0.2929 | 0.3196 | 0.3840 | 0.2737 | 0.3038 | — |
| − residual connections | 0.7490 | 0.2285 | 0.2809 | 0.2995 | 0.2645 | 0.2571 | −0.0644 |
| − multi-relational edges | 0.8055 | 0.2513 | 0.3124 | 0.3569 | 0.2778 | 0.2931 | −0.0416 |
| − graph structural features | 0.7979 | 0.2830 | 0.3182 | 0.3404 | 0.2986 | 0.2958 | −0.0099 |
| − velocity features | 0.8039 | 0.2912 | 0.3229 | 0.3541 | 0.2967 | 0.3018 | −0.0017 |
| − focal loss (→ weighted BCE) | 0.8579 | 0.3644 | 0.3818 | 0.4564 | 0.3282 | 0.3684 | **+0.0715** |

## The two v1 numbers, and why both appear in the paper

The same v1 configuration scores **0.2741** PR-AUC in Table 5 (architecture ablation,
`02_architecture_ablation/`) and **0.2929** here. These were separate training runs under
different random initialisations of the same architecture on the same split. The 0.0188
spread between them is the paper's direct measurement of run-to-run variation on this
architecture, and Section 5.1 uses it to bound which component effects can be read as
reliable: the velocity-feature effect (0.0017) and the graph-structural-feature effect
(0.0099) both fall inside it and are reported as not distinguishable from zero, while the
residual-connection effect (0.0644) and the focal-loss effect (0.0715) exceed it by a
factor of three or more.

Every Δ in the table above is computed against the 0.2929 reference **within this run**, so
the component comparisons are internally consistent regardless of which absolute baseline
is taken. Do not recompute the deltas against Table 5's 0.2741.

## Reproducing

Run `gnn_temporal_complete.ipynb` top to bottom on Kaggle with the IEEE-CIS competition
data attached and a T4 GPU. Cell 17 trains all six configurations (60 epochs, patience 4)
and prints the table. Expect absolute PR-AUC to land within roughly ±0.02 of the figures
above on a different seed; the ordering of the component effects is what the paper's
argument rests on, not the absolute values.
