# GLIA: A Graph–LLM Information Audit Framework for Trustworthy Fraud Detection

Code, executed notebooks and recorded results for the paper

> Hafsah, Shuangjie Li, Jinghong Zhang, Chongjun Wang. *GLIA: A Graph–LLM Information Audit Framework for Trustworthy Fraud Detection.* (under review)

GLIA audits whether a graph neural network (GNN) retriever and an LLM explainer actually carry
fraud-relevant information beyond a strong tabular detector. It has two modules:

* **Module 1 – Causal Relevance (CR):** how much the retrieved graph evidence changes the detector's
  ranking of suspicious transactions.
* **Module 2 – Explanation audit:** whether an LLM's explanation cites the features that the detector
  actually relied on (grounding score GS, verdict flip VF, confidence shift ΔC, consistency index CI),
  compared against a chance baseline.

## Repository layout

```
glia/                       revision code (importable; also pasted into the Kaggle notebooks)
  statistical_tests.py      multi-seed runs, paired bootstrap CIs, significance tests
  module2_audit.py          corrected Module 2 (normalised verdicts, TreeSHAP drivers, chance baseline, CIs)
  extra_runs.py             YelpChi neighbour-cap sensitivity, tuned LightGBM baseline
  gadbench_loaders.py       loaders for T-Finance and DGraph-Fin
notebooks/
  01_cross_dataset_audit/   main experiments (IEEE-CIS, Elliptic, YelpChi)
  02_architecture_ablation/ architecture ablation and published-detector comparison
  03_component_ablation/    six-component ablation
  revision_runs/            the exact notebooks run on Kaggle for the revision (Runs A–E)
  99_exploratory_superseded/ early exploratory notebook (kept for provenance only; superseded)
figures/make_figures.py     regenerates the paper figures
results/
  measured_values.json      every number reported in the original submission
  original_run_logs/        console logs and figures from the original runs
  revision_runs/            outputs of the revision runs (copied from the Kaggle logs)
data/README.md              where to download the datasets (not redistributed)
```

## Setup

**Kaggle (recommended).** Create a notebook, enable *GPU T4 x2* and *Internet*, attach the data
listed in `data/README.md`, upload the notebook you want to run and choose *Save Version → Save & Run All*.

**Local.** Python 3.10+:

```bash
pip install -r requirements.txt
```

## Reproducing the paper

| Step | Notebook / script | Reproduces |
|---|---|---|
| 1 | `notebooks/01_cross_dataset_audit/GLIA_Multi_Dataset_Experiments.ipynb` | IEEE-CIS and Elliptic detection, CR and confabulation tables |
| 2 | `notebooks/01_cross_dataset_audit/GLIA_YelpChi_Validation_DGL_free.ipynb` | YelpChi rows |
| 3 | `notebooks/02_architecture_ablation/temporal_gnn_all_models.ipynb` | architecture ablation |
| 4 | `notebooks/03_component_ablation/gnn_temporal_complete.ipynb` | component ablation |
| 5 | `python figures/make_figures.py` (original figures) and `python figures/make_figures_r5.py results/revision_results.json` (figures redrawn in the revision) | figures |

### Revision runs (reviewer requests)

| Run | Notebook | What it adds |
|---|---|---|
| A | `notebooks/revision_runs/GLIA_RunA_module2_IEEE.ipynb` | corrected Module 2 on IEEE-CIS, two LLM sizes, 95% CIs and chance baseline |
| B1 | `notebooks/revision_runs/GLIA_RunB1_stats_IEEE.ipynb` | 5-seed CR, paired bootstrap and Wilcoxon tests on IEEE-CIS |
| B2/D | `notebooks/revision_runs/GLIA_RunB2D_Elliptic.ipynb` | the same statistics and Module 2 on Elliptic |
| C | `notebooks/revision_runs/GLIA_RunC_YelpChi.ipynb`, then `GLIA_RunC_YelpChi_M2only.ipynb` | YelpChi statistics and degree-cap sensitivity (caps 5, 10, 20; cap 30 exceeds a 16 GB GPU), then Module 2 |
| E | `notebooks/revision_runs/GLIA_RunE_LightGBM.ipynb` | tuned LightGBM baseline (30-trial random search on validation PR-AUC) |

Each notebook prints a block that starts with `######## COPY FROM HERE ########`; those blocks are stored in:

| Recorded output |
|---|
| `results/revision_runs/RunA_module2_IEEE.txt` |
| `results/revision_runs/RunB1_stats_IEEE.txt` |
| `results/revision_runs/RunB2_stats_Elliptic.txt` |
| `results/revision_runs/RunC_cap_sensitivity_YelpChi.txt` |
| `results/revision_runs/RunC_module2_YelpChi.txt` |
| `results/revision_runs/RunC_stats_YelpChi.txt` |
| `results/revision_runs/RunD_module2_Elliptic.txt` |
| `results/revision_runs/RunE_tuned_LightGBM.txt` |

## Evaluation protocols

Headline results use a leak-free temporal split. Ablations use a 60/20/20 stratified split; the two
protocols give different absolute numbers and should not be compared directly. Decision thresholds
for F1 are chosen on the validation set.

## Main settings

Seed 42 (seeds 42–46 for multi-seed runs); 2-hop ego-networks; temporal decay λ = 5; retriever = two
TransformerConv layers; Adam (lr 1e-3, weight decay 5e-4), early stopping on validation PR-AUC;
XGBoost (500 trees, depth 6, lr 0.05); Module 2 with Qwen2.5-1.5B/3B-Instruct, greedy decoding.

## Citation

See `CITATION.cff`. The full reference will be added on publication.

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences and are not included.
