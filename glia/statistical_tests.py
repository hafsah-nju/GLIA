"""
GLIA - statistical tests for the revision (Reviewer 1, comment 13; also Reviewer 3, comment 4).

HOW TO USE
  Copy this file next to the notebooks (or paste it into a new cell) and run the
  example at the bottom AFTER the existing cells of GLIA_Multi_Dataset_Experiments.ipynb /
  GLIA_YelpChi_Validation_DGL_free.ipynb have defined: load_ieee_cis / load_elliptic /
  load_yelpchi, train_retriever, build_detector_and_shap, predict_all,
  module1_causal_relevance, SEED.

WHAT IT PRODUCES (one row per dataset), to be reported in the revised paper
  1. Multi-seed results: PR-AUC / ROC-AUC of detector and retriever over N seeds (mean +/- std).
  2. Paired bootstrap 95% CI and p-value for the PR-AUC and ROC-AUC difference
     (detector - retriever) on the same test nodes.
  3. Wilcoxon signed-rank test over seeds for detector vs retriever PR-AUC.
  4. Bootstrap 95% CI for CR (mean Fidelity+ over V_h) and a one-sided t-test of CR < 0.1
     (the inertness threshold).
"""
import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def paired_bootstrap(y, p_a, p_b, metric=average_precision_score, n_boot=2000, seed=0):
    """CI and two-sided p-value for metric(a) - metric(b) on the same test examples."""
    rng = np.random.RandomState(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    obs = metric(y, p_a) - metric(y, p_b)
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if y[idx].min() == y[idx].max():
            continue  # resample lacks one class
        diffs.append(metric(y[idx], p_a[idx]) - metric(y[idx], p_b[idx]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided p-value: share of bootstrap differences on the other side of zero
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return dict(diff=obs, ci_low=lo, ci_high=hi, p_value=max(p, 1.0 / len(diffs)))


def cr_statistics(fid_plus_values, threshold=0.1, n_boot=5000, seed=0):
    """Bootstrap CI for CR and one-sided test of H0: CR >= threshold vs H1: CR < threshold."""
    x = np.asarray(fid_plus_values, dtype=float)
    rng = np.random.RandomState(seed)
    boots = np.array([x[rng.randint(0, len(x), len(x))].mean() for _ in range(n_boot)])
    t = stats.ttest_1samp(x, threshold, alternative='less')
    return dict(CR=x.mean(), ci_low=np.percentile(boots, 2.5), ci_high=np.percentile(boots, 97.5),
                n=len(x), t_stat=t.statistic, p_value_CR_below_threshold=t.pvalue)


def multi_seed_audit(loader_fn, seeds=(42, 43, 44, 45, 46), n_module1=150, train_kwargs=None):
    """Re-runs training + Module 1 for several seeds. Returns per-seed records."""
    import random, torch
    gd = loader_fn()
    records = []
    for s in seeds:
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(s)
        model = train_retriever(gd, **(train_kwargs or {}))         # noqa: F821 (defined in notebook)
        det, det_m, shap_top, te_ids, p_te = build_detector_and_shap(gd)  # noqa: F821
        p_all = predict_all(model, gd)                               # noqa: F821
        te_mask = (gd.test_mask & (gd.y >= 0)).numpy()
        y_te = gd.y.numpy()[te_mask]
        p_gnn = p_all[te_mask]
        order = np.argsort(-p_te)
        flagged = [int(te_ids[i]) for i in order[:n_module1]]
        cr, rows = module1_causal_relevance(model, gd, flagged)    # noqa: F821
        records.append(dict(
            seed=s,
            det_pr=average_precision_score(y_te, p_te), det_roc=roc_auc_score(y_te, p_te),
            gnn_pr=average_precision_score(y_te, p_gnn), gnn_roc=roc_auc_score(y_te, p_gnn),
            boot_pr=paired_bootstrap(y_te, p_te, p_gnn),
            boot_roc=paired_bootstrap(y_te, p_te, p_gnn, metric=roc_auc_score),
            cr_stats=cr_statistics([r['fidelity_plus'] for r in rows]),
        ))
        print(f"seed {s}: det PR-AUC {records[-1]['det_pr']:.4f} | GNN PR-AUC {records[-1]['gnn_pr']:.4f} "
              f"| CR {records[-1]['cr_stats']['CR']:.4f} "
              f"[{records[-1]['cr_stats']['ci_low']:.4f}, {records[-1]['cr_stats']['ci_high']:.4f}]")
    return gd.name, records


def summarise(name, records):
    det = np.array([r['det_pr'] for r in records]); gnn = np.array([r['gnn_pr'] for r in records])
    crs = np.array([r['cr_stats']['CR'] for r in records])
    w = stats.wilcoxon(det, gnn, alternative='greater') if len(records) >= 5 else None
    print("\n######## COPY FROM HERE ########")
    print(f"=== {name}: {len(records)} seeds ===")
    for r in records:
        print(f"seed {r['seed']}: det PR {r['det_pr']:.4f} ROC {r['det_roc']:.4f} | GNN PR {r['gnn_pr']:.4f} ROC {r['gnn_roc']:.4f} | CR {r['cr_stats']['CR']:.4f} [{r['cr_stats']['ci_low']:.4f},{r['cr_stats']['ci_high']:.4f}] | PR diff CI [{r['boot_pr']['ci_low']:.4f},{r['boot_pr']['ci_high']:.4f}] p={r['boot_pr']['p_value']:.3g} | ROC diff CI [{r['boot_roc']['ci_low']:.4f},{r['boot_roc']['ci_high']:.4f}]")
    print(f"Detector PR-AUC  {det.mean():.4f} +/- {det.std(ddof=1):.4f}")
    print(f"Retriever PR-AUC {gnn.mean():.4f} +/- {gnn.std(ddof=1):.4f}")
    print(f"CR               {crs.mean():.4f} +/- {crs.std(ddof=1):.4f}")
    b = records[0]['boot_pr']
    print(f"Paired bootstrap (seed {records[0]['seed']}): PR-AUC diff {b['diff']:.4f} "
          f"95% CI [{b['ci_low']:.4f}, {b['ci_high']:.4f}], p = {b['p_value']:.4g}")
    c = records[0]['cr_stats']
    print(f"CR < 0.1 one-sided t-test (seed {records[0]['seed']}): t = {c['t_stat']:.2f}, p = {c['p_value_CR_below_threshold']:.3g}")
    if w is not None:
        print(f"Wilcoxon signed-rank over seeds (detector > retriever): W = {w.statistic:.1f}, p = {w.pvalue:.4g}")


# ---------------- example (run inside the notebook) ----------------
# Multi-dataset notebook:
#   name, recs = multi_seed_audit(load_ieee_cis);  summarise(name, recs)
#   name, recs = multi_seed_audit(load_elliptic);  summarise(name, recs)
# YelpChi notebook (small mini-batches, degree cap 10 as in the paper):
#   name, recs = multi_seed_audit(lambda: load_yelpchi(max_deg=10),
#                                 train_kwargs=dict(train_chunk=64, infer_chunk=256)); summarise(name, recs)
# Send the printed output back and the paper's tables/text will be updated with these numbers.
