"""
GLIA - two further runs requested by Reviewer 3 (comment 2 and comment 4).
Paste into the notebooks named below, after their existing cells. Send the printed output back.
"""
import numpy as np

# ---------------------------------------------------------------------------------------------
# (a) YelpChi degree-cap sensitivity (R3-2). Notebook: GLIA_YelpChi_Validation_DGL_free.ipynb
# ---------------------------------------------------------------------------------------------
def yelpchi_cap_sensitivity(caps=(5, 10, 20, 30), n_module1=150):
    """Re-runs detection + Module 1 on YelpChi for several degree caps (no LLM needed)."""
    rows = []
    for cap in caps:
        gd = load_yelpchi(max_deg=cap)                                            # noqa: F821
        model = train_retriever(gd, train_chunk=64, infer_chunk=256)              # noqa: F821
        det, det_m, shap_top, te_ids, p_te = build_detector_and_shap(gd)          # noqa: F821
        te = (gd.test_mask & (gd.y >= 0)).numpy()
        gnn_m = metrics(gd.y.numpy()[te], predict_all(model, gd)[te], "retriever")  # noqa: F821
        flagged = [int(te_ids[i]) for i in np.argsort(-p_te)[:n_module1]]
        cr, _ = module1_causal_relevance(model, gd, flagged)                      # noqa: F821
        rows.append(dict(cap=cap, edges=int(gd.edge_index.shape[1]), det_PR=round(det_m["PR_AUC"], 4),
                         gnn_PR=round(gnn_m["PR_AUC"], 4), CR=round(cr["CR"], 4),
                         Fid_minus=round(cr.get("fidelity_minus_mean", float("nan")), 4)))
        print(rows[-1])
    print("\n######## COPY FROM HERE ########")
    for r in rows: print(r)
    return rows
# rows = yelpchi_cap_sensitivity()

# ---------------------------------------------------------------------------------------------
# (b) A properly tuned LightGBM (R3-4). Notebook: 03_component_ablation/gnn_temporal_complete.ipynb
#     (uses X_tr, y_tr, X_va, y_va, X_te, y_te, SCALE_POS, SEED, compute_metrics from that notebook)
# ---------------------------------------------------------------------------------------------
def tuned_lightgbm(n_trials=30):
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score
    rng = np.random.RandomState(SEED)                                             # noqa: F821
    best, best_params = -1, None
    for t in range(n_trials):
        params = dict(n_estimators=3000, learning_rate=float(rng.choice([0.01, 0.03, 0.05])),
                      num_leaves=int(rng.choice([31, 63, 127, 255])), max_depth=-1,
                      min_child_samples=int(rng.choice([20, 50, 100])),
                      subsample=0.8, subsample_freq=1, colsample_bytree=float(rng.choice([0.5, 0.8])),
                      reg_lambda=float(rng.choice([0.0, 1.0, 5.0])),
                      scale_pos_weight=float(rng.choice([1.0, np.sqrt(SCALE_POS), SCALE_POS])),  # noqa: F821
                      random_state=SEED, verbose=-1, n_jobs=-1)                   # noqa: F821
        m = lgb.LGBMClassifier(**params)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="average_precision",   # noqa: F821
              callbacks=[lgb.early_stopping(100, verbose=False)])
        ap = average_precision_score(y_va, m.predict_proba(X_va)[:, 1])          # noqa: F821
        if ap > best:
            best, best_params, best_model = ap, params, m
        print(f"trial {t+1}: val PR-AUC {ap:.4f} (best {best:.4f})")
    res = compute_metrics(y_te, best_model.predict_proba(X_te)[:, 1], "LightGBM (tuned)")  # noqa: F821
    print("\n######## COPY FROM HERE ########")
    print("best params:", best_params); print("TEST:", res)
    return res
# res = tuned_lightgbm()
