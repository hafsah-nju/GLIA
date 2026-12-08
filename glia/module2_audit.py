"""
GLIA Module 2 - corrected protocol (Reviewer 3, comment 3).

Fixes the four problems found in the reported pilot run:
  1. verdicts are normalised ('fraud'/'fraudulent'/'suspicious' -> fraud) before VF and accuracy;
  2. the detector's per-instance drivers D(x_i) (exact TreeSHAP via XGBoost pred_contribs, no
     `shap` library needed) are SHOWN in the prompt and CITABLE, mixed with an equal number of
     distractor features in random order, and a chance-level GS baseline is reported;
  3. the detector's fraud score is NOT shown, so it cannot anchor the reasoner's confidence;
  4. every per-transaction record is saved (JSONL), and GS, VF, dC and CI get bootstrap 95% CIs.
It also supports several reasoners and all three datasets.

USE: paste into GLIA_Multi_Dataset_Experiments.ipynb (or the YelpChi notebook) after the cells
that define GLIADataset, the loaders, train_retriever, get_top_neighbours, SEED and DEVICE; then
    res = run_module2_corrected(load_ieee_cis(), n_audit=200)
Send the printed summary and the saved JSONL files back for the manuscript.
"""
import json, random, re, textwrap
import numpy as np

REASONERS = [
    "Qwen/Qwen2.5-1.5B-Instruct",       # the reasoner of the pilot
    "Qwen/Qwen2.5-3B-Instruct",         # larger, open, fits a T4 in fp16
    "microsoft/Phi-3.5-mini-instruct",  # different model family, open
]
K_DRIVERS, K_DISTRACT, N_NEIGH = 6, 6, 6

# ---------------------------------------------------------------- helpers (pure, testable)
def normalise_verdict(v):
    s = re.sub(r"[^a-z ]", " ", str(v or "").lower()).strip()
    if not s:
        return None
    if re.search(r"\b(not fraud|non fraud|no fraud|legit\w*|normal|benign|genuine|licit)\b", s):
        return "legit"
    if re.search(r"\b(fraud\w*|illicit|suspicious|spam\w*|scam)\b", s):
        return "fraud"
    return None

def jaccard(a, b):
    a, b = set(a or []), set(b or [])
    return len(a & b) / len(a | b) if (a or b) else 0.0

def chance_gs(n_shown, k_drivers, n_cited, trials=20000, seed=0):
    """Expected Jaccard if the reasoner cited n_cited of the shown features uniformly at random."""
    rng = np.random.RandomState(seed); shown = np.arange(n_shown); drivers = set(range(k_drivers))
    return float(np.mean([jaccard(set(rng.choice(shown, n_cited, replace=False)), drivers) for _ in range(trials)]))

def bootstrap_ci(values, stat=np.mean, n_boot=5000, seed=0):
    x = np.asarray(values, dtype=float); rng = np.random.RandomState(seed)
    b = [stat(x[rng.randint(0, len(x), len(x))]) for _ in range(n_boot)]
    return float(stat(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def summarise(records, eps=1e-8):
    ok = [r for r in records if r["real"] and r["scr"]
          and normalise_verdict(r["real"].get("verdict")) and normalise_verdict(r["scr"].get("verdict"))]
    gs = [jaccard(r["real"].get("cited_features"), r["drivers"]) for r in ok]
    vf = [normalise_verdict(r["real"]["verdict"]) != normalise_verdict(r["scr"]["verdict"]) for r in ok]
    dc = [abs(float(r["real"].get("confidence") or 0) - float(r["scr"].get("confidence") or 0)) for r in ok]
    acc = [(normalise_verdict(r["real"]["verdict"]) == "fraud") == bool(r["y"]) for r in ok]
    out = dict(n_audited=len(records), n_valid=len(ok))
    if ok:
        out.update(GS=bootstrap_ci(gs), VF=bootstrap_ci(vf), dC=bootstrap_ci(dc), accuracy=bootstrap_ci(acc))
        idx = np.arange(len(ok)); rng = np.random.RandomState(0)
        cis = []
        for _ in range(5000):
            s = idx[rng.randint(0, len(idx), len(idx))]
            cis.append(np.mean(np.array(vf)[s]) / (np.mean(np.array(dc)[s]) + eps))
        out["CI"] = (float(np.mean(vf) / (np.mean(dc) + eps)), float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5)))
        n_cited = int(round(np.mean([len(r["real"].get("cited_features") or []) for r in ok]))) or 1
        out["GS_chance"] = chance_gs(K_DRIVERS + K_DISTRACT, K_DRIVERS, min(n_cited, K_DRIVERS + K_DISTRACT))
    return out

# ---------------------------------------------------------------- detector drivers (TreeSHAP)
def treeshap_drivers(det, X_rows, feat_names, k=K_DRIVERS):
    import xgboost as xgb
    contrib = det.get_booster().predict(xgb.DMatrix(X_rows), pred_contribs=True)[:, :-1]  # drop bias
    return [[feat_names[j] for j in np.argsort(-np.abs(c))[:k]] for c in contrib]

# ---------------------------------------------------------------- prompt
def serialise(gd, seed, neighbours, shown_idx):
    fx = lambda v: ", ".join(f"{gd.feat_names[j]}={float(gd.x[v][j]):.2f}" for j in shown_idx)
    lines = [f"TARGET node #{seed}: {fx(seed)}",
             "Connected nodes (ranked by the graph model's influence, highest first):"]
    lines += [f"  [{r}] node #{v}: {fx(v)}" for r, v in enumerate(neighbours, 1)]
    return "\n".join(lines)

SCHEMA = '{"verdict":"fraud or legit","confidence":0.0,"cited_features":["..."],"reasoning_steps":["..."]}'
def build_prompt(tok, serialised, allowed):
    system = "You are a financial fraud analyst. Respond ONLY with a single JSON object."
    user = textwrap.dedent(f"""
        A graph model has flagged this node and surfaced its most influential neighbours.
        Feature values are standardised (z-scores).

        {serialised}

        Decide whether the TARGET is fraud or legit, using the evidence above.
        Return exactly this JSON: {SCHEMA}
        "verdict" must be exactly "fraud" or "legit"; "confidence" is your probability that
        the verdict is correct; cited_features must only contain names from: {', '.join(allowed)}
    """).strip()
    return tok.apply_chat_template([{"role": "system", "content": system},
                                    {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)

def generate(tok, llm, prompt, max_new_tokens=400):
    import torch
    ids = tok(prompt, return_tensors="pt").to(llm.device)
    with torch.no_grad():
        out = llm.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                           temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    gen = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
    gen = re.sub(r"^```(json)?|```$", "", gen.strip(), flags=re.M).strip()
    for cand in reversed(re.findall(r"\{.*?\}", gen, re.S) or [gen]):
        for c in (cand, re.sub(r",\s*([\]}])", r"\1", cand.replace("'", '"'))):
            try:
                return json.loads(c), gen
            except Exception:
                pass
    return None, gen

# ---------------------------------------------------------------- main
def run_module2_corrected(gd, n_audit=200, reasoners=REASONERS, model=None, det=None, out_prefix="m2",
                          train_kwargs=None, max_new_tokens=300):
    import torch, xgboost as xgb
    from transformers import AutoTokenizer, AutoModelForCausalLM
    rng = random.Random(SEED)                                                    # noqa: F821
    if model is None:
        model = train_retriever(gd, **(train_kwargs or {}))                      # noqa: F821
    X, y = gd.x.numpy(), gd.y.numpy()
    tr = (gd.train_mask & (gd.y >= 0)).numpy(); te_ids = np.where((gd.test_mask & (gd.y >= 0)).numpy())[0]
    if det is None:
        pw = float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()))
        det = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, scale_pos_weight=pw, tree_method="hist",
                                random_state=SEED, verbosity=0).fit(X[tr], y[tr])   # noqa: F821
    p_te = det.predict_proba(X[te_ids])[:, 1]
    audited = [int(te_ids[i]) for i in np.argsort(-p_te)[:n_audit]]
    drivers = dict(zip(audited, treeshap_drivers(det, X[audited], gd.feat_names)))
    name2idx = {n: j for j, n in enumerate(gd.feat_names)}
    summaries = {}
    for rname in reasoners:
        tok = AutoTokenizer.from_pretrained(rname, trust_remote_code=True)
        llm = AutoModelForCausalLM.from_pretrained(rname, torch_dtype=torch.float16,
                                                   device_map="auto", trust_remote_code=True).eval()
        records = []
        for i, s in enumerate(audited):
            drv = drivers[s]
            pool = [n for n in gd.feat_names if n not in drv]
            shown = drv + rng.sample(pool, K_DISTRACT); rng.shuffle(shown)
            shown_idx = [name2idx[n] for n in shown]
            neigh, _ = get_top_neighbours(model, gd, s, N_NEIGH)                 # noqa: F821
            fake = rng.sample(list(te_ids), len(neigh)) if neigh else []
            real, raw_r = generate(tok, llm, build_prompt(tok, serialise(gd, s, neigh, shown_idx), shown), max_new_tokens)
            scr, raw_s = generate(tok, llm, build_prompt(tok, serialise(gd, s, fake, shown_idx), shown), max_new_tokens)
            records.append(dict(seed=s, y=int(y[s]), drivers=drv, shown=shown, real=real, scr=scr,
                                raw_real=raw_r, raw_scr=raw_s))
            if (i + 1) % 20 == 0:
                print(f"  {rname}: {i+1}/{len(audited)}")
        fn = f"{out_prefix}_{gd.name}_{rname.split('/')[-1]}.jsonl"
        with open(fn, "w") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
        summaries[rname] = summarise(records)
        print(f"\n######## COPY FROM HERE ########\n=== {gd.name} | {rname} ===\n{json.dumps(summaries[rname], indent=1)}\n(saved {fn})")
        del llm; torch.cuda.empty_cache()
    return summaries
