"""
GLIA - loaders for two larger GADBench datasets (Reviewer 2, recommendation).
UNTESTED here (no data access in the editing environment): run once on Kaggle and check the
printed node/edge counts against the figures below before using the results.

Paste into GLIA_Multi_Dataset_Experiments.ipynb after the cell that defines GLIADataset,
LAMBDA_DECAY, SEED and EPS, then:
    result_dg = run_glia(load_dgraphfin(), run_module2=False)
    result_tf = run_glia(load_tfinance(),  run_module2=False)

Expected sizes (GADBench, Tang et al., NeurIPS 2023):
    DGraph-Fin : 3,700,550 nodes, 4,300,999 edges, 17 features, ~1.3% fraud among labelled users
    T-Finance  : 39,357 nodes, 21,222,543 edges, 10 features, ~4.6% fraud
"""
import os, subprocess
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def _find(name):
    r = subprocess.run(["find", "/kaggle/input", "-iname", name], capture_output=True, text=True)
    hits = [h for h in r.stdout.strip().split("\n") if h]
    if not hits:
        raise FileNotFoundError(f"{name} not found under /kaggle/input - attach it as a notebook input.")
    return hits[0]


def _idx_to_mask(idx, n):
    m = torch.zeros(n, dtype=torch.bool); m[torch.as_tensor(idx, dtype=torch.long)] = True; return m


def load_dgraphfin(path=None, lambda_decay=None):
    """DGraph-Fin (https://dgraph.xinye.com, file dgraphfin.npz).
    Labels: 0 = normal, 1 = fraud, 2/3 = background users (kept in the graph, unlabelled).
    Uses the official train/valid/test split, which is time-ordered (out-of-time protocol)."""
    lambda_decay = LAMBDA_DECAY if lambda_decay is None else lambda_decay   # noqa: F821
    d = np.load(path or _find("dgraphfin.npz"))
    X = StandardScaler().fit_transform(d["x"].astype(np.float32)).astype(np.float32)
    y_raw = d["y"].astype(np.int64)
    y = np.where(y_raw <= 1, y_raw, -1).astype(np.float32)          # background -> -1 (unlabelled)
    ei = d["edge_index"].astype(np.int64)
    ei = ei.T if ei.shape[0] != 2 else ei
    edge_index = torch.tensor(np.concatenate([ei, ei[::-1]], axis=1), dtype=torch.long)
    # DGraph-Fin time-stamps edges, not nodes: weight each edge by its recency.
    ts = d["edge_timestamp"].astype(np.float64)
    tn = (ts - ts.min()) / (ts.max() - ts.min() + 1e-8)
    w = np.exp(-lambda_decay * (1.0 - tn))
    edge_decay = torch.tensor(np.concatenate([w, w]), dtype=torch.float).unsqueeze(1)
    n = X.shape[0]
    return GLIADataset("DGraph-Fin", torch.tensor(X), edge_index, torch.tensor(y),   # noqa: F821
                       _idx_to_mask(d["train_mask"], n), _idx_to_mask(d["valid_mask"], n),
                       _idx_to_mask(d["test_mask"], n), edge_decay=edge_decay,
                       feat_names=[f"dgf_feat_{i}" for i in range(X.shape[1])])


def load_tfinance(path=None, seed=None, train_frac=0.4, val_frac=0.2):
    """T-Finance from GADBench (file 'tfinance', a DGL graph). Needs `dgl` once to read the file;
    if dgl cannot be installed, convert it elsewhere with:
        g = dgl.load_graphs('tfinance')[0][0]
        np.savez('tfinance.npz', x=g.ndata['feature'].numpy(), y=g.ndata['label'].numpy(),
                 src=g.edges()[0].numpy(), dst=g.edges()[1].numpy())
    and attach tfinance.npz instead. No timestamps: random stratified split (as for YelpChi)."""
    seed = SEED if seed is None else seed   # noqa: F821
    try:
        d = np.load(path or _find("tfinance.npz"))
        x, y, src, dst = d["x"], d["y"], d["src"], d["dst"]
    except FileNotFoundError:
        import dgl
        g = dgl.load_graphs(path or _find("tfinance"))[0][0]
        x, y = g.ndata["feature"].numpy(), g.ndata["label"].numpy()
        src, dst = (t.numpy() for t in g.edges())
    if y.ndim == 2:                       # some releases store one-hot labels
        y = y.argmax(1)
    X = StandardScaler().fit_transform(x.astype(np.float32)).astype(np.float32)
    y = y.astype(np.float32); n = X.shape[0]
    edge_index = torch.tensor(np.stack([src, dst]).astype(np.int64))
    idx = np.arange(n)
    tr, tmp = train_test_split(idx, train_size=train_frac, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, train_size=val_frac / (1 - train_frac), stratify=y[tmp], random_state=seed)
    print(f"  T-Finance: {n:,} nodes, {edge_index.shape[1]:,} edges, {y.mean()*100:.2f}% fraud")
    return GLIADataset("T-Finance", torch.tensor(X), edge_index, torch.tensor(y),   # noqa: F821
                       _idx_to_mask(tr, n), _idx_to_mask(va, n), _idx_to_mask(te, n),
                       edge_decay=torch.ones(edge_index.shape[1], 1),
                       feat_names=[f"tf_feat_{i}" for i in range(X.shape[1])])
