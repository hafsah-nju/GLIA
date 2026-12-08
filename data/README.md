# Data (not included)

The datasets are not redistributed here because of their licences. Download them from:

| Dataset | Source | Files needed |
|---|---|---|
| IEEE-CIS | https://www.kaggle.com/c/ieee-fraud-detection (accept the competition rules) | `train_transaction.csv`, `train_identity.csv` |
| Elliptic | https://www.kaggle.com/datasets/ellipticco/elliptic-data-set | `elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv` |
| YelpChi | https://github.com/safe-graph/DGFraud (`dataset/YelpChi.zip`) | `YelpChi.mat` (downloaded automatically by the notebooks) |

On Kaggle, attach the competition/dataset as notebook input; every loader searches `/kaggle/input` automatically.
Locally, place the files anywhere under this folder and set the path at the top of the notebook.
