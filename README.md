# Fake Account & Bot Network Detection via Graph Structure

REVA University Research Activity 2. Detects fake accounts from **who follows whom and when**, without reading posts.
Eight detectors are compared, including a separate text-only baseline.

The app has two modes:

- **Real data** (opens first once set up): 5,301 labelled Twitter accounts from the Cresci-2015 research dataset.
- **Synthetic**: a generated network with planted bot groups, used to test how detectors cope when bots change behaviour.

## Run the app
Needs Python 3.12 or newer. In a terminal:
```
git clone https://github.com/kishanv77/Fake-Bot-Detection.git
cd Fake-Bot-Detection
python -m venv .venv
.venv\Scripts\activate             # Windows
source .venv/bin/activate          # macOS / Linux
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Use only the `activate` line for your system. On Windows, if PowerShell blocks it, use Command Prompt instead.
A fresh copy opens in **Synthetic** mode, which works straight away.

## Set up the real data
The dataset and trained models are not in this repository, because they contain real people's account IDs and tweets.
Build them once on your own computer:
```
python -m botlab.setup_data
```
It downloads Cresci-2015 (232 MB) from the [Bot Repository](https://botometer.osome.iu.edu/bot-repository/datasets.html),
checks it, converts it, and trains and tests the models. Training took about 35 minutes on a 16-thread laptop with
24 GB of memory; it has not been tried with less memory. Allow 2 GB of disk space. If it is interrupted, run it again:
finished steps are skipped.

To run a single step: `python -m botlab.real_data`, `python -m botlab.train`, `python -m botlab.train --checks`.

**Privacy:** the dataset describes real people. `data/` is ignored by git; keep it that way. `data/processed/` and
`data/models/` also contain account IDs or tweet text. The app shows accounts by number only.

## Results on real data
**Unseen-seller test.** The fake accounts were bought from three sellers. One seller is removed from training and
validation, and the test measures how many of that seller's accounts are caught.

| Detector | FSF | INT | TWT | Humans wrongly flagged (highest) |
|---|---|---|---|---|
| **GAT (main model)** | 100% | 99.4% | 98.0% | 0% |
| Random Forest | 100% | 99.0% | 96.1% | 0.3% |
| GraphSAGE | 100% | 99.4% | 77.4% | 0% |
| Text only | 100% | 99.3% | 57.3% | 4.6% |
| Logistic Regression | 99.2% | 99.0% | 18.3% | 1.0% |

**Small-batch test.** The same, but only 10 of the seller's accounts are present (10 draws per seller).

| Detector | FSF | INT | TWT | Humans wrongly flagged (highest) |
|---|---|---|---|---|
| **GAT (main model)** | 100% | 100% | 95% | 0% |
| GraphSAGE | 100% | 100% | 99% | 0% |
| Random Forest | 100% | 0% | 51% | 0.3% |
| Text only | 100% | 100% | 58% | 4.6% |
| Logistic Regression | 100% | 13% | 61% | 1.0% |

The app shows all eight detectors, 95% ranges and the easier random-split test.

## Limitations
- **Old data:** collected up to 2013. The results do not show that today's bots would be caught.
- **Bulk-bought fakes:** accounts from one seller follow the same targets. A fake acting alone is untested.
- **Unseen sellers are still in the network:** their accounts are present without labels, so the group pattern is visible.
- **The same human groups:** test humans come from the two groups used in training. Other people may be flagged more often.
- **Limited sample:** 0 false alarms among 390 humans is still consistent with a true rate of up to about 1%.
- **One training run per test:** the 95% ranges do not include variation between runs.
- **Faulty follower file:** in the E13 human group, the follower list appears to include accounts the user follows.
  Follower data is therefore left out of the real-data features and the main GNNs.
- **Synthetic mode** illustrates the method; its scores are not real-world accuracy.

## Files
- `app.py`: Streamlit app, both modes
- `botlab/core.py`: synthetic network, features for both modes, 8 detectors, robustness, ablation, leakage report
- `botlab/real_data.py`: loads Cresci-2015 and checks its counts
- `botlab/setup_data.py`: one-command download, conversion and training
- `botlab/train.py`: real-data training, tests, saved models
- `requirements.txt`: tested package versions
- `docs/make_pdf.py`: builds the viva guide PDF (needs `pip install reportlab`)
- Quick check without the app: `python -W ignore -m botlab.core`

## Mapping to the proposal
| Proposal item | Where |
|---|---|
| Synthetic NetworkX graph, planted bot clusters, simulated timestamps | `build_graph` |
| Real dataset (Cresci) | `real_data.py`, `build_real_graph` |
| Structural + temporal features (Sec. 6) | `compute_features`, `build_real_graph` |
| LogReg, RF, spectral / community-outlier anomaly detection, GraphSAGE, GAT | `DetectorBank` |
| Separate content-based baseline | "Content baseline (text only)" |
| Robustness: camouflage, sparse groups, reduced sync, timing, AI text | `SCENARIOS`, synthetic tab 5 |
| Robustness: unseen sellers, small batches | `train.py`, real-data tab 5 |
| Metrics: P, R, F1, PR-AUC, ROC-AUC, ΔF1, group-level, inference time | `evaluate`, `robustness`, `timing`, `train.py` |
| Feature ablation | `ablation`, tab 6 |

TwiBot-20 and TwiBot-22 are not included; both need the authors' permission.

## Dataset citation
Released by IIT-CNR for **research purposes only**.

- S. Cresci, R. Di Pietro, M. Petrocchi, A. Spognardi, M. Tesconi. "Fame for sale: efficient detection of fake Twitter
  followers." *Decision Support Systems*, 2015. [arXiv:1509.04098](https://arxiv.org/abs/1509.04098)
- S. Cresci, R. Di Pietro, M. Petrocchi, A. Spognardi, M. Tesconi. "The paradigm-shift of social spambots: Evidence,
  theories, and tools for the arms race." *WWW '17 Companion*, 963-972, 2017.
