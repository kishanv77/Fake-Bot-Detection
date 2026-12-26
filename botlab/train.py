"""
botlab.train  --  train and evaluate all detectors on the real Cresci-2015 data.

    python -m botlab.train                 # everything, results in data/models/
    python -m botlab.train --checks        # the two extra checks below (needs the run above first)

Tests
  standard      60 / 20 / 20 random split. Test fakes come from batches seen in training.
  unseen_<S>    seller S is removed from training AND validation; the test set is every fake
                from S plus the same held-out humans. This is the headline result.

Rules fixed before looking at any test result
  * GNN checkpoint = lowest validation loss; training stops after 30 epochs without improvement.
  * Threshold = best balanced accuracy on the validation accounts.
  * 95% ranges = 1000 bootstrap resamples of the test accounts (one training run each, so they
    do not include variation between training runs).

Extra checks (--checks)
  shortcut      both GNNs retrained on follow lists only, without any follower link, because the
                follower file of one human group is faulty. Saved in data/models/follow_only/.
  small batch   only 10 accounts of the unseen seller are left in the data, then graph and
                features are rebuilt and the models that never trained on that seller are applied.
                10 separate draws per seller. Saved in data/models/small_batch*.csv.

Features and the graph use all accounts WITHOUT labels, so an unseen seller's accounts are
visible as unlabelled accounts. The tests do not measure spotting a lone fake.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from .core import GAT, MODEL_ORDER, SAGE, DetectorBank, _gnn_inputs, build_real_graph
from .real_data import ROOT, RealData, load

OUT = ROOT / "data" / "models"
SPAWN = multiprocessing.get_context("spawn")          # forking after torch has started threads can hang on Linux
SELLERS = ["FSF", "INT", "TWT"]
SPLITS = ["standard"] + [f"unseen_{s}" for s in SELLERS]
GNNS = {"GraphSAGE": SAGE, "GAT": GAT}
CLASSICAL = [m for m in MODEL_ORDER if m not in GNNS]
PARTS = {"classical": CLASSICAL, "GraphSAGE": ["GraphSAGE"], "GAT": ["GAT"]}
METRICS = ["Balanced_accuracy", "Recall", "False_alarm_rate", "Precision", "F1", "PR_AUC", "ROC_AUC"]


def make_split(gd, name: str, seed: int = 0):
    """Return (train, validation, test) account numbers. Every split shares the same human parts."""
    idx = np.arange(len(gd.y))
    tr, rest = train_test_split(idx, test_size=0.4, stratify=gd.source, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=gd.source[rest], random_state=seed)
    if name == "standard":
        return tr, va, te
    seller = name.removeprefix("unseen_")
    if seller not in SELLERS:
        raise ValueError(f"Unknown split {name}")
    known = lambda a: a[gd.source[a] != seller]
    test = np.concatenate([te[gd.y[te] == 0], np.flatnonzero(gd.source == seller)])
    return known(tr), known(va), test


def best_threshold(y, s) -> float:
    """Threshold with the best balanced accuracy; the middle of the range when several tie."""
    u = np.unique(s)
    cuts = np.r_[u[0] - 1e-9, (u[1:] + u[:-1]) / 2, u[-1] + 1e-9]
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    recall = 1 - np.searchsorted(pos, cuts) / len(pos)
    correct_neg = np.searchsorted(neg, cuts) / len(neg)
    score = recall + correct_neg
    best = np.flatnonzero(score >= score.max() - 1e-12)
    return float(cuts[best[len(best) // 2]])


class RealBank(DetectorBank):
    """DetectorBank with a given split, saved spectral scores and the fixed rules above."""

    def __init__(self, gd, split, models, spectral, epochs=200, patience=30):
        self.cols, self.models_wanted = list(gd.feats.columns), list(models)
        self.epochs, self.patience, self.spectral = epochs, patience, spectral
        self.tr, self.va, self.te = split
        self.epochs_run = {}
        self.fit(gd)
        self.thr = {m: best_threshold(gd.y[self.va], s[self.va]) for m, s in self.base_scores.items()}

    def _spectral(self, gd):
        return self.spectral                                  # uses no labels, so shared by all splits

    def _train_gnn(self, cls, gd, X):
        x, links = _gnn_inputs(gd, X)
        y = torch.tensor(gd.y, dtype=torch.float32)
        tr, va = torch.tensor(self.tr), torch.tensor(self.va)
        torch.manual_seed(0)
        model = cls(x.shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        pw = (y[tr] == 0).sum() / (y[tr] == 1).sum()
        loss_on = lambda out, i: F.binary_cross_entropy_with_logits(out[i], y[i], pos_weight=pw)
        best, state, best_ep = float("inf"), None, 0
        for ep in range(1, self.epochs + 1):
            model.train(); opt.zero_grad()
            loss_on(model(x, links), tr).backward(); opt.step()
            if ep % 5 == 0:
                model.eval()
                with torch.no_grad():
                    v = loss_on(model(x, links), va).item()
                if v < best - 1e-5:
                    best, best_ep = v, ep
                    state = {k: t.clone() for k, t in model.state_dict().items()}
                elif ep - best_ep >= self.patience:
                    break
        model.load_state_dict(state); model.eval()
        self.epochs_run[cls.__name__] = dict(best=best_ep, stopped=ep, val_loss=best)
        return model


# ---------------------------------------------------------------- saving / loading

def save_bank(bank: RealBank, path: Path) -> None:
    fitted = {k: (v.state_dict() if k in GNNS else v) for k, v in bank.fitted.items()}
    joblib.dump(dict(cols=bank.cols, models=bank.models_wanted, scaler=bank.scaler, fitted=fitted, thr=bank.thr,
                     tfidf=getattr(bank, "tfidf", None), split=(bank.tr, bank.va, bank.te),
                     epochs=bank.epochs_run, spectral=bank.spectral), path, compress=3)


def load_bank(split: str = "standard", path: Path = OUT, gnn_path: Path | None = None) -> RealBank:
    """All trained detectors of one split, ready for score_all() / predict().

    `gnn_path` takes the GNNs from another folder, e.g. OUT / "follow_only".
    """
    b = RealBank.__new__(RealBank)
    b.fitted, b.thr, b.epochs_run, b.models_wanted = {}, {}, {}, []
    for part in PARTS:
        folder = gnn_path if gnn_path and part in GNNS else path
        d = joblib.load(folder / f"{split}__{part}.joblib")   # only load files you created yourself
        b.cols, b.scaler, b.spectral = d["cols"], d["scaler"], d["spectral"]
        b.tr, b.va, b.te = d["split"]
        b.models_wanted += d["models"]
        b.thr.update(d["thr"]); b.epochs_run.update(d["epochs"])
        if d["tfidf"] is not None:
            b.tfidf = d["tfidf"]
        for k, v in d["fitted"].items():
            if k in GNNS:
                width = v["l1.weight"].shape[1] // 2 if k == "GraphSAGE" else v["g1.W.weight"].shape[1]
                model = GNNS[k](width)
                model.load_state_dict(v); model.eval()
                v = model
            b.fitted[k] = v
    return b


# ---------------------------------------------------------------- evaluation

def metrics(y, s, thr) -> dict:
    p = s >= thr
    recall, false_alarm = p[y == 1].mean(), p[y == 0].mean()
    return dict(Balanced_accuracy=(recall + 1 - false_alarm) / 2, Recall=recall, False_alarm_rate=false_alarm,
                Precision=precision_score(y, p, zero_division=0), F1=f1_score(y, p, zero_division=0),
                PR_AUC=average_precision_score(y, s), ROC_AUC=roc_auc_score(y, s))


def metrics_with_range(y, s, thr, n_boot=1000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot = []
    for _ in range(n_boot):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        boot.append(list(metrics(y[i], s[i], thr).values()))
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    out = metrics(y, s, thr)
    for k, a, b in zip(METRICS, low, high):
        out[f"{k}_low"], out[f"{k}_high"] = a, b
    return out


# ---------------------------------------------------------------- jobs

_gd = _spec = None


def _init(out: str, threads: int) -> None:
    global _gd, _spec
    torch.set_num_threads(threads)
    _gd, _spec = joblib.load(Path(out) / "graph.joblib")


def _job(split: str, part: str, out: str, epochs: int):
    t = time.perf_counter()
    bank = RealBank(_gd, make_split(_gd, split), PARTS[part], _spec, epochs=epochs)
    seconds = time.perf_counter() - t
    save_bank(bank, Path(out) / f"{split}__{part}.joblib")
    te, rows = bank.te, []
    for m, s in bank.base_scores.items():
        row = dict(Split=split, Model=m, **metrics_with_range(_gd.y[te], s[te], bank.thr[m]))
        for g in np.unique(_gd.source[te]):                   # share flagged as fake in each group
            row[f"Flagged_{g}"] = float((s[te][_gd.source[te] == g] >= bank.thr[m]).mean())
        rows.append(row)
    return split, part, seconds, bank.epochs_run, rows, bank.base_scores


def prepare(out: Path) -> None:
    """Build the graph once; also the spectral scores, which use no labels."""
    out.mkdir(parents=True, exist_ok=True)
    gd = build_real_graph()
    spectral = DetectorBank.__new__(DetectorBank)._spectral(gd)
    joblib.dump((gd, spectral), out / "graph.joblib", compress=3)


def run(out: Path = OUT, splits=SPLITS, epochs: int = 200, gat_jobs: int = 1, other_jobs: int = 1,
        parts=tuple(PARTS), ready: bool = False) -> pd.DataFrame:
    # one GAT at a time: two of them nearly exhausted 24 GB of memory
    t0 = time.perf_counter()
    if not ready:
        prepare(out)
    print(f"graph ready {time.perf_counter() - t0:.0f}s", flush=True)
    rows, scores, log = [], {}, {}
    with ProcessPoolExecutor(gat_jobs, mp_context=SPAWN, initializer=_init, initargs=(str(out), 8)) as big, \
            ProcessPoolExecutor(other_jobs, mp_context=SPAWN, initializer=_init, initargs=(str(out), 4)) as small:
        jobs = [(big if part == "GAT" else small).submit(_job, s, part, str(out), epochs)
                for part in ("GraphSAGE", "classical", "GAT") if part in parts for s in splits]
        for j in as_completed(jobs):
            split, part, seconds, ep, r, sc = j.result()
            rows += r
            log[f"{split}/{part}"] = dict(seconds=round(seconds, 1), **ep)
            scores.update({f"{split}|{m}": s for m, s in sc.items()})
            print(f"done {split}/{part} {seconds:.0f}s {ep or ''}", flush=True)
    res = pd.DataFrame(rows)
    res["Model"] = pd.Categorical(res["Model"], MODEL_ORDER, ordered=True)
    res["Split"] = pd.Categorical(res["Split"], SPLITS, ordered=True)
    res = res.sort_values(["Split", "Model"]).reset_index(drop=True)
    res.to_csv(out / "results.csv", index=False)
    pd.DataFrame(scores).to_parquet(out / "scores.parquet")
    (out / "training_log.json").write_text(json.dumps(log, indent=2))
    print(f"total {time.perf_counter() - t0:.0f}s", flush=True)
    return res


# ---------------------------------------------------------------- extra checks

BATCH, DRAWS = 10, 10


def follow_lists_only(d: RealData) -> RealData:
    """Keep only links that start at a labelled account (all of them appear in a follow list)."""
    return replace(d, edges=d.edges[d.edges[:, 0] < d.n_labelled])


def subset(d: RealData, keep: np.ndarray) -> RealData:
    """The same data as if the other labelled accounts did not exist. `keep` must be sorted."""
    n = d.n_labelled
    new = np.full(d.n_nodes, -1)
    new[keep] = np.arange(len(keep))
    new[n:] = np.arange(d.n_nodes - n) + len(keep)
    e = new[d.edges]
    return RealData(d.accounts.iloc[keep].reset_index(drop=True), e[(e >= 0).all(axis=1)].astype("int32"),
                    np.r_[d.node_ids[keep], d.node_ids[n:]], np.concatenate([d.times(i) for i in keep]),
                    np.r_[0, np.cumsum(np.diff(d.tweet_ptr)[keep])], [d.texts[i] for i in keep])


_data, _banks = None, {}


def _init_small(out: str, threads: int) -> None:
    global _data
    torch.set_num_threads(threads)
    _data = follow_lists_only(load())


def _small_job(seller: str, draw: int, out: str, size: int | None = BATCH) -> pd.DataFrame:
    """Flag decisions for one draw. size=None keeps the whole batch (used as a self-check)."""
    split = f"unseen_{seller}"
    if split not in _banks:
        _banks[split] = load_bank(split, Path(out), Path(out) / "follow_only")
    bank, source = _banks[split], _data.accounts["group"].to_numpy()
    batch = np.flatnonzero(source == seller)
    if size is not None:                                      # draws never share an account
        batch = np.random.default_rng(0).permutation(batch)[draw * size:(draw + 1) * size]
    keep = np.sort(np.r_[np.flatnonzero(source != seller), batch])
    gd = build_real_graph(subset(_data, keep))
    bank.spectral = DetectorBank._spectral(bank, gd)
    humans = bank.te[_data.y[bank.te] == 0]
    rows = np.searchsorted(keep, np.r_[batch, humans])
    return pd.concat([pd.DataFrame(dict(Seller=seller, Draw=draw, Model=m, Account=keep[rows], Label=gd.y[rows],
                                        Score=s[rows], Flagged=(s[rows] >= bank.thr[m]).astype(int)))
                      for m, s in bank.score_all(gd).items()], ignore_index=True)


def summarise_small(raw: pd.DataFrame, n_boot=1000) -> pd.DataFrame:
    """Per seller and model; 95% ranges resample whole draws, as accounts in a draw are related."""
    rng, rows = np.random.default_rng(0), []
    for (seller, m), g in raw.groupby(["Seller", "Model"], sort=False):
        rec = g[g.Label == 1].groupby("Draw").Flagged.mean().to_numpy()
        far = g[g.Label == 0].groupby("Draw").Flagged.mean().to_numpy()
        i = rng.integers(0, len(rec), (n_boot, len(rec)))
        ba = (rec + 1 - far) / 2
        lo, hi = np.percentile(rec[i].mean(1), [2.5, 97.5])
        blo, bhi = np.percentile(ba[i].mean(1), [2.5, 97.5])
        rows.append(dict(Seller=seller, Model=m, Recall=rec.mean(), Recall_low=lo, Recall_high=hi, Recall_worst_draw=rec.min(),
                         False_alarm_rate=far.mean(), Balanced_accuracy=ba.mean(), Balanced_accuracy_low=blo,
                         Balanced_accuracy_high=bhi,
                         ROC_AUC=np.mean([roc_auc_score(h.Label, h.Score) for _, h in g.groupby("Draw")])))
    return pd.DataFrame(rows)


def run_shortcut(out: Path = OUT, splits=SPLITS, epochs: int = 200) -> pd.DataFrame:
    folder = out / "follow_only"
    folder.mkdir(parents=True, exist_ok=True)
    old, spectral = joblib.load(out / "graph.joblib")
    gd = build_real_graph(follow_lists_only(load()))
    if not gd.feats.equals(old.feats):
        raise ValueError("Removing follower links changed the features; they should not depend on them")
    joblib.dump((gd, spectral), folder / "graph.joblib", compress=3)
    return run(folder, splits, epochs, parts=("GraphSAGE", "GAT"), ready=True)


def run_small_batch(out: Path = OUT, draws: int = DRAWS, workers: int = 3) -> pd.DataFrame:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, mp_context=SPAWN, initializer=_init_small, initargs=(str(out), 4)) as pool:
        jobs = [pool.submit(_small_job, s, i, str(out)) for s in SELLERS for i in range(draws)]
        raw = pd.concat([j.result() for j in jobs], ignore_index=True)
    raw.to_csv(out / "small_batch_raw.csv", index=False)
    res = summarise_small(raw)
    res.to_csv(out / "small_batch.csv", index=False)
    print(f"small batch {time.perf_counter() - t0:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train and evaluate on the real data")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--checks", action="store_true", help="run the shortcut and small-batch checks")
    a = ap.parse_args()
    if a.checks:
        table = run_shortcut(a.out, a.splits, a.epochs)
        print(run_small_batch(a.out).round(3).to_string(index=False))
    else:
        table = run(a.out, a.splits, a.epochs)
    show = ["Split", "Model", *METRICS, *[c for c in table if c.startswith("Flagged_")]]
    print(table[show].round(3).to_string(index=False))
