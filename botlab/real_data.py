"""
botlab.real_data  --  loader for the real Cresci-2015 ("The Fake Project") dataset.

Raw files   : data/raw/cresci-2015/<GROUP>/{users,followers,friends,tweets}.csv
Processed   : data/processed/cresci2015/   (written by `python -m botlab.real_data`)

Node numbering: 0 .. n_labelled-1 are the labelled accounts (rows of `accounts`);
higher numbers are outside accounts. Outside accounts are unlabelled context only and
must never be scored or counted in any metric.

Follow links carry no dates in this dataset. The only real timestamps are account
creation and tweet times.

Research use only; see the disclaimer in the archive's READ.ME.
"""
from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "cresci-2015"
PROCESSED = ROOT / "data" / "processed" / "cresci2015"

# group -> label (1 = fake, 0 = human)
GROUPS = {"TFP": 0, "E13": 0, "FSF": 1, "INT": 1, "TWT": 1}
DATE_FORMAT = "%a %b %d %H:%M:%S %z %Y"
TEXTS_PER_ACCOUNT = 20            # most recent tweets kept for the text baseline

# Counts measured on the raw files, used to verify the processed copy.
EXPECTED_ACCOUNTS = {"TFP": 469, "E13": 1481, "FSF": 1169, "INT": 1337, "TWT": 845}
EXPECTED_TWEETS = {"TFP": 563693, "E13": 2068037, "FSF": 22910, "INT": 58925, "TWT": 114192}
EXPECTED_INTERNAL_EDGES = 7108


@dataclass
class RealData:
    accounts: pd.DataFrame        # id, group, label, created_at (unix s), profile counts
    edges: np.ndarray             # (m, 2) int32, source follows target
    node_ids: np.ndarray          # node number -> original account id
    tweet_times: np.ndarray       # unix seconds, sorted within each account
    tweet_ptr: np.ndarray         # account i owns tweet_times[tweet_ptr[i]:tweet_ptr[i + 1]]
    texts: list                   # list of recent tweets for each labelled account

    @property
    def n_labelled(self) -> int:
        return len(self.accounts)

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def y(self) -> np.ndarray:
        return self.accounts["label"].to_numpy()

    def times(self, i: int) -> np.ndarray:
        return self.tweet_times[self.tweet_ptr[i]:self.tweet_ptr[i + 1]]

    def internal_edges(self) -> np.ndarray:
        """Links whose two ends are both labelled accounts."""
        return self.edges[(self.edges < self.n_labelled).all(axis=1)]


def _unix(dates: pd.Series) -> np.ndarray:
    parsed = pd.to_datetime(dates, format=DATE_FORMAT, utc=True)      # raises on a bad date
    return parsed.dt.as_unit("s").astype("int64").to_numpy()


def _read_group(raw: str, group: str):
    folder = Path(raw) / group
    opts = dict(encoding="utf-8", encoding_errors="replace")

    counts = ["statuses_count", "followers_count", "friends_count", "favourites_count", "listed_count"]
    acc = pd.read_csv(folder / "users.csv", usecols=["id", "created_at", *counts], **opts)
    acc["created_at"] = _unix(acc["created_at"])
    acc.insert(1, "group", group)
    acc.insert(2, "label", GROUPS[group])

    edges = pd.concat([pd.read_csv(folder / f"{f}.csv", usecols=["source_id", "target_id"], dtype="int64")
                       for f in ("followers", "friends")])

    tw = pd.read_csv(folder / "tweets.csv", usecols=["user_id", "created_at", "text"],
                     dtype={"user_id": "int64", "created_at": str, "text": str}, **opts)
    tw["t"] = _unix(tw.pop("created_at"))
    tw = tw.sort_values(["user_id", "t"], kind="stable")
    recent = tw.groupby("user_id").tail(TEXTS_PER_ACCOUNT)[["user_id", "text"]].dropna()
    return acc, edges.to_numpy(), tw["user_id"].to_numpy(), tw["t"].to_numpy(), recent


def build(raw: Path = RAW, out: Path = PROCESSED) -> None:
    """Read the raw CSV files and write the compact processed copy."""
    missing = [g for g in GROUPS if not (raw / g / "users.csv").exists()]
    if missing:
        raise FileNotFoundError(f"Raw Cresci-2015 files not found for {missing} in {raw}")
    with ProcessPoolExecutor(len(GROUPS), mp_context=multiprocessing.get_context("spawn")) as pool:
        parts = list(pool.map(_read_group, [str(raw)] * len(GROUPS), GROUPS))

    acc = pd.concat([p[0] for p in parts], ignore_index=True)
    if acc["id"].duplicated().any():
        raise ValueError("The same account appears in more than one group")
    n = len(acc)

    # labelled accounts first, then every outside account
    links = np.concatenate([p[1] for p in parts])
    outside = np.setdiff1d(links, acc["id"].to_numpy())
    node_ids = np.concatenate([acc["id"].to_numpy(), outside])
    index = pd.Index(node_ids)
    src, dst = index.get_indexer(links[:, 0]), index.get_indexer(links[:, 1])
    keep = src != dst                                                 # no self-follows
    code = np.unique(src[keep].astype("int64") * len(node_ids) + dst[keep])
    edges = np.column_stack(np.divmod(code, len(node_ids))).astype("int32")

    owner = index.get_indexer(np.concatenate([p[2] for p in parts]))
    if ((owner < 0) | (owner >= n)).any():
        raise ValueError("Some tweets belong to an unknown account")
    times = np.concatenate([p[3] for p in parts])
    order = np.lexsort((times, owner))
    ptr = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=n))])

    texts = pd.concat([p[4] for p in parts], ignore_index=True)
    texts["account"] = index.get_indexer(texts.pop("user_id"))

    out.mkdir(parents=True, exist_ok=True)
    acc.to_parquet(out / "accounts.parquet", index=False)
    texts.to_parquet(out / "texts.parquet", index=False)
    np.savez_compressed(out / "graph.npz", edges=edges, node_ids=node_ids)
    np.savez_compressed(out / "tweet_times.npz", times=times[order], ptr=ptr)


def load(path: Path = PROCESSED) -> RealData:
    """Load the processed copy (create it first with `python -m botlab.real_data`)."""
    if not (path / "graph.npz").exists():
        raise FileNotFoundError(f"No processed data in {path}. Run: python -m botlab.real_data")
    acc = pd.read_parquet(path / "accounts.parquet")
    tx = pd.read_parquet(path / "texts.parquet")
    texts = [[] for _ in range(len(acc))]
    for i, t in zip(tx["account"], tx["text"]):
        texts[i].append(t)
    with np.load(path / "graph.npz") as g, np.load(path / "tweet_times.npz") as t:
        return RealData(acc, g["edges"], g["node_ids"], t["times"], t["ptr"], texts)


def verify(d: RealData) -> None:
    """Raise if the processed copy does not match the counts measured on the raw files."""
    def check(name, got, want):
        if got != want:
            raise ValueError(f"{name}: got {got}, expected {want}")

    group = d.accounts["group"]
    check("accounts per group", group.value_counts().to_dict(), EXPECTED_ACCOUNTS)
    check("tweets per group", pd.Series(np.diff(d.tweet_ptr)).groupby(group).sum().to_dict(), EXPECTED_TWEETS)
    check("links between labelled accounts", len(d.internal_edges()), EXPECTED_INTERNAL_EDGES)
    check("links without a labelled end", int((d.edges >= d.n_labelled).all(axis=1).sum()), 0)
    check("labelled accounts without any link",
          d.n_labelled - int((np.unique(d.edges) < d.n_labelled).sum()), 0)


if __name__ == "__main__":
    t0 = time.perf_counter()
    build()
    t1 = time.perf_counter()
    data = load()
    t2 = time.perf_counter()
    verify(data)
    print(f"accounts {data.n_labelled:,} ({int(data.y.sum()):,} fake) | outside accounts "
          f"{data.n_nodes - data.n_labelled:,} | links {len(data.edges):,} | tweets {len(data.tweet_times):,}")
    print(f"build {t1 - t0:.1f}s | load {t2 - t1:.1f}s | all counts verified")
