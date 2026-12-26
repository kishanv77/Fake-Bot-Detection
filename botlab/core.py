"""
botlab.core  --  working prototype of the research proposal
"Fake Account and Bot Network Detection via Graph Structure".

Pipeline (mirrors Figure 1 / Section 5 of the proposal):
  1. Data preparation   -> synthetic NetworkX graph with planted bot clusters + simulated timestamps
  2. Feature engineering-> structural + temporal features (Section 6)
  3. Models             -> LogReg, RandomForest, classical anomaly detectors, GraphSAGE, GAT,
                           and a SEPARATE text-only content baseline
  4. Robustness testing -> controlled changes in bot behaviour (camouflage, sparse groups, ...)
  5. Evaluation         -> Precision / Recall / F1 / PR-AUC / ROC-AUC / dF1 / group-level / time
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace, asdict

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import SpectralClustering
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------------------
# 0. Configuration
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Params:
    n_genuine: int = 450
    n_bots: int = 90
    group_size: int = 15          # bots are planted in coordinated groups of this size
    camouflage: float = 0.0       # 0..1  bots befriend genuine users / look normal
    group_density: float = 0.35   # 0..1  edge probability inside a bot group (sparse = low)
    sync_spread: float = 3.0      # std-dev (days) of account-creation dates inside a group
    timing_noise: float = 0.15    # 0 = clock-like cadence ... 1+ = random human-like timing
    llm_text: bool = False        # bots post LLM-style text that imitates genuine users
    seed: int = 7


SCENARIOS = {
    "Baseline (no change)": {},
    "Bots befriend genuine users (camouflage)": {"camouflage": 0.85},
    "Sparse bot groups": {"group_density": 0.06},
    "Reduced synchronization": {"sync_spread": 250.0},
    "Changed activity timing": {"timing_noise": 1.3},
    "AI-generated text (LLM bots)": {"llm_text": True},
}

FEATURE_GROUPS = {
    "Connectivity": ["in_degree", "out_degree", "follow_ratio"],
    "Local structure": ["clustering", "triangles", "avg_neighbor_degree"],
    "Relationship": ["reciprocity"],
    "Community": ["community_density", "community_conductance"],
    "Importance": ["pagerank", "betweenness", "k_core"],
    "Temporal": ["creation_similarity", "burst_rate", "interaction_synchrony",
                 "activity_entropy", "growth_rate"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
STRUCTURAL = [f for k, g in FEATURE_GROUPS.items() if k != "Temporal" for f in g]
TEMPORAL = FEATURE_GROUPS["Temporal"]

FEATURE_HELP = {
    "in_degree": "followers (incoming links)",
    "out_degree": "accounts followed (outgoing links)",
    "follow_ratio": "in-degree / out-degree",
    "clustering": "how connected the account's neighbours are to each other",
    "triangles": "closed triads around the account",
    "avg_neighbor_degree": "average degree of its neighbours",
    "reciprocity": "share of its follows that are followed back",
    "community_density": "edge density inside its Louvain community",
    "community_conductance": "external / total links of its community",
    "pagerank": "influence in the network",
    "betweenness": "bridge position in the network",
    "k_core": "k-core number (how deep in the dense core)",
    "creation_similarity": "closeness of creation dates with neighbours (batch creation)",
    "burst_rate": "share of its activity packed into its busiest day",
    "interaction_synchrony": "overlap of active weeks with linked accounts",
    "activity_entropy": "entropy of gaps between events (low = machine-regular)",
    "growth_rate": "new connections per day since creation",
}

# --------------------------------------------------------------------------------------
# 1. Data preparation: synthetic social graph with planted bot clusters
# --------------------------------------------------------------------------------------

COMMON = "today just really love think good time people great new day want see make know way life work back first".split()
TOPICS = [
    "match goal team league coach score win season player fans".split(),
    "album concert song guitar band tour vinyl lyrics playlist stage".split(),
    "python code startup cloud launch bug release data model server".split(),
    "recipe dinner spicy bake coffee brunch flavor kitchen fresh tasty".split(),
    "flight beach hiking trip hotel passport sunset island museum road".split(),
    "election policy budget report minister court vote reform city news".split(),
]
SPAM = "free followers click link win giveaway promo discount subscribe dm cash offer deal now guaranteed".split()
N_COMM = len(TOPICS)


@dataclass
class GraphData:
    params: Params
    G: nx.DiGraph
    y: np.ndarray                 # 1 = bot, 0 = genuine
    group: np.ndarray             # planted group id (-1 = genuine)
    comm: np.ndarray              # true "interest" community of genuine users (bots: -1)
    creation: np.ndarray
    events: list
    texts: list
    feats: pd.DataFrame
    A: np.ndarray                 # undirected adjacency (dense)
    A_dir: np.ndarray             # directed adjacency (dense), A_dir[u, v] = u follows v
    # ---- only filled in for real data (see build_real_graph)
    feature_groups: dict = field(default_factory=lambda: FEATURE_GROUPS)
    source: np.ndarray | None = None      # which collection each account came from
    mp_edges: np.ndarray | None = None    # (2, m) undirected links used by the GNNs (default: A)
    ctx: np.ndarray | None = None         # features of unlabelled outside accounts (GNN context only)


def _event_times(rng, k, start, bot, period, noise, scale):
    """Simulate k event timestamps for one account."""
    if k == 0:
        return np.array([])
    if bot:
        gaps = period * np.exp(noise * 1.5 * rng.standard_normal(k))   # clock-like when noise ~ 0
    else:
        gaps = rng.exponential(scale, k)                                # bursty, human-like
    return np.minimum(start + np.cumsum(gaps), 1200.0)


def build_graph(p: Params) -> GraphData:
    rng = np.random.default_rng(p.seed)
    ng, nb = p.n_genuine, p.n_bots
    n = ng + nb
    n_groups = max(1, nb // p.group_size)

    y = np.r_[np.zeros(ng, int), np.ones(nb, int)]
    group = np.r_[-np.ones(ng, int), np.arange(nb) % n_groups]
    comm = np.r_[rng.integers(0, N_COMM, ng), -np.ones(nb, int)]
    pop = np.r_[rng.lognormal(0, 1.0, ng), np.ones(nb)]

    edges = set()

    # ---- genuine users: interest communities, preferential popularity, high reciprocity
    for u in range(ng):
        power = rng.random() < 0.10                       # genuine power users follow a lot
        k = int(np.clip(rng.lognormal(3.3 if power else 2.3, 0.5), 2, 70))
        same = np.where(comm[:ng] == comm[u])[0]
        other = np.where(comm[:ng] != comm[u])[0]
        for _ in range(k):
            pool = same if rng.random() < 0.8 else other
            w = pop[pool]
            v = int(rng.choice(pool, p=w / w.sum()))
            if v != u:
                edges.add((u, v))
                if rng.random() < 0.45:
                    edges.add((v, u))

    # ---- bots
    cam = p.camouflage
    gw = pop[:ng] / pop[:ng].sum()
    for b in range(ng, n):
        g = group[b]
        mates = [x for x in range(ng, n) if group[x] == g and x != b]
        for m in mates:                                   # coordinated group links
            if rng.random() < p.group_density:
                edges.add((b, m))
        stealth = rng.random() < 0.35                     # some bots already look like normal users
        k_out = int(np.clip(rng.lognormal(np.log(30 * (1 - 0.75 * cam) + 8) if not stealth else 2.4, 0.45), 3, 80))
        if cam > 0.4:                                     # mimic a normal community
            c = rng.integers(0, N_COMM)
            pool = np.where(comm[:ng] == c)[0]
            w = pop[pool] / pop[pool].sum()
        else:
            pool, w = np.arange(ng), gw
        for v in rng.choice(pool, size=min(k_out, len(pool)), replace=False, p=w):
            edges.add((b, int(v)))
            if rng.random() < 0.04 + 0.55 * cam + (0.25 if stealth else 0):          # genuine users follow back (attack edges)
                edges.add((int(v), b))

    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    out_lists = {u: [] for u in range(n)}
    for u, v in edges:
        out_lists[u].append(v)

    # ---- timestamps (days 0..1200)
    creation = np.empty(n)
    creation[:ng] = rng.uniform(0, 1000, ng)
    cohort = rng.random(ng) < 0.12                    # genuine signup waves (campaigns, launches)
    cdates = rng.uniform(100, 900, 4)
    creation[:ng][cohort] = cdates[rng.integers(0, 4, cohort.sum())] + 4 * rng.standard_normal(cohort.sum())
    creation[:ng] = np.clip(creation[:ng], 0, None)
    centers = rng.uniform(300, 950, n_groups)
    periods = rng.uniform(0.6, 1.6, n_groups)
    for b in range(ng, n):
        creation[b] = max(0.0, centers[group[b]] + p.sync_spread * rng.standard_normal())
    events = []
    for u in range(n):
        outs = out_lists[u]
        rng.shuffle(outs)
        bot = y[u] == 1
        scale = rng.lognormal(np.log(3.0), 0.8)
        start = creation[u] + (rng.exponential(0.5) if bot else rng.exponential(5.0))
        ts = _event_times(rng, len(outs), start, bot,
                          periods[group[u]] if bot else 0, p.timing_noise, scale)
        for v, t in zip(outs, ts):
            G.add_edge(u, v, t=float(t))
        events.append(np.sort(ts))

    # ---- text (only used by the separate content baseline)
    texts = []
    for u in range(n):
        if y[u] == 0:
            words = [rng.choice(TOPICS[comm[u]]) if rng.random() < .5 else rng.choice(COMMON) for _ in range(12)]
        elif p.llm_text:                                   # LLM bot: imitates genuine writing
            t = rng.integers(0, N_COMM)
            words = [rng.choice(TOPICS[t]) if rng.random() < .5 else rng.choice(COMMON) for _ in range(12)]
        else:                                              # classic spam bot
            words = []
            for _ in range(12):
                r = rng.random()
                words.append(rng.choice(SPAM) if r < .4 else rng.choice(COMMON) if r < .7
                             else rng.choice(TOPICS[rng.integers(0, N_COMM)]))
        texts.append(" ".join(words))

    A_dir = nx.to_numpy_array(G, nodelist=range(n), weight=None)
    A = ((A_dir + A_dir.T) > 0).astype(float)
    gd = GraphData(p, G, y, group, comm, creation, events, texts, pd.DataFrame(), A, A_dir)
    gd.feats = compute_features(gd)
    return gd


# --------------------------------------------------------------------------------------
# 2. Feature engineering (Section 6)
# --------------------------------------------------------------------------------------

def _community_features(U: nx.Graph, seed: int):
    """Edge density and conductance of each node's Louvain community."""
    n = U.number_of_nodes()
    comms = nx.community.louvain_communities(U, seed=seed)
    dens, cond = np.zeros(n), np.zeros(n)
    for c in comms:
        c = set(c)
        s = len(c)
        internal = U.subgraph(c).number_of_edges()
        cut = sum(1 for u in c for v in U[u] if v not in c)
        d = internal / (s * (s - 1) / 2) if s > 1 else 0.0
        cd = cut / (2 * internal + cut) if (2 * internal + cut) > 0 else 1.0
        for u in c:
            dens[u], cond[u] = d, cd
    return dens, cond


def compute_features(gd: GraphData) -> pd.DataFrame:
    G = gd.G
    n = G.number_of_nodes()
    U = G.to_undirected()
    f = pd.DataFrame(index=range(n))

    f["in_degree"] = [G.in_degree(i) for i in range(n)]
    f["out_degree"] = [G.out_degree(i) for i in range(n)]
    f["follow_ratio"] = f.in_degree / (f.out_degree + 1)

    f["clustering"] = pd.Series(nx.clustering(U))
    f["triangles"] = pd.Series(nx.triangles(U))
    f["avg_neighbor_degree"] = pd.Series(nx.average_neighbor_degree(U))

    f["reciprocity"] = [len(set(G.successors(i)) & set(G.predecessors(i))) / max(1, G.out_degree(i))
                        for i in range(n)]

    f["community_density"], f["community_conductance"] = _community_features(U, gd.params.seed)

    f["pagerank"] = pd.Series(nx.pagerank(G))
    f["betweenness"] = pd.Series(nx.betweenness_centrality(U, k=min(120, n), seed=gd.params.seed))
    U2 = U.copy(); U2.remove_edges_from(nx.selfloop_edges(U2))
    f["k_core"] = pd.Series(nx.core_number(U2))

    # ---- temporal
    cr = gd.creation
    ev = gd.events
    weeks = [set(np.floor(e / 7).astype(int)) for e in ev]
    csim, sync = np.zeros(n), np.zeros(n)
    for i in range(n):
        nbrs = list(U[i])
        if nbrs:
            csim[i] = np.mean(np.exp(-np.abs(cr[nbrs] - cr[i]) / 14.0))
            wi = weeks[i]
            js = [len(wi & weeks[j]) / len(wi | weeks[j]) for j in nbrs if wi or weeks[j]]
            sync[i] = np.mean(js) if js else 0.0
    burst, ent, growth = np.zeros(n), np.zeros(n), np.zeros(n)
    bins = np.linspace(-3, 5, 11)
    for i in range(n):
        e = ev[i]
        if len(e) >= 1:
            days = np.floor(e).astype(int)
            burst[i] = np.bincount(days - days.min()).max() / len(e)
            span = max(e[-1] - cr[i], 1.0)
            growth[i] = U.degree(i) / span
        if len(e) >= 3:
            gaps = np.diff(e)
            h, _ = np.histogram(np.log(np.clip(gaps, 1e-3, None)), bins=bins)
            pr = h[h > 0] / h.sum()
            ent[i] = -(pr * np.log2(pr)).sum()
    f["creation_similarity"], f["burst_rate"], f["interaction_synchrony"] = csim, burst, sync
    f["activity_entropy"], f["growth_rate"] = ent, growth
    return f[FEATURES].astype(float)


# --------------------------------------------------------------------------------------
# 2b. Real data (Cresci-2015): graph + features
# --------------------------------------------------------------------------------------
# Labelled accounts rarely follow each other, so neighbourhood features are computed on a
# "shared-target" graph: each account is linked to the accounts whose follow lists are most
# similar to its own. Labels are never used here.
#
# Follower-based features (in_degree, follow_ratio, reciprocity, pagerank) and profile counts are
# deliberately left out. In the E13 human group the follower file appears to have the accounts a
# user FOLLOWS mixed in (84% of those checked have more mutual links than profile followers), so
# such features would identify the data collection rather than fake behaviour.

REAL_FEATURE_GROUPS = {
    "Connectivity": ["out_degree"],
    "Shared targets": ["shared_target_share", "target_popularity", "max_similarity", "topk_similarity"],
    "Local structure": ["clustering", "triangles", "avg_neighbor_degree"],
    "Community": ["community_density", "community_conductance"],
    "Importance": ["betweenness", "k_core"],
    "Temporal": FEATURE_GROUPS["Temporal"],
}
FEATURE_HELP.update({
    "shared_target_share": "share of the accounts it follows that another labelled account also follows",
    "target_popularity": "how many labelled accounts follow the same targets, on average",
    "max_similarity": "follow-list similarity to its closest match",
    "topk_similarity": "average follow-list similarity to its 10 closest matches",
})
KNN, MIN_SIM = 10, 0.05           # shared-target graph: closest matches kept, minimum similarity
MIN_CONTEXT_LINKS = 5             # outside accounts must be linked to this many labelled accounts to enter the GNNs


def _similarity(M: sp.csr_matrix) -> np.ndarray:
    """Cosine similarity of follow lists; rarely followed targets count more (TF-IDF)."""
    n = M.shape[0]
    df = np.asarray(M.sum(0)).ravel()
    W = M @ sp.diags(np.log(n / np.maximum(df, 1)))
    norm = np.sqrt(np.asarray(W.multiply(W).sum(1)).ravel())
    W = (sp.diags(1.0 / np.maximum(norm, 1e-9)) @ W).astype(np.float32).tocsr()
    S = (W @ W.T).toarray()
    np.fill_diagonal(S, 0)
    return S


def build_real_graph(data=None, seed: int = 7) -> GraphData:
    """Turn the processed Cresci-2015 data into the GraphData used by the rest of the pipeline."""
    from . import real_data
    d = data or real_data.load()
    n, N, e = d.n_labelled, d.n_nodes, d.edges
    src, dst = e[:, 0], e[:, 1]
    lab = src < n
    M = sp.csr_matrix((np.ones(lab.sum()), (src[lab], dst[lab])), shape=(n, N))   # follow lists of labelled accounts

    # ---- shared-target graph
    S = _similarity(M)
    near = np.argsort(-S, axis=1, kind="stable")[:, :KNN]
    top = np.take_along_axis(S, near, 1)
    A = np.zeros((n, n), np.float32)
    row, col = np.nonzero(top >= MIN_SIM)
    A[row, near[row, col]] = 1
    A = np.maximum(A, A.T)
    U = nx.from_numpy_array(A)

    f = pd.DataFrame(index=range(n))
    f["out_degree"] = np.bincount(src, minlength=N)[:n]

    others = np.asarray(M.sum(0)).ravel() - 1                 # other labelled followers of a target
    k = np.maximum(f.out_degree, 1)
    f["shared_target_share"] = np.bincount(src[lab], others[dst[lab]] > 0, minlength=n) / k
    f["target_popularity"] = np.bincount(src[lab], others[dst[lab]], minlength=n) / k
    f["max_similarity"], f["topk_similarity"] = top[:, 0], top.mean(1)

    f["clustering"] = pd.Series(nx.clustering(U))
    f["triangles"] = pd.Series(nx.triangles(U))
    f["avg_neighbor_degree"] = pd.Series(nx.average_neighbor_degree(U))
    f["community_density"], f["community_conductance"] = _community_features(U, seed)
    f["betweenness"] = pd.Series(nx.betweenness_centrality(U, k=min(120, n), seed=seed))
    f["k_core"] = pd.Series(nx.core_number(U))

    # ---- temporal (days); activity = tweets, because follow links have no dates
    t0 = d.accounts["created_at"].min()
    creation = (d.accounts["created_at"].to_numpy() - t0) / 86400.0
    events = [(d.times(i) - t0) / 86400.0 for i in range(n)]
    last_day = max(ev[-1] for ev in events if len(ev))        # same reference date for everyone
    f = f.join(_real_temporal(U, creation, events, last_day, f.out_degree))

    # ---- GNN graph: real follow links, plus outside accounts that connect enough labelled ones
    # (each pair counts once, whichever way the link points)
    pairs = np.unique(np.sort(e, axis=1), axis=0)
    keep = np.bincount(pairs.ravel(), minlength=N) >= MIN_CONTEXT_LINKS
    keep[:n] = True
    new = np.cumsum(keep) - 1
    ke = new[pairs[keep[pairs].all(axis=1)]]
    out_ids = np.flatnonzero(keep)[n:]
    ctx = np.bincount(dst, minlength=N)[out_ids][:, None]     # how many labelled accounts follow it

    inner = d.internal_edges()
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(inner.tolist())
    A_dir = np.zeros((n, n), np.float32)
    A_dir[inner[:, 0], inner[:, 1]] = 1

    source = d.accounts["group"].to_numpy()
    fakes = [g for g, label in real_data.GROUPS.items() if label == 1]
    group = np.array([fakes.index(g) if g in fakes else -1 for g in source])
    cols = [c for g in REAL_FEATURE_GROUPS.values() for c in g]
    return GraphData(Params(n_genuine=int((d.y == 0).sum()), n_bots=int(d.y.sum()), seed=seed), G, d.y, group,
                     np.full(n, -1), creation, events, [" ".join(t) for t in d.texts], f[cols].astype(float),
                     A, A_dir, feature_groups=REAL_FEATURE_GROUPS, source=source,
                     mp_edges=np.concatenate([ke, ke[:, ::-1]]).T, ctx=np.log1p(ctx.astype(float)))


def _real_temporal(U, creation, events, last_day, follows) -> pd.DataFrame:
    n = len(creation)
    weeks = [np.unique(np.floor(ev / 7).astype(int)) for ev in events]
    sets = [set(w.tolist()) for w in weeks]
    out = np.zeros((n, 5))
    bins = np.linspace(-10, 8, 19)                            # log(days): seconds up to years
    for i in range(n):
        nb = list(U[i])
        if nb:
            out[i, 0] = np.mean(np.exp(-np.abs(creation[nb] - creation[i]) / 14.0))
            js = [len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for j in nb if sets[i] or sets[j]]
            out[i, 2] = np.mean(js) if js else 0.0
        ev = events[i]
        if len(ev):
            out[i, 1] = np.unique(np.floor(ev), return_counts=True)[1].max() / len(ev)
        if len(ev) >= 3:
            h, _ = np.histogram(np.log(np.clip(np.diff(ev), 1e-4, None)), bins=bins)
            pr = h[h > 0] / h.sum()
            out[i, 3] = -(pr * np.log2(pr)).sum()
    out[:, 4] = follows / np.maximum(last_day - creation, 1.0)
    return pd.DataFrame(out, columns=TEMPORAL)


def leakage_report(gd: GraphData, idx) -> pd.DataFrame:
    """How well each feature separates accounts ON ITS OWN (AUC: 0.5 = useless, 1 = perfect).

    `Fake_vs_human` close to 1 is suspicious. `Human_vs_human` compares the two separately
    collected human groups: a high value means the feature reflects how data was collected.
    Pass training indices only, so the test accounts stay unseen.
    """
    y, src, F_ = gd.y[idx], gd.source[idx], gd.feats.iloc[idx]
    rows = []
    for c in F_:
        x = F_[c].to_numpy()
        auc = roc_auc_score(y, x)
        sign = 1 if auc >= 0.5 else -1
        row = dict(Feature=c, Fakes_are="higher" if sign > 0 else "lower", Fake_vs_human=max(auc, 1 - auc))
        for g in np.unique(src[y == 1]):
            m = (y == 0) | (src == g)
            row[g] = roc_auc_score(y[m], sign * x[m])
        h = y == 0
        a = roc_auc_score(src[h] == np.unique(src[h])[0], x[h])
        row["Human_vs_human"] = max(a, 1 - a)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Feature").sort_values("Fake_vs_human", ascending=False)


def prep(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(np.asarray(X, float), 0, None))


# --------------------------------------------------------------------------------------
# 3. GNNs (sparse: memory grows with the number of links, not with accounts squared)
# --------------------------------------------------------------------------------------

class Links:
    """Undirected links in the sparse form the GNNs need. Messages flow src -> dst."""
    def __init__(s, dst, src, n):
        order = np.lexsort((src, dst))
        dst, src = np.asarray(dst)[order], np.asarray(src)[order]
        deg = np.bincount(dst, minlength=n)
        s.n = n
        s.mean = torch.sparse_csr_tensor(torch.tensor(np.r_[0, np.cumsum(deg)]), torch.tensor(src.astype("int64")),
                                         torch.tensor((1.0 / deg[dst]).astype("float32")), size=(n, n))
        loop = np.arange(n)                                    # GAT also attends to the node itself
        s.dst = torch.tensor(np.r_[dst, loop].astype("int64"))
        s.src = torch.tensor(np.r_[src, loop].astype("int64"))


def _gnn_inputs(gd: "GraphData", X: np.ndarray):
    """Node features and links for the GNNs. Outside accounts are appended as unlabelled context."""
    if gd.mp_edges is None:
        dst, src = np.nonzero(gd.A)
        return torch.tensor(X, dtype=torch.float32), Links(dst, src, len(X))
    n, m = len(X), len(gd.ctx)
    c = (gd.ctx - gd.ctx.mean(0)) / (gd.ctx.std(0) + 1e-9)
    x = np.block([[X, np.zeros((n, 1 + c.shape[1]))], [np.zeros((m, X.shape[1])), np.ones((m, 1)), c]])
    return torch.tensor(x, dtype=torch.float32), Links(gd.mp_edges[0], gd.mp_edges[1], n + m)


class SAGE(nn.Module):
    """GraphSAGE (mean aggregator):  h' = ReLU(W [h || mean_neighbours(h)])"""
    def __init__(s, d, h=32):
        super().__init__()
        s.l1, s.l2, s.out = nn.Linear(2 * d, h), nn.Linear(2 * h, h), nn.Linear(h, 1)

    def forward(s, x, links):
        An = links.mean
        h = F.relu(s.l1(torch.cat([x, An @ x], 1)))
        h = F.dropout(h, 0.3, s.training)
        h = F.relu(s.l2(torch.cat([h, An @ h], 1)))
        return s.out(h).squeeze(-1)


class GATLayer(nn.Module):
    def __init__(s, din, dout, heads):
        super().__init__()
        s.W = nn.Linear(din, dout * heads, bias=False)
        s.a_src = nn.Parameter(torch.randn(heads, dout) * 0.1)
        s.a_dst = nn.Parameter(torch.randn(heads, dout) * 0.1)
        s.h, s.d = heads, dout

    def forward(s, x, links):
        n, i, j = links.n, links.dst, links.src
        Wh = s.W(x).view(n, s.h, s.d)
        e = F.leaky_relu((Wh * s.a_src).sum(-1)[i] + (Wh * s.a_dst).sum(-1)[j], 0.2)       # links, heads
        # softmax over the links arriving at each node
        top = torch.full((n, s.h), float("-inf")).scatter_reduce(0, i[:, None].expand(-1, s.h), e.detach(), "amax")
        w = torch.exp(e - top[i])
        att = w / torch.zeros(n, s.h).index_add(0, i, w)[i]
        att = F.dropout(att, 0.2, s.training)
        return torch.zeros(n, s.h, s.d).index_add(0, i, att[:, :, None] * Wh[j]).reshape(n, -1)


class GAT(nn.Module):
    """Graph Attention Network: neighbours are weighted by learned attention."""
    def __init__(s, d, h=8, heads=4):
        super().__init__()
        s.g1, s.g2, s.out = GATLayer(d, h, heads), GATLayer(h * heads, h, heads), nn.Linear(h * heads, 1)

    def forward(s, x, links):
        h = F.elu(s.g1(x, links))
        h = F.dropout(h, 0.3, s.training)
        h = F.elu(s.g2(h, links))
        return s.out(h).squeeze(-1)


def _best_threshold(y, s):
    # search the whole score range: in the real data more than half the accounts are fake
    grid = np.r_[np.linspace(0, 0.5, 121)[:-1], np.linspace(0.5, 0.99, 120)]
    qs = np.unique(np.quantile(s, grid))
    best = max(qs, key=lambda t: f1_score(y, s >= t, zero_division=0))
    return float(best)


# --------------------------------------------------------------------------------------
# 4. The detector bank: fit on one graph, apply to any graph (needed for robustness tests)
# --------------------------------------------------------------------------------------

MODEL_ORDER = [
    "Logistic Regression", "Random Forest",
    "Community outlier (unsup.)", "Spectral clustering (unsup.)", "Isolation Forest (unsup.)",
    "GraphSAGE", "GAT",
    "Content baseline (text only)",
]
STRUCT_ONLY = {m: True for m in MODEL_ORDER}
STRUCT_ONLY["Content baseline (text only)"] = False


class DetectorBank:
    def __init__(self, gd: GraphData, split_seed: int = 0, feature_cols=None, models=None, epochs=200):
        self.cols = list(feature_cols or gd.feats.columns)
        self.models_wanted = models or MODEL_ORDER
        self.epochs = epochs
        idx = np.arange(len(gd.y))
        tr, rest = train_test_split(idx, test_size=0.4, stratify=gd.y, random_state=split_seed)
        va, te = train_test_split(rest, test_size=0.5, stratify=gd.y[rest], random_state=split_seed)
        self.tr, self.va, self.te = tr, va, te
        self.fit(gd)

    # -- helpers
    def _X(self, gd):
        return self.scaler.transform(prep(gd.feats[self.cols]))

    def fit(self, gd):
        y, tr, va = gd.y, self.tr, self.va
        self.scaler = StandardScaler().fit(prep(gd.feats[self.cols].iloc[tr]))
        X = self._X(gd)
        self.fitted, self.thr = {}, {}
        want = set(self.models_wanted)

        if "Logistic Regression" in want:
            self.fitted["lr"] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
        if "Random Forest" in want:
            self.fitted["rf"] = RandomForestClassifier(300, class_weight="balanced_subsample",
                                                       random_state=0, n_jobs=-1).fit(X[tr], y[tr])
        if "Isolation Forest (unsup.)" in want:
            self.fitted["iso"] = IsolationForest(n_estimators=200, random_state=0).fit(X[tr])
        if "Content baseline (text only)" in want:
            self.tfidf = TfidfVectorizer().fit([gd.texts[i] for i in tr])
            self.fitted["txt"] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
                self.tfidf.transform([gd.texts[i] for i in tr]), y[tr])
        for name, cls in (("GraphSAGE", SAGE), ("GAT", GAT)):
            if name in want:
                self.fitted[name] = self._train_gnn(cls, gd, X)

        # thresholds calibrated on the validation split
        sc = self.score_all(gd)
        for m, s in sc.items():
            self.thr[m] = _best_threshold(y[va], s[va])
        self.base_scores = sc

    def _train_gnn(self, cls, gd, X):
        y = gd.y
        x, links = _gnn_inputs(gd, X)
        torch.manual_seed(0)
        model = cls(x.shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        yt = torch.tensor(y, dtype=torch.float32)
        pw = torch.tensor((y[self.tr] == 0).sum() / max(1, (y[self.tr] == 1).sum()))
        best, state = -1, None
        for ep in range(self.epochs):
            model.train(); opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(x, links)[self.tr], yt[self.tr], pos_weight=pw)
            loss.backward(); opt.step()
            if ep % 5 == 4:
                model.eval()
                with torch.no_grad():
                    s = model(x, links).numpy()
                v = average_precision_score(y[self.va], s[self.va])
                if v > best:
                    best, state = v, {k: t.clone() for k, t in model.state_dict().items()}
        model.load_state_dict(state); model.eval()
        return model

    # -- scoring
    def score_all(self, gd: GraphData) -> dict:
        X = self._X(gd)
        out = {}
        w = set(self.models_wanted)
        # only the wanted models run, so timing() measures one model at a time
        if "lr" in self.fitted and "Logistic Regression" in w: out["Logistic Regression"] = self.fitted["lr"].predict_proba(X)[:, 1]
        if "rf" in self.fitted and "Random Forest" in w: out["Random Forest"] = self.fitted["rf"].predict_proba(X)[:, 1]
        if "iso" in self.fitted and "Isolation Forest (unsup.)" in w: out["Isolation Forest (unsup.)"] = -self.fitted["iso"].score_samples(X)
        if "Community outlier (unsup.)" in w:
            c = self.cols
            z = lambda name: X[:, c.index(name)] if name in c else 0.0
            out["Community outlier (unsup.)"] = z("community_density") - z("community_conductance") + z("creation_similarity")
        if "Spectral clustering (unsup.)" in w:
            out["Spectral clustering (unsup.)"] = self._spectral(gd)
        if "txt" in self.fitted and "Content baseline (text only)" in w:
            out["Content baseline (text only)"] = self.fitted["txt"].predict_proba(self.tfidf.transform(gd.texts))[:, 1]
        gnns = [m for m in ("GraphSAGE", "GAT") if m in self.fitted and m in w]
        if gnns:
            x, links = _gnn_inputs(gd, X)
            for name in gnns:
                with torch.no_grad():                          # keep labelled accounts only
                    out[name] = torch.sigmoid(self.fitted[name](x, links)).numpy()[:len(gd.y)]
        return {m: out[m] for m in MODEL_ORDER if m in out}

    def _spectral(self, gd):
        n = len(gd.y)
        k = max(6, n // 40)
        try:
            lab = SpectralClustering(k, affinity="precomputed", random_state=0,
                                     assign_labels="kmeans").fit_predict(gd.A + 1e-4)
        except Exception:
            return np.zeros(n)
        s = np.zeros(n)
        for c in range(k):
            m = lab == c
            sz = m.sum()
            if sz > 2:
                s[m] = gd.A[np.ix_(m, m)].sum() / (sz * (sz - 1))
        return s

    def predict(self, scores: dict) -> dict:
        return {m: (s >= self.thr[m]).astype(int) for m, s in scores.items()}


# --------------------------------------------------------------------------------------
# 5. Evaluation (Section 7)
# --------------------------------------------------------------------------------------

def node_metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    return dict(
        Precision=precision_score(y, pred, zero_division=0),
        Recall=recall_score(y, pred, zero_division=0),
        F1=f1_score(y, pred, zero_division=0),
        PR_AUC=average_precision_score(y, s),
        ROC_AUC=roc_auc_score(y, s) if len(set(y)) > 1 else float("nan"),
    )


def group_metrics(gd: GraphData, pred: np.ndarray):
    """Cluster-level quality: connected components of flagged accounts vs planted groups."""
    flagged = np.where(pred == 1)[0]
    if len(flagged) == 0:
        return dict(Group_precision=0.0, Group_recall=0.0)
    sub = nx.Graph(gd.A[np.ix_(flagged, flagged)] > 0)
    comps = [[flagged[i] for i in c] for c in nx.connected_components(sub) if len(c) >= 3]
    good = [c for c in comps if gd.y[c].mean() >= 0.5]
    gp = len(good) / len(comps) if comps else 0.0
    gids = [g for g in np.unique(gd.group) if g >= 0]
    hit = sum(1 for g in gids if pred[gd.group == g].mean() >= 0.5)
    return dict(Group_precision=gp, Group_recall=hit / len(gids))


def evaluate(bank: DetectorBank, gd: GraphData, idx=None) -> pd.DataFrame:
    idx = bank.te if idx is None else idx
    sc = bank.score_all(gd)
    rows = []
    for m, s in sc.items():
        met = node_metrics(gd.y[idx], s[idx], bank.thr[m])
        met.update(group_metrics(gd, (s >= bank.thr[m]).astype(int)))
        met["Model"] = m
        met["Structure-only"] = STRUCT_ONLY[m]
        rows.append(met)
    return pd.DataFrame(rows).set_index("Model")


def timing(bank: DetectorBank, gd: GraphData) -> dict:
    """Seconds to predict all test nodes, per model (scores are computed one model at a time)."""
    out = {}
    for m in bank.score_all(gd):
        sub = DetectorBank.__new__(DetectorBank)
        sub.__dict__.update(bank.__dict__)
        sub.models_wanted = [m]
        t0 = time.perf_counter(); sub.score_all(gd); out[m] = time.perf_counter() - t0
    return out


def robustness(bank: DetectorBank, base: Params, scenarios=None):
    """Models are trained once on the baseline graph, then tested on perturbed bot behaviour."""
    scenarios = scenarios or SCENARIOS
    rows, graphs = [], {}
    base_df = None
    for name, change in scenarios.items():
        gd = build_graph(replace(base, **change))
        graphs[name] = gd
        df = evaluate(bank, gd)
        if base_df is None:
            base_df = df
        for m in df.index:
            rows.append(dict(Scenario=name, Model=m, F1=df.loc[m, "F1"],
                             dF1=base_df.loc[m, "F1"] - df.loc[m, "F1"],
                             PR_AUC=df.loc[m, "PR_AUC"]))
    return pd.DataFrame(rows), graphs


def ablation(gd: GraphData, split_seed=0):
    """Feature-group ablation with a Random Forest: drop-one-group and only-one-group."""
    idx = np.arange(len(gd.y))
    tr, rest = train_test_split(idx, test_size=0.4, stratify=gd.y, random_state=split_seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=gd.y[rest], random_state=split_seed)

    def run(cols):
        sc = StandardScaler().fit(prep(gd.feats[cols].iloc[tr]))
        X = sc.transform(prep(gd.feats[cols]))
        rf = RandomForestClassifier(200, class_weight="balanced_subsample", random_state=0, n_jobs=-1).fit(X[tr], gd.y[tr])
        s = rf.predict_proba(X)[:, 1]
        thr = _best_threshold(gd.y[va], s[va])
        return f1_score(gd.y[te], s[te] >= thr, zero_division=0), rf

    groups, features = gd.feature_groups, list(gd.feats.columns)
    full, rf = run(features)
    rows = [dict(Group="ALL FEATURES", Only=full, Without=full)]
    for g, cols in groups.items():
        only, _ = run(cols)
        without, _ = run([c for c in features if c not in cols])
        rows.append(dict(Group=g, Only=only, Without=without))
    rows.append(dict(Group="Structural only (no temporal)", Only=run([c for c in features if c not in TEMPORAL])[0], Without=np.nan))
    abl = pd.DataFrame(rows)
    abl["Drop_when_removed"] = full - abl["Without"]
    imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
    return abl, imp


if __name__ == "__main__":
    t = time.time()
    p = Params()
    gd = build_graph(p)
    print("graph", gd.G.number_of_nodes(), gd.G.number_of_edges(), f"{time.time()-t:.1f}s")
    bank = DetectorBank(gd)
    print(f"trained {time.time()-t:.1f}s")
    print(evaluate(bank, gd).round(3).drop(columns=["Structure-only"]))
    r, _ = robustness(bank, p)
    print(r.pivot(index="Model", columns="Scenario", values="F1").round(2).to_string())
    a, imp = ablation(gd)
    print(a.round(3)); print(imp.head(6).round(3))
    print(f"total {time.time()-t:.1f}s")
