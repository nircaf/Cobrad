"""Reference dump for the networkx / coherence ports (`features::network`).

Extracts `compute_network_features` from utils/eeg_utils.py by exec'ing its source (the module itself
imports streamlit, dabest, mne_connectivity, ... at import time), then writes:

  graphs.json   random graphs (incl. empty / complete / isolated nodes / binarised matrices with ties)
                with nx.transitivity, nx.global_efficiency, nx.degree_pearson_correlation_coefficient,
                label_propagation_communities (in output order) and modularity
  network.json  random EEG-like windows -> compute_network_features for the 5 power bands

Usage: python network_reference.py <repo_root> <out_dir> [--n-graphs N] [--n-windows N] [--seed S]
"""
import argparse, ast, json, math, os, sys, warnings
import numpy as np
import networkx as nx
from itertools import combinations
from scipy.signal import coherence, windows

BANDS = {"delta": [.5, 4], "theta": [4, 8], "alpha": [8, 12], "beta": [12, 30], "gamma": [30, 100]}


def load_function(path, name, extra_globals):
    src = open(path).read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            code = ast.get_source_segment(src, node)
            g = dict(extra_globals)
            exec(compile(code, path, "exec"), g)
            return g[name]
    raise KeyError(name)


def f2j(v):
    # floats as repr strings: serde_json's default float parsing is not correctly rounded
    return repr(float(v))


def graph_entry(G):
    n = G.number_of_nodes()
    edges = [[int(u), int(v)] for u, v in G.edges()]
    out = {"n": n, "edges": edges}
    out["transitivity"] = f2j(nx.transitivity(G))
    out["global_efficiency"] = f2j(nx.global_efficiency(G))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = nx.degree_pearson_correlation_coefficient(G)
        out["assortativity"] = f2j(a)
    except Exception as e:  # noqa
        out["assortativity"] = "exception:" + type(e).__name__
    comms = list(nx.community.label_propagation_communities(G))
    out["communities"] = [sorted(int(x) for x in c) for c in comms]
    out["modularity"] = f2j(nx.algorithms.community.modularity(G, comms))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("out")
    ap.add_argument("--n-graphs", type=int, default=600)
    ap.add_argument("--n-windows", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cnf = load_function(os.path.join(a.repo, "utils", "eeg_utils.py"), "compute_network_features",
                        {"np": np, "nx": nx, "combinations": combinations, "coherence": coherence,
                         "windows": windows})

    graphs = []
    # edge cases
    for n in [1, 2, 3, 5]:
        graphs.append(nx.empty_graph(n))
        graphs.append(nx.complete_graph(n))
    G = nx.complete_graph(6); G.add_nodes_from([6, 7]); graphs.append(G)
    graphs.append(nx.path_graph(7)); graphs.append(nx.star_graph(6)); graphs.append(nx.cycle_graph(8))
    graphs.append(nx.barbell_graph(5, 2)); graphs.append(nx.karate_club_graph())
    # random adjacency matrices through from_numpy_array (the pipeline's construction)
    while len(graphs) < a.n_graphs:
        n = int(rng.integers(2, 30))
        kind = rng.integers(0, 3)
        if kind == 0:
            p = rng.uniform(0.02, 0.9)
            A = (rng.random((n, n)) < p).astype(int)
            A = np.triu(A, 1); A = A + A.T
        elif kind == 1:
            # binarised coherence-like matrix with many ties (quantised values)
            C = np.round(rng.random((n, n)) * rng.integers(2, 6)) / 5
            C = np.triu(C, 1); C = C + C.T
            n_edges = int(0.2 * n * (n - 1) / 2)
            tv = C[np.triu_indices(n, k=1)]
            thr = np.sort(tv)[-n_edges] if n_edges > 0 else 0
            A = (C >= thr).astype(int); np.fill_diagonal(A, 0)
        else:
            # sparse graph with isolated nodes / several components
            A = np.zeros((n, n), dtype=int)
            for _ in range(int(rng.integers(0, 2 * n))):
                u, v = rng.integers(0, n, 2)
                if u != v:
                    A[u, v] = A[v, u] = 1
        graphs.append(nx.from_numpy_array(A))
    # the pipeline always builds graphs with nx.from_numpy_array on a 0/1 int matrix
    graphs = [nx.from_numpy_array(nx.to_numpy_array(G, weight=None, dtype=int)) for G in graphs]
    gj = [graph_entry(G) for G in graphs]
    json.dump(gj, open(os.path.join(a.out, "graphs.json"), "w"))

    # coherence windows
    wins = []
    sf = 256
    for w in range(a.n_windows):
        n = int(rng.integers(2, 20)) if w > 3 else [2, 3, 4, 19][w]
        T = 15 * sf
        common = rng.standard_normal(T)
        X = np.empty((n, T))
        for i in range(n):
            mix = rng.uniform(0, 0.95)
            X[i] = (mix * common + (1 - mix) * rng.standard_normal(T)) * 1e-5
        if w % 5 == 1 and n > 2:
            X[1] = 0.0                       # zero variance
        if w % 7 == 2 and n > 3:
            X[3] = X[2]                      # allclose pair
        if w % 11 == 3 and n > 2:
            X[0, 100] = np.nan               # non-finite -> nan_to_num
        res = {}
        for b, (lo, hi) in BANDS.items():
            res[b] = [f2j(v) for v in cnf(X, sf, [lo, hi])]
        name = f"win{w:03d}.npy"
        np.save(os.path.join(a.out, name), X)
        wins.append({"file": name, "sfreq": sf, "result": res})
    json.dump(wins, open(os.path.join(a.out, "network.json"), "w"))
    print("graphs", len(gj), "windows", len(wins))


if __name__ == "__main__":
    main()
