#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate synthetic graphs in EXACT format expected by your Evaluate() code:

Expected by your Evaluate():
  data_test_path = '../../data/synthetic/<cost>/' + '<range>/'
  inside each range folder: g_0, g_1, ..., g_99  (GML files)
  each GML contains:
    - node attribute 'weight'  (MUST be scalar float, not list)
    - graph attribute 'density' (optional; your InsertGraph reads it)

This script generates BA graphs, then partitions jbgsn6688!
into 2 communities by METIS (PyMetis),
then assigns weights by community (one in (0,0.5), other in (0.5,1)), and normalizes
weights to mean 0.5.

Ranges:
  30-50, 50-100, 100-200, 200-300, 300-400, 400-500

By default it generates n_graphs=100 graphs per range.
"""

import os
import argparse
import numpy as np
import networkx as nx
import random


def compute_fj_polarization(g, max_iter=200, tol=1e-9):
    """
    Compute initial FJ polarization aligned with C++ computeFJModelAndPolarization():
        z_i = (s_i + sum_{j in N(i)} z_j) / (1 + deg(i))
    and polarization = sum_i z_i^2 / n
    """
    n = g.number_of_nodes()
    if n == 0:
        return 0.0

    nodes = list(g.nodes())

    # 固定节点顺序，避免 networkx 节点顺序不稳定带来问题
    node_to_idx = {u: i for i, u in enumerate(nodes)}

    # s: internal opinions from node attribute "weight"
    s = np.array([float(g.nodes[u].get("weight", 0.0)) for u in nodes], dtype=np.float64)

    # initialize z = s
    z = s.copy()
    z_next = np.zeros_like(z)

    for _ in range(max_iter):
        max_diff = 0.0

        for u in nodes:
            i = node_to_idx[u]
            neighs = list(g.neighbors(u))

            numer = s[i]
            denom = 1.0

            for v in neighs:
                j = node_to_idx[v]
                numer += z[j]
                denom += 1.0

            z_next[i] = numer / denom

        diff = np.max(np.abs(z_next - z))
        z[:] = z_next

        if diff < tol:
            break

    polarization = float(np.sum(z * z) / float(n))
    return polarization


def gen_graph_once(num_min: int, num_max: int, ba_m: int = 4) -> nx.Graph:
    n = np.random.randint(num_min, num_max + 1)
    n1, n2 = n // 2, n - n // 2

    ba_m1 = random.choice([2, 3, 4, 5, 6, 7, 8])
    # ba_m2 = random.choice([2, 3, 4, 5, 6, 7, 8])

    g1 = nx.barabasi_albert_graph(n1, ba_m1)
    g2 = nx.barabasi_albert_graph(n2, ba_m1)

    mapping = {u: u + n1 for u in g2.nodes()}
    g2 = nx.relabel_nodes(g2, mapping)

    g = nx.Graph()
    g.add_edges_from(g1.edges())
    g.add_edges_from(g2.edges())

    m_total = g1.number_of_edges() + g2.number_of_edges()
    k = np.random.randint(int(0.01 * m_total), int(0.2 * m_total) + 1)

    nodes1, nodes2 = list(g1.nodes()), list(g2.nodes())

    # 改为完全随机选择节点（均匀分布）
    for _ in range(k):
        u = random.choice(nodes1)
        v = random.choice(nodes2)
        g.add_edge(u, v)

    # 为所有节点添加weight和weight2特征
    for u in g1.nodes():
        # g.nodes[u]["weight"] = np.random.uniform(0.5, 1)
        g.nodes[u]["weight"] = 1
        g.nodes[u]["weight2"] = np.random.random()  # 0到1随机值
        g.nodes[u]["weight3"] = np.random.random()  # 0到1随机值

    for u in g2.nodes():
        g.nodes[u]["weight"] = -1
        # g.nodes[u]["weight"] = np.random.uniform(0, 0.5)
        g.nodes[u]["weight2"] = np.random.random()  # 0到1随机值
        g.nodes[u]["weight3"] = np.random.random()  # 0到1随机值

    g.graph["density"] = 1.0
    g.graph["density2"] = 1.0


    return g

def gen_graph_ba_metis(num_min: int, num_max: int,
                       ba_m: int = 4) -> nx.Graph:
    """
    Generate synthetic graph and reject samples whose initial FJ polarization < pol_threshold.
    """
    for trial in range(100):
        g = gen_graph_once(num_min, num_max, ba_m)
        pol = compute_fj_polarization(g)

        if pol >= 0.4:
            g.graph["initial_polarization"] = pol
            return g

    raise RuntimeError(
        "Failed to generate a graph with initial polarization >= %.3f after %d trials"
    )


def build_dataset(root: str,
                  cost: str,
                  ranges,
                  n_graphs: int = 100,
                  seed: int = 12345,
                  overwrite: bool = False):
    """
    Create:
      root/<cost>/<range>/g_0 ... g_{n_graphs-1}
    as GML files readable by nx.read_gml(path).
    """
    rng = np.random.default_rng(seed)

    base_dir = os.path.join(root, cost)
    os.makedirs(base_dir, exist_ok=True)

    for (num_min, num_max) in ranges:
        range_name = f"{num_min}-{num_max}"
        out_dir = os.path.join(base_dir, range_name)

        if overwrite and os.path.exists(out_dir):
            for fn in os.listdir(out_dir):
                fp = os.path.join(out_dir, fn)
                if os.path.isfile(fp):
                    os.remove(fp)

        os.makedirs(out_dir, exist_ok=True)

        print(f"[+] Generating {n_graphs} graphs into: {out_dir}")
        for i in range(n_graphs):
            # per-graph seed stable but varied
            np.random.seed(int(rng.integers(0, 2**31 - 1)))

            g = gen_graph_ba_metis(num_min=num_min, num_max=num_max, ba_m=4)

            # IMPORTANT: write WITHOUT extension if you read without extension
            path = os.path.join(out_dir, f"g_{i}")

            # ensure 'weight' is scalar float in GML
            nx.write_gml(g, path)

        print(f"    done: {range_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="./data/synthetic",
                        help="Root output dir. Evaluate uses './data/synthetic/<cost>/<range>/g_i'.")
    parser.add_argument("--cost", type=str, default="random_cost",
                        help="Folder name under root, e.g., random_cost or degree_cost.")
    parser.add_argument("--n_graphs", type=int, default=100,
                        help="How many graphs per range (Evaluate uses n_test=100).")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--overwrite", action="store_true",
                        help="If set, delete old g_i files in each range folder before writing new ones.")
    args = parser.parse_args()

    ranges = [
        (30, 50),
        (50, 100),
        (100, 200),
        (200, 300),
        (300, 400),
        (400, 500),
    ]

    build_dataset(
        root=args.root,
        cost=args.cost,
        ranges=ranges,
        n_graphs=args.n_graphs,
        seed=args.seed,
        overwrite=args.overwrite
    )

    print("\n[OK] Dataset generated.")
    print("Example path:", os.path.join(args.root, args.cost, "30-50", "g_0"))


if __name__ == "__main__":
    main()
