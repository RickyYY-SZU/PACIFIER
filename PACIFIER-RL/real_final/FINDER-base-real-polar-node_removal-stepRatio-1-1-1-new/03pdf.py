#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_auc_dash(csv_path: str) -> pd.DataFrame:
    """
    Read auc_scores_with_dash.csv (contains '-' placeholders).
    Rows = Dataset, Cols = Method.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Input dash CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, index_col=0)
    df = df.replace("-", np.nan)
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = df.index.astype(str)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def ordered_methods(cols):
    """
    Sort methods alphabetically, but enforce tail ordering:
      ... , PACIFIER-Greedy (2nd last), PACIFIER-RL (last)

    Backward compatibility:
      - If old column 'PACIFIER' exists, treat it as PACIFIER-RL and pin last.
    """
    cols = [str(c).strip() for c in cols]

    # Backward-compat: map legacy PACIFIER to RL position (do NOT rename here, just order)
    pinned_last = []
    pinned_second_last = []

    # If you still might have legacy 'PACIFIER' column, put it last
    if "PACIFIER-RL" in cols:
        pinned_last = ["PACIFIER-RL"]
    elif "PACIFIER" in cols:
        pinned_last = ["PACIFIER"]

    if "PACIFIER-Greedy" in cols:
        pinned_second_last = ["PACIFIER-Greedy"]

    # Core: everything except pinned ones, alphabetical
    pinned = set(pinned_last + pinned_second_last)
    core = sorted([c for c in cols if c not in pinned])

    # Tail: Greedy then RL (or legacy PACIFIER)
    tail = []
    if pinned_second_last:
        tail += pinned_second_last
    if pinned_last:
        tail += pinned_last

    return core + tail


def simplify_dataset_name(name: str) -> str:
    """
    Remove numeric token(s) separated by underscores.
    Example: follow_2111_good -> follow_good
    """
    parts = [p for p in str(name).split("_") if not p.isdigit()]
    return "_".join(parts) if parts else str(name)


def extract_node_count(name: str):
    """
    Extract node count from the numeric underscore token(s).
    Example: follow_2111_good -> 2111
    Rule: take the FIRST token that is all digits.
    If none found, return None.
    """
    for p in str(name).split("_"):
        if p.isdigit():
            return int(p)
    return None


def sort_datasets_by_node_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort datasets (rows) by extracted node count ascending.
    Datasets without node count go to the end.
    Tie-breaker: original dataset name (lexicographic).
    """
    idx = list(df.index)
    keys = []
    for name in idx:
        n = extract_node_count(name)
        key = (n is None, n if n is not None else 10**18, name)
        keys.append((name, key))

    sorted_idx = [name for name, _ in sorted(keys, key=lambda t: t[1])]
    return df.loc[sorted_idx]


def plot_heatmap(df: pd.DataFrame, out_pdf: str, title: str):
    df = df[ordered_methods(df.columns)]
    df = sort_datasets_by_node_count(df)

    display_index = [simplify_dataset_name(i) for i in df.index]

    data = df.values.astype(float)
    masked = np.ma.masked_invalid(data)

    fig, ax = plt.subplots(
        figsize=(max(8, 0.35 * df.shape[1] + 4),
                 max(6, 0.22 * df.shape[0] + 3))
    )

    im = ax.imshow(masked, aspect="auto")  # default colormap

    ax.set_title(title)
    ax.set_xlabel("Method")
    ax.set_ylabel("Dataset (sorted by node count)")

    ax.set_xticks(np.arange(df.shape[1]))
    ax.set_xticklabels(df.columns, rotation=45, ha="right")

    ax.set_yticks(np.arange(df.shape[0]))
    ax.set_yticklabels(display_index)

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("AUC")

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_grouped_bar_by_dataset(df: pd.DataFrame, out_pdf: str, title: str):
    """
    - x-axis: datasets (sorted by node count)
    - grouped bars: each method is one bar in the group
    - no std / error bars
    - enforce tail ordering: PACIFIER-Greedy, PACIFIER-RL
    - dataset display name removes numeric token(s)
    """
    df = df[ordered_methods(df.columns)]
    df = sort_datasets_by_node_count(df)

    datasets = list(df.index)
    display_datasets = [simplify_dataset_name(d) for d in datasets]

    methods = list(df.columns)
    values = df.values.astype(float)  # (n_datasets, n_methods)

    x = np.arange(len(datasets))
    n_methods = len(methods)
    width = 0.8 / max(n_methods, 1)

    fig, ax = plt.subplots(figsize=(max(10, 0.35 * len(datasets) + 4), 4.5))

    for i, m in enumerate(methods):
        y = values[:, i]  # NaN heights won't draw
        ax.bar(
            x + (i - (n_methods - 1) / 2) * width,
            y,
            width,
            label=m
        )

    ax.set_xticks(x)
    ax.set_xticklabels(display_datasets, rotation=45, ha="right")
    ax.set_ylabel("AUC (lower is better)")
    ax.set_title(title)
    ax.legend(ncol=min(4, max(1, n_methods)), fontsize=8, frameon=False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="./auc_results/auc_scores_with_dash.csv",
                    help="Dash CSV path (default: ./auc_results/auc_scores_with_dash.csv)")
    ap.add_argument("--out_dir", type=str, default="./pdf/",
                    help="Output directory (default: ./pdf/)")
    ap.add_argument("--heatmap_title", type=str, default="AUC Heatmap",
                    help="Heatmap title")
    ap.add_argument("--bar_title", type=str, default="AUC by Dataset (sorted by node count)",
                    help="Bar title")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = load_auc_dash(args.csv)
    df = df[ordered_methods(df.columns)]
    df = sort_datasets_by_node_count(df)

    heatmap_pdf = os.path.join(args.out_dir, "auc_heatmap.pdf")
    bar_pdf = os.path.join(args.out_dir, "auc_bar_by_dataset.pdf")

    plot_heatmap(df, heatmap_pdf, args.heatmap_title)
    plot_grouped_bar_by_dataset(df, bar_pdf, args.bar_title)

    print("[DONE]")
    print("  input  :", os.path.abspath(args.csv))
    print("  heatmap:", os.path.abspath(heatmap_pdf))
    print("  bar    :", os.path.abspath(bar_pdf))


if __name__ == "__main__":
    main()