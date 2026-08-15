#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm


def read_traj_csv(traj_file: str):
    """
    Support 2-col or 3-col traj:
      - 3 cols: col0, ratio, polar
      - 2 cols: ratio, polar
    Return (ratio, polar) as numpy arrays.
    """
    df = pd.read_csv(traj_file, header=None)

    if df.shape[1] >= 3:
        x = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        y = pd.to_numeric(df.iloc[:, 2], errors="coerce")
    else:
        x = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        y = pd.to_numeric(df.iloc[:, 1], errors="coerce")

    mask = x.notna() & y.notna()
    x = x[mask].to_numpy(dtype=float)
    y = y[mask].to_numpy(dtype=float)

    # ensure sorted by x
    if x.size > 1 and not np.all(np.diff(x) >= 0):
        idx = np.argsort(x)
        x, y = x[idx], y[idx]
    return x, y


def collect_methods_and_datasets(data_dir: str):
    datasets = sorted([d for d in os.listdir(data_dir)
                       if os.path.isdir(os.path.join(data_dir, d))])
    all_methods = set()
    for ds in datasets:
        ds_path = os.path.join(data_dir, ds)
        methods = [m for m in os.listdir(ds_path)
                   if os.path.isdir(os.path.join(ds_path, m))]
        all_methods.update(methods)
    return datasets, sorted(all_methods)


def ordered_methods(methods):
    """
    Alphabetical by default, but enforce tail ordering:
      ... , PACIFIER-Greedy (2nd last), PACIFIER-RL (last)

    Backward compatibility:
      - If legacy 'PACIFIER' exists (or 'finder'), pin it last (as RL-like).
    """
    methods = [str(m).strip() for m in methods]

    tail = []
    # Greedy pinned to second last if present
    if "PACIFIER-Greedy" in methods:
        tail.append("PACIFIER-Greedy")

    # RL pinned to last if present; else legacy PACIFIER/finder pinned last
    if "PACIFIER-RL" in methods:
        tail.append("PACIFIER-RL")
    else:
        if "PACIFIER" in methods:
            tail.append("PACIFIER")
        elif "finder" in methods:
            tail.append("finder")

    pinned = set(tail)
    core = sorted([m for m in methods if m not in pinned])

    return core + tail


def make_method_colors(all_methods):
    # fixed palette first; fallback to tab20
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown',
              'pink', 'gray', 'olive', 'cyan', 'magenta', 'yellow',
              'navy', 'teal', 'coral', 'indigo', 'maroon', 'gold']

    all_methods = list(all_methods)
    if len(all_methods) > len(colors):
        cmap = cm.get_cmap('tab20', len(all_methods))
        return {m: cmap(i / len(all_methods)) for i, m in enumerate(all_methods)}
    else:
        return {m: colors[i] for i, m in enumerate(all_methods)}


def simplify_dataset_name(name: str) -> str:
    # follow_2111_good -> follow_good
    parts = [p for p in str(name).split("_") if not p.isdigit()]
    return "_".join(parts) if parts else str(name)


def plot_all_traj_in_one(
    data_dir="./traj_result_final",
    out_pdf="./pdf/traj_all_in_one.pdf",
    cols=3
):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data dir not found: {data_dir}")

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)

    datasets, all_methods = collect_methods_and_datasets(data_dir)
    if not datasets:
        raise RuntimeError(f"No dataset folders under: {data_dir}")

    # enforce global method order for color assignment stability (optional but nice)
    all_methods_ordered = ordered_methods(all_methods)

    # Color keyed by method name (no renaming to PACIFIER)
    method_colors = make_method_colors(all_methods_ordered)

    n = len(datasets)
    rows = math.ceil(n / cols)

    fig_w = cols * 4.2
    fig_h = rows * 3.2

    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h), squeeze=False)

    # global legend: collect one handle per method label
    legend_handles = {}

    for i, ds in enumerate(datasets):
        r = i // cols
        c = i % cols
        ax = axes[r][c]

        ds_path = os.path.join(data_dir, ds)
        methods = [m for m in os.listdir(ds_path)
                   if os.path.isdir(os.path.join(ds_path, m))]
        methods = ordered_methods(methods)

        plotted_any = False
        for method in methods:
            traj_file = os.path.join(ds_path, method, "traj.csv")
            if not os.path.isfile(traj_file):
                continue

            x, y = read_traj_csv(traj_file)
            if x.size == 0:
                continue

            label = method  # ✅ 不再 finder->PACIFIER
            color = method_colors.get(method, "black")

            (line,) = ax.plot(x, y, linewidth=1.6, color=color, label=label)
            plotted_any = True

            if label not in legend_handles:
                legend_handles[label] = line

        ax.set_title(simplify_dataset_name(ds), fontsize=10)
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)

        if c == 0:
            ax.set_ylabel("polar_index", fontsize=9)
        else:
            ax.set_ylabel("")
        if r == rows - 1:
            ax.set_xlabel("ratio", fontsize=9)
        else:
            ax.set_xlabel("")

        if not plotted_any:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=9)
            ax.set_axis_on()

    # turn off extra axes
    for j in range(n, rows * cols):
        rr = j // cols
        cc = j % cols
        axes[rr][cc].axis("off")

    # global legend ordered with our method ordering
    if legend_handles:
        labels = ordered_methods(list(legend_handles.keys()))
        handles = [legend_handles[k] for k in labels]

        fig.legend(
            handles, labels,
            loc="upper center",
            ncol=min(6, max(1, len(labels))),
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.5, 1.01)
        )

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print("[DONE]")
    print("  data_dir:", os.path.abspath(data_dir))
    print("  datasets:", len(datasets))
    print("  out_pdf :", os.path.abspath(out_pdf))


if __name__ == "__main__":
    plot_all_traj_in_one(
        data_dir="./traj_result_final",   # ✅ 读标准化后的
        out_pdf="./pdf/traj_all_in_one.pdf",
        cols=3
    )