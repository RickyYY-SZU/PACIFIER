#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm


def extract_node_count(dataset_name: str):
    """
    Extract first pure-digit token separated by underscores.
    e.g. follow_2111_good -> 2111
    Return int or None if not found.
    """
    for p in str(dataset_name).split("_"):
        if p.isdigit():
            return int(p)
    return None


def simplify_dataset_name(name: str) -> str:
    # follow_2111_good -> follow_good
    parts = [p for p in str(name).split("_") if not p.isdigit()]
    return "_".join(parts) if parts else str(name)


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

    if x.size > 1 and not np.all(np.diff(x) >= 0):
        idx = np.argsort(x)
        x, y = x[idx], y[idx]

    return x, y


def collect_datasets(data_dir: str):
    datasets = sorted([d for d in os.listdir(data_dir)
                       if os.path.isdir(os.path.join(data_dir, d))])

    items = []
    for ds in datasets:
        n = extract_node_count(ds)
        if n is not None:
            items.append((ds, n))
    return items  # list[(dataset_name, node_count)]


def collect_all_methods(data_dir: str, selected_datasets):
    all_methods = set()
    for ds in selected_datasets:
        ds_path = os.path.join(data_dir, ds)
        if not os.path.isdir(ds_path):
            continue
        for m in os.listdir(ds_path):
            if os.path.isdir(os.path.join(ds_path, m)):
                all_methods.add(m)
    return sorted(all_methods)


def ordered_methods(methods):
    """
    Alphabetical by default, but enforce tail ordering:
      ... , PACIFIER-Greedy (2nd last), PACIFIER-RL (last)

    Backward compatibility:
      - If legacy 'PACIFIER' exists (or 'finder'), pin it last (as RL-like).
    """
    methods = [str(m).strip() for m in methods]

    tail = []
    if "PACIFIER-Greedy" in methods:
        tail.append("PACIFIER-Greedy")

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
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown',
              'pink', 'gray', 'olive', 'cyan', 'magenta', 'yellow',
              'navy', 'teal', 'coral', 'indigo', 'maroon', 'gold']

    all_methods = list(all_methods)
    if len(all_methods) > len(colors):
        cmap = cm.get_cmap('tab20', len(all_methods))
        return {m: cmap(i / len(all_methods)) for i, m in enumerate(all_methods)}
    else:
        return {m: colors[i] for i, m in enumerate(all_methods)}


def choose_three(items, threshold=20000):
    """
    items: list[(ds, n)] with n not None
    choose:
      - min n
      - max n under threshold
      - max n
    ensure 3 unique; if collisions, pick closest-to-threshold (under) or fallback.
    """
    if not items:
        raise RuntimeError("No datasets with numeric node-count found in folder names.")

    items_sorted = sorted(items, key=lambda t: t[1])
    ds_min, n_min = items_sorted[0]
    ds_max, n_max = items_sorted[-1]

    under = [it for it in items if it[1] < threshold]
    if under:
        ds_mid, n_mid = max(under, key=lambda t: t[1])
    else:
        ds_mid, n_mid = None, None

    chosen = []
    for ds in [ds_min, ds_mid, ds_max]:
        if ds is not None and ds not in chosen:
            chosen.append(ds)

    if len(chosen) < 3:
        remaining = [it for it in items if it[0] not in chosen]
        remaining_under = [it for it in remaining if it[1] < threshold]
        if remaining_under:
            chosen.append(max(remaining_under, key=lambda t: t[1])[0])

    if len(chosen) < 3:
        remaining = [it for it in items if it[0] not in chosen]
        remaining_sorted = sorted(remaining, key=lambda t: t[1])
        for it in remaining_sorted:
            chosen.append(it[0])
            if len(chosen) == 3:
                break

    if len(chosen) < 3:
        raise RuntimeError(f"Unable to choose 3 unique datasets. Only got: {chosen}")

    ordered = []
    if ds_min in chosen:
        ordered.append(ds_min)
    if ds_mid is not None and ds_mid in chosen and ds_mid != ds_min and ds_mid != ds_max:
        ordered.append(ds_mid)
    if ds_max in chosen and ds_max != ds_min:
        ordered.append(ds_max)

    for ds in chosen:
        if ds not in ordered:
            ordered.append(ds)

    return ordered[:3]


def plot_traj_3_in_one(
    data_dir="./traj_result_final",
    out_pdf="./pdf/traj_3_in_one.pdf",
    threshold=20000
):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data dir not found: {data_dir}")

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)

    items = collect_datasets(data_dir)  # (ds, n)
    selected = choose_three(items, threshold=threshold)

    # methods only from selected datasets
    all_methods = collect_all_methods(data_dir, selected)
    all_methods = ordered_methods(all_methods)
    method_colors = make_method_colors(all_methods)

    # 1x3 layout
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), squeeze=True)

    legend_handles = {}

    for ax, ds in zip(axes, selected):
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

            (line,) = ax.plot(x, y, linewidth=1.8, color=color, label=label)
            plotted_any = True

            if label not in legend_handles:
                legend_handles[label] = line

        n = extract_node_count(ds)
        title = simplify_dataset_name(ds)
        if n is not None:
            title = f"{title} (n={n})"
        ax.set_title(title, fontsize=11)

        ax.set_xlim(0, 1)
        ax.set_xlabel("ratio", fontsize=10)
        ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)

        if ax is axes[0]:
            ax.set_ylabel("polar_index", fontsize=10)
        else:
            ax.set_ylabel("")

        if not plotted_any:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=10)

    # global legend at top with enforced ordering
    if legend_handles:
        labels = ordered_methods(list(legend_handles.keys()))
        handles = [legend_handles[l] for l in labels if l in legend_handles]
        fig.legend(
            handles, labels,
            loc="upper center",
            ncol=min(6, max(1, len(labels))),
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.5, 1.05)
        )

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    name2n = {ds: n for ds, n in items}
    print("[DONE] traj_3_in_one")
    print("  data_dir:", os.path.abspath(data_dir))
    print("  out_pdf :", os.path.abspath(out_pdf))
    print("  selected datasets:")
    for ds in selected:
        print(f"    - {ds}   (n={name2n.get(ds)})")


if __name__ == "__main__":
    plot_traj_3_in_one(
        data_dir="./traj_result_final",
        out_pdf="./pdf/traj_3_in_one.pdf",
        threshold=15000
    )