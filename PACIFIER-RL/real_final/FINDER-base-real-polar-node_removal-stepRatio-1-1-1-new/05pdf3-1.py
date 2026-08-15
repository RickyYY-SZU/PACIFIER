#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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
    datasets = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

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
    baseline 在前，PACIFIER-Greedy 倒二，PACIFIER-RL 倒一
    兼容旧命名：PACIFIER / finder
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
    """
    更适合论文的柔和配色。
    PACIFIER 系列固定高亮。
    """
    palette = [
        "#4c78a8", "#f58518", "#54a24b", "#e45756",
        "#72b7b2", "#b279a2", "#ff9da6", "#9d755d",
        "#bab0ac", "#8c8c8c", "#2f4b7c", "#a05195",
        "#665191", "#d45087", "#f95d6a", "#ffa600"
    ]

    method_colors = {}
    non_pac = [m for m in all_methods if m not in ("PACIFIER-RL", "PACIFIER-Greedy", "PACIFIER", "finder")]

    for i, m in enumerate(non_pac):
        method_colors[m] = palette[i % len(palette)]

    method_colors["PACIFIER-RL"] = "#d62728"      # 深红
    method_colors["PACIFIER-Greedy"] = "#1f77b4"  # 蓝
    method_colors["PACIFIER"] = "#d62728"         # 兼容旧命名
    method_colors["finder"] = "#d62728"           # 兼容旧命名

    return method_colors


def get_method_style(method_name: str, fallback_color: str):
    """
    PACIFIER-RL 最突出，PACIFIER-Greedy 次突出，baseline 更克制
    """
    if method_name in ("PACIFIER-RL", "PACIFIER", "finder"):
        return {
            "color": "#d62728",
            "linewidth": 2.9,
            "linestyle": "-",
            "alpha": 0.98,
            "zorder": 5,
        }
    elif method_name == "PACIFIER-Greedy":
        return {
            "color": "#1f77b4",
            "linewidth": 2.5,
            "linestyle": "--",
            "alpha": 0.96,
            "zorder": 4,
        }
    else:
        return {
            "color": fallback_color,
            "linewidth": 1.8,
            "linestyle": "-",
            "alpha": 0.82,
            "zorder": 2,
        }


def beautify_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)

    ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.65)
    ax.tick_params(axis="both", which="major", labelsize=9, width=0.8, length=3.5)
    ax.set_facecolor("white")


def choose_three(items, threshold=20000):
    """
    选择 3 个数据集：
      1. 节点数最小
      2. 小于 threshold 的数据集中，节点数最大的那个
      3. 节点数最大

    返回顺序固定为：
      [min, max_under_threshold, max]
    """
    if not items:
        raise RuntimeError("No datasets with numeric node-count found in folder names.")

    items_sorted = sorted(items, key=lambda t: t[1])

    # 1) 最小
    ds_min, n_min = items_sorted[0]

    # 2) 最大
    ds_max, n_max = items_sorted[-1]

    # 3) 两万以下最大的
    under = [it for it in items_sorted if it[1] < threshold]
    if not under:
        raise RuntimeError(f"No dataset found with node count < {threshold}.")
    ds_under_max, n_under_max = under[-1]

    # 去重后保持目标顺序
    selected = []
    for ds in [ds_min, ds_under_max, ds_max]:
        if ds not in selected:
            selected.append(ds)

    # 如果出现重复，补齐成 3 个
    if len(selected) < 3:
        for ds, _ in items_sorted:
            if ds not in selected:
                selected.append(ds)
            if len(selected) == 3:
                break

    if len(selected) < 3:
        raise RuntimeError(f"Unable to choose 3 unique datasets. Only got: {selected}")

    return selected


def plot_traj_3_in_one(
    data_dir="./traj_result_final",
    out_pdf="./pdf/traj_3_in_one.pdf",
    threshold=20000
):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data dir not found: {data_dir}")

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)

    items = collect_datasets(data_dir)
    selected = choose_three(items, threshold=threshold)

    all_methods = collect_all_methods(data_dir, selected)
    all_methods = ordered_methods(all_methods)
    method_colors = make_method_colors(all_methods)

    # 正文主图尺寸
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9), squeeze=True)

    legend_handles = {}

    for ax, ds in zip(axes, selected):
        ds_path = os.path.join(data_dir, ds)
        methods = [
            m for m in os.listdir(ds_path)
            if os.path.isdir(os.path.join(ds_path, m))
        ]
        methods = ordered_methods(methods)

        plotted_any = False
        local_ymax = 0.0

        for method in methods:
            traj_file = os.path.join(ds_path, method, "traj.csv")
            if not os.path.isfile(traj_file):
                continue

            x, y = read_traj_csv(traj_file)
            if x.size == 0:
                continue

            fallback_color = method_colors.get(method, "#666666")
            style = get_method_style(method, fallback_color)

            (line,) = ax.plot(
                x, y,
                linewidth=style["linewidth"],
                color=style["color"],
                linestyle=style["linestyle"],
                alpha=style["alpha"],
                zorder=style["zorder"],
                solid_capstyle="round",
                label=method
            )

            plotted_any = True
            local_ymax = max(local_ymax, float(np.max(y)))

            if method not in legend_handles:
                legend_handles[method] = line

        beautify_axes(ax)

        n = extract_node_count(ds)
        title = simplify_dataset_name(ds)
        if n is not None:
            title = f"{title} (n={n})"

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlim(0, 1)

        if plotted_any and local_ymax > 0:
            ax.set_ylim(0, local_ymax * 1.08)

        ax.set_xlabel("Intervention Ratio", fontsize=10.2, fontweight="semibold")
        if ax is axes[0]:
            ax.set_ylabel("Polarization Index", fontsize=10.2, fontweight="semibold")
        else:
            ax.set_ylabel("")

        if not plotted_any:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=10)

    if legend_handles:
        labels = ordered_methods(list(legend_handles.keys()))
        handles = [legend_handles[l] for l in labels if l in legend_handles]

        legend = fig.legend(
            handles, labels,
            loc="upper center",
            ncol=min(5, max(1, len(labels))),
            frameon=True,
            fancybox=True,
            framealpha=0.95,
            edgecolor="#dddddd",
            fontsize=9.3,
            bbox_to_anchor=(0.5, 1.03),
            columnspacing=1.25,
            handlelength=2.6,
            handletextpad=0.6,
        )
        legend.get_frame().set_linewidth(0.8)

    plt.subplots_adjust(
        left=0.065,
        right=0.99,
        bottom=0.14,
        top=0.80,
        wspace=0.20
    )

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
        threshold=20000
    )