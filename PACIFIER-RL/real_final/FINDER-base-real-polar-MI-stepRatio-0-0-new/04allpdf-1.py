#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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


def collect_methods_and_datasets(data_dir: str):
    datasets = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])
    all_methods = set()
    for ds in datasets:
        ds_path = os.path.join(data_dir, ds)
        methods = [
            m for m in os.listdir(ds_path)
            if os.path.isdir(os.path.join(ds_path, m))
        ]
        all_methods.update(methods)
    return datasets, sorted(all_methods)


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


def simplify_dataset_name(name: str) -> str:
    # follow_2111_good -> follow_good
    parts = [p for p in str(name).split("_") if not p.isdigit()]
    return "_".join(parts) if parts else str(name)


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
    non_pac = [m for m in all_methods if m not in ("PACIFIER-RL", "PACIFIER-Greedy")]

    for i, m in enumerate(non_pac):
        method_colors[m] = palette[i % len(palette)]

    method_colors["PACIFIER-RL"] = "#d62728"      # 深红
    method_colors["PACIFIER-Greedy"] = "#1f77b4"  # 蓝
    method_colors["PACIFIER"] = "#d62728"         # 兼容旧命名
    method_colors["finder"] = "#d62728"           # 兼容旧命名

    return method_colors


def get_method_style(method_name: str, fallback_color: str):
    """
    PACIFIER-RL 最突出，PACIFIER-Greedy 次突出，其他 baseline 更克制
    """
    if method_name in ("PACIFIER-RL", "PACIFIER", "finder"):
        return {
            "color": "#d62728",
            "linewidth": 2.6,
            "linestyle": "-",
            "alpha": 0.98,
            "zorder": 5,
        }
    elif method_name == "PACIFIER-Greedy":
        return {
            "color": "#1f77b4",
            "linewidth": 2.3,
            "linestyle": "--",
            "alpha": 0.96,
            "zorder": 4,
        }
    else:
        return {
            "color": fallback_color,
            "linewidth": 1.6,
            "linestyle": "-",
            "alpha": 0.82,
            "zorder": 2,
        }


def beautify_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.6)
    ax.tick_params(axis="both", which="major", labelsize=8.5, width=0.8, length=3.5)
    ax.set_facecolor("white")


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

    all_methods_ordered = ordered_methods(all_methods)
    method_colors = make_method_colors(all_methods_ordered)

    n = len(datasets)
    rows = math.ceil(n / cols)

    # 比原版更适合论文拼图
    fig_w = cols * 4.4
    fig_h = rows * 3.3

    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h), squeeze=False)
    legend_handles = {}

    for i, ds in enumerate(datasets):
        r = i // cols
        c = i % cols
        ax = axes[r][c]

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

            label = method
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
                label=label
            )

            plotted_any = True
            local_ymax = max(local_ymax, float(np.max(y)))

            if label not in legend_handles:
                legend_handles[label] = line

        beautify_axes(ax)

        ax.set_title(simplify_dataset_name(ds), fontsize=10.5, fontweight="bold", pad=6)
        ax.set_xlim(0, 1)

        if plotted_any and local_ymax > 0:
            ax.set_ylim(0, local_ymax * 1.08)

        if c == 0:
            ax.set_ylabel("Polarization Index", fontsize=9.5, fontweight="semibold")
        else:
            ax.set_ylabel("")

        if r == rows - 1:
            ax.set_xlabel("Intervention Ratio", fontsize=9.5, fontweight="semibold")
        else:
            ax.set_xlabel("")

        if not plotted_any:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=9)
            ax.set_axis_on()

    # 多余子图关掉
    for j in range(n, rows * cols):
        rr = j // cols
        cc = j % cols
        axes[rr][cc].axis("off")

    # 全局 legend
    if legend_handles:
        labels = ordered_methods(list(legend_handles.keys()))
        handles = [legend_handles[k] for k in labels]

        legend = fig.legend(
            handles, labels,
            loc="upper center",
            ncol=min(5, max(1, len(labels))),
            frameon=True,
            fancybox=True,
            framealpha=0.95,
            edgecolor="#dddddd",
            fontsize=9.2,
            bbox_to_anchor=(0.5, 1.02),
            columnspacing=1.2,
            handlelength=2.6,
            handletextpad=0.6,
        )
        legend.get_frame().set_linewidth(0.8)

    plt.subplots_adjust(
        left=0.07,
        right=0.985,
        bottom=0.07,
        top=0.88,
        wspace=0.22,
        hspace=0.34
    )

    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print("[DONE]")
    print("  data_dir:", os.path.abspath(data_dir))
    print("  datasets:", len(datasets))
    print("  out_pdf :", os.path.abspath(out_pdf))


if __name__ == "__main__":
    plot_all_traj_in_one(
        data_dir="./traj_result_final",
        out_pdf="./pdf/traj_all_in_one.pdf",
        cols=3
    )