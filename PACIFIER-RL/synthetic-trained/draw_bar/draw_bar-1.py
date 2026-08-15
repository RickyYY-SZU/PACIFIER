#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import colors as mcolors


DEFAULT_TASK_DIRS = [
    "ME", "ME-cost", "MI", "MI-cost",
    "MI-continuous", "ME-continuous", "node_removal"
]


def find_mean_std_csv(task_dir: str):
    mean_candidates = sorted(glob.glob(os.path.join(task_dir, "bar_wide_mean_*.csv")))
    if not mean_candidates:
        return None, None

    mean_csv = mean_candidates[0]
    suffix = os.path.basename(mean_csv).replace("bar_wide_mean_", "")
    std_csv = os.path.join(task_dir, f"bar_wide_std_{suffix}")
    if not os.path.isfile(std_csv):
        return mean_csv, None
    return mean_csv, std_csv


def load_wide_csv(path: str):
    df = pd.read_csv(path)
    if "method" not in df.columns:
        raise ValueError(f"'method' column not found in {path}")
    df = df.set_index("method")
    df.columns = [str(c) for c in df.columns]
    df.index = [str(i).strip() for i in df.index]
    return df


def _to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    把空字符串 / 非数字安全转成 NaN，避免 astype(float) 直接报错
    """
    out = df.copy()
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def ordered_methods(methods):
    """
    方法顺序稍微整理一下：
    - 普通方法按字母序
    - PACIFIER-Greedy / PACIFIER-RL 固定放最后，便于视觉突出
    """
    methods = [str(m).strip() for m in methods]

    pinned_last = ["PACIFIER-RL"] if "PACIFIER-RL" in methods else []
    pinned_second_last = ["PACIFIER-Greedy"] if "PACIFIER-Greedy" in methods else []

    pinned = set(pinned_last + pinned_second_last)
    core = sorted([m for m in methods if m not in pinned])

    tail = []
    if pinned_second_last:
        tail += pinned_second_last
    if pinned_last:
        tail += pinned_last

    return core + tail


def lighten_color(color, amount=0.10):
    rgb = np.array(mcolors.to_rgb(color))
    white = np.array([1.0, 1.0, 1.0])
    return tuple((1 - amount) * rgb + amount * white)


def darken_color(color, amount=0.25):
    rgb = np.array(mcolors.to_rgb(color))
    return tuple((1 - amount) * rgb)


def get_method_palette(methods):
    """
    普通方法用 tab20，PACIFIER 系列单独高亮
    """
    base = list(plt.get_cmap("tab20").colors)
    palette = {}

    non_pac = [m for m in methods if not m.startswith("PACIFIER")]
    for i, m in enumerate(non_pac):
        palette[m] = lighten_color(base[i % len(base)], amount=0.06)

    if "PACIFIER-Greedy" in methods:
        palette["PACIFIER-Greedy"] = "#f4a261"
    if "PACIFIER-RL" in methods:
        palette["PACIFIER-RL"] = "#d1495b"

    return palette


def plot_grouped_bar(mean_df: pd.DataFrame,
                     std_df: pd.DataFrame,
                     title: str,
                     out_pdf: str,
                     out_png: str,
                     use_abs: bool):
    # 列和行对齐
    mean_df = _to_numeric(mean_df)
    std_df = _to_numeric(std_df) if std_df is not None else None

    methods = ordered_methods(list(mean_df.index))
    ranges = list(mean_df.columns)

    mean_df = mean_df.reindex(index=methods, columns=ranges)
    if std_df is None:
        std_df = pd.DataFrame(0.0, index=methods, columns=ranges)
    else:
        std_df = std_df.reindex(index=methods, columns=ranges).fillna(0.0)

    # 可选取绝对值
    if use_abs:
        mean_df = mean_df.abs()
        std_df = std_df.abs()

    mean = mean_df.values.astype(float)
    std = std_df.values.astype(float)

    n_ranges = len(ranges)
    n_methods = len(methods)

    x = np.arange(n_ranges)
    group_width = 0.82
    width = group_width / max(n_methods, 1)
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * width

    fig_w = max(10.5, 0.85 * n_ranges + 4.0)
    fig_h = 5.8 if n_methods <= 8 else 6.3
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # 预留顶部空间，避免标题和 legend 重叠
    fig.subplots_adjust(top=0.80, bottom=0.18, left=0.08, right=0.98)

    ax.set_facecolor("#fbfbfd")
    fig.patch.set_facecolor("white")

    palette = get_method_palette(methods)

    # y 轴范围
    finite_mean = mean[np.isfinite(mean)]
    finite_std = std[np.isfinite(std)]

    if finite_mean.size == 0:
        y_min, y_max = 0.0, 1.0
    else:
        lower = np.nanmin(mean - std)
        upper = np.nanmax(mean + std)
        y_min = min(0.0, float(lower))
        y_max = float(upper)

        if np.isclose(y_min, y_max):
            y_max = y_min + 1.0

    pad = 0.08 * (y_max - y_min if y_max > y_min else 1.0)
    ax.set_ylim(y_min - 0.02 * pad, y_max + pad)

    # 绘图
    legend_handles = []
    for i, m in enumerate(methods):
        face = palette[m]
        edge = darken_color(face, amount=0.28)
        is_pacifier = m.startswith("PACIFIER")

        bars = ax.bar(
            x + offsets[i],
            mean[i],
            width=width * 0.94,
            yerr=std[i],
            capsize=2.5,
            label=m,
            color=face,
            edgecolor=edge,
            linewidth=1.5 if is_pacifier else 0.9,
            alpha=0.97 if is_pacifier else 0.88,
            error_kw={
                "elinewidth": 1.0,
                "ecolor": "#666666",
                "capthick": 1.0,
                "alpha": 0.9
            },
            zorder=3
        )

        if is_pacifier:
            for rect in bars:
                rect.set_hatch("//")

        legend_handles.append(
            Patch(
                facecolor=face,
                edgecolor=edge,
                linewidth=1.5 if is_pacifier else 0.9,
                hatch="//" if is_pacifier else None,
                label=m,
                alpha=0.97 if is_pacifier else 0.88
            )
        )

    # 坐标轴
    ax.set_xticks(x)
    ax.set_xticklabels(ranges, rotation=0, fontsize=10)
    ax.tick_params(axis="x", pad=6)

    ylabel = "Absolute Score (%)" if use_abs else "Score (%)"
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlabel("Range", fontsize=12)
    ax.set_title(title + (" (abs)" if use_abs else ""),
                 fontsize=15, fontweight="bold", pad=8, y=1.01)

    # 网格和边框
    ax.grid(axis="y", linestyle="--", linewidth=0.75, alpha=0.35, zorder=0)
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#d0d0d0")
    ax.spines["bottom"].set_color("#d0d0d0")

    # 图例：上移，避免和标题重叠
    legend = ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=min(6, max(1, n_methods)),
        fontsize=9,
        frameon=False,
        title="Method",
        borderaxespad=0.0,
        columnspacing=1.3,
        handletextpad=0.6
    )
    plt.setp(legend.get_title(), fontsize=10, fontweight="bold")

    for txt in legend.get_texts():
        if txt.get_text().startswith("PACIFIER"):
            txt.set_fontweight("bold")
            txt.set_color("#9b2226")

    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_root", type=str, default="./csv",
                    help="Root folder containing task subfolders.")
    ap.add_argument("--out_dir", type=str, default="./pictures",
                    help="Where to save plots.")
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="Task subfolder names, default: ME ME-cost MI MI-cost ...")
    ap.add_argument("--abs", action="store_true",
                    help="Convert mean/std to absolute values before plotting.")
    args = ap.parse_args()

    tasks = args.tasks if args.tasks else DEFAULT_TASK_DIRS
    os.makedirs(args.out_dir, exist_ok=True)

    for task in tasks:
        task_dir = os.path.join(args.csv_root, task)
        if not os.path.isdir(task_dir):
            print(f"[SKIP] task dir not found: {task_dir}")
            continue

        mean_csv, std_csv = find_mean_std_csv(task_dir)
        if mean_csv is None:
            print(f"[SKIP] no mean csv found under: {task_dir}")
            continue
        if std_csv is None:
            print(f"[WARN] std csv not found for mean csv: {mean_csv} (will plot without error bars)")

        mean_df = load_wide_csv(mean_csv)
        std_df = load_wide_csv(std_csv) if std_csv else None

        out_pdf = os.path.join(args.out_dir, f"bars_{task}.pdf")
        out_png = os.path.join(args.out_dir, f"bars_{task}.png")

        title = f"Synthetic ({task})"
        plot_grouped_bar(mean_df, std_df, title, out_pdf, out_png, use_abs=args.abs)

        print(f"[OK] {task}:")
        print(f"     mean: {mean_csv}")
        if std_csv:
            print(f"     std : {std_csv}")
        print(f"     abs : {args.abs}")
        print(f"     out : {out_png} / {out_pdf}")


if __name__ == "__main__":
    main()