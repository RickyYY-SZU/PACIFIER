#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


DEFAULT_TASK_DIRS = ["ME", "ME-cost", "MI", "MI-cost", "MI-continuous", "ME-continuous", "node_removal"]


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
    return df


def _to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    # 把 "" / 非数字 转为 NaN，避免 astype(float) 直接炸
    out = df.copy()
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def plot_grouped_bar(mean_df: pd.DataFrame, std_df: pd.DataFrame, title: str,
                     out_pdf: str, out_png: str, use_abs: bool):
    methods = list(mean_df.index)
    ranges = list(mean_df.columns)

    mean_df = _to_numeric(mean_df)
    std_df = _to_numeric(std_df) if std_df is not None else None

    if std_df is None:
        std_df = mean_df.copy() * 0.0
    else:
        std_df = std_df.reindex(index=methods, columns=ranges)

    # ✅ 扭转为正值（取绝对值）
    if use_abs:
        mean_df = mean_df.abs()
        std_df = std_df.abs()

    mean = mean_df.values.astype(float)
    std = std_df.values.astype(float)

    x = np.arange(len(ranges))
    n_methods = len(methods)
    width = 0.8 / max(n_methods, 1)

    fig, ax = plt.subplots(figsize=(10, 4.2))

    for i, m in enumerate(methods):
        ax.bar(
            x + (i - (n_methods - 1) / 2) * width,
            mean[i],
            width,
            yerr=std[i],
            capsize=2,
            label=m
        )

    ax.set_xticks(x)
    ax.set_xticklabels(ranges, rotation=0)
    ax.set_ylabel("Score (%)")
    ax.set_title(title + (" (abs)" if use_abs else ""))
    ax.legend(ncol=min(4, max(1, n_methods)), fontsize=8, frameon=False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_root", type=str, default="./csv", help="Root folder containing task subfolders.")
    ap.add_argument("--out_dir", type=str, default="./pictures", help="Where to save plots.")
    ap.add_argument("--tasks", nargs="*", default=None, help="Task subfolder names, default: ME ME-cost MI MI-cost")
    ap.add_argument("--abs", action="store_true", help="Convert mean/std to absolute values before plotting.")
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