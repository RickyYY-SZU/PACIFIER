#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import argparse
import pandas as pd
import numpy as np


DEFAULT_TASK_DIRS = [
    "ME", "ME-cost", "MI", "MI-cost",
    "MI-continuous", "ME-continuous", "node_removal"
]


def find_mean_csv(task_dir: str):
    candidates = sorted(glob.glob(os.path.join(task_dir, "bar_wide_mean_*.csv")))
    return candidates[0] if candidates else None


def load_wide_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "method" not in df.columns:
        raise ValueError(f"'method' column not found in {path}")

    df = df.set_index("method")
    df.columns = [str(c).strip() for c in df.columns]
    df.index = [str(i).strip() for i in df.index]

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def is_pacifier(method: str) -> bool:
    return str(method).strip().startswith("PACIFIER")


def rel_improve_lower_is_better(score, baseline):
    if pd.isna(score) or pd.isna(baseline):
        return np.nan
    if np.isclose(baseline, 0.0):
        return np.nan
    return (baseline - score) / abs(baseline) * 100.0


def analyze_task_average_buckets(task: str, df: pd.DataFrame):
    method_avg = df.mean(axis=1, skipna=True).dropna()

    pac_methods = [m for m in method_avg.index if is_pacifier(m)]
    non_methods = [m for m in method_avg.index if not is_pacifier(m)]

    if not pac_methods or not non_methods:
        return None

    pac_avg = method_avg.loc[pac_methods]
    non_avg = method_avg.loc[non_methods].sort_values(ascending=True)

    pac_best_method = pac_avg.idxmin()
    pac_best_score = pac_avg.min()

    non_best_method = non_avg.index[0]
    non_best_score = non_avg.iloc[0]

    non_second_method = non_avg.index[1] if len(non_avg) >= 2 else None
    non_second_score = non_avg.iloc[1] if len(non_avg) >= 2 else np.nan

    return {
        "task": task,
        "pac_best_method": pac_best_method,
        "pac_avg_score": pac_best_score,
        "non_best_method": non_best_method,
        "non_best_avg_score": non_best_score,
        "non_second_method": non_second_method,
        "non_second_avg_score": non_second_score,
        "pac_over_non_best_pct": rel_improve_lower_is_better(pac_best_score, non_best_score),
        "pac_over_non_second_pct": rel_improve_lower_is_better(pac_best_score, non_second_score),
    }


def analyze_rl_vs_greedy_by_bucket(task: str, df: pd.DataFrame):
    if "PACIFIER-RL" not in df.index or "PACIFIER-Greedy" not in df.index:
        return []

    records = []

    for bucket in df.columns:
        rl = df.loc["PACIFIER-RL", bucket]
        greedy = df.loc["PACIFIER-Greedy", bucket]

        if pd.isna(rl) or pd.isna(greedy):
            continue

        if rl <= greedy:
            better_method = "PACIFIER-RL"
            better_score = rl
            worse_method = "PACIFIER-Greedy"
            worse_score = greedy
        else:
            better_method = "PACIFIER-Greedy"
            better_score = greedy
            worse_method = "PACIFIER-RL"
            worse_score = rl

        records.append({
            "task": task,
            "bucket": bucket,
            "PACIFIER-RL": rl,
            "PACIFIER-Greedy": greedy,
            "better_method": better_method,
            "better_score": better_score,
            "worse_method": worse_method,
            "worse_score": worse_score,
            "best_over_worse_pct": rel_improve_lower_is_better(better_score, worse_score),
        })

    return records


def score_range_for_task(task: str, df: pd.DataFrame):
    scores = df.values.reshape(-1)
    scores = scores[np.isfinite(scores)]

    if scores.size == 0:
        return None

    lower = np.min(scores)
    upper = np.max(scores)
    mean_score = np.mean(scores)
    score_range = upper - lower

    if np.isclose(mean_score, 0.0):
        normalized_range_pct = np.nan
    else:
        normalized_range_pct = score_range / abs(mean_score) * 100.0

    return {
        "task": task,
        "score_lower_bound": lower,
        "score_upper_bound": upper,
        "score_range": score_range,
        "mean_score": mean_score,
        "normalized_range_pct": normalized_range_pct,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_root", type=str, default="./csv")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--abs", action="store_true",
                    help="先对分数取绝对值再比较和统计上下限")
    ap.add_argument("--save_task_avg", type=str, default=None,
                    help="保存第 1 点结果")
    ap.add_argument("--save_rl_greedy", type=str, default=None,
                    help="保存第 2 点逐 bucket 明细")
    ap.add_argument("--save_score_range", type=str, default=None,
                    help="保存第 3 点每个任务的分数上下限")
    args = ap.parse_args()

    tasks = args.tasks if args.tasks else DEFAULT_TASK_DIRS

    task_avg_records = []
    rl_greedy_records = []
    score_range_records = []

    for task in tasks:
        task_dir = os.path.join(args.csv_root, task)

        if not os.path.isdir(task_dir):
            print(f"[SKIP] task dir not found: {task_dir}")
            continue

        mean_csv = find_mean_csv(task_dir)
        if mean_csv is None:
            print(f"[SKIP] no mean csv found under: {task_dir}")
            continue

        df = load_wide_csv(mean_csv)

        if args.abs:
            df = df.abs()

        task_avg = analyze_task_average_buckets(task, df)
        if task_avg is not None:
            task_avg_records.append(task_avg)

        rl_greedy_records.extend(analyze_rl_vs_greedy_by_bucket(task, df))

        score_range = score_range_for_task(task, df)
        if score_range is not None:
            score_range_records.append(score_range)

        print(f"[OK] loaded {task}: {mean_csv}")

    print("\n" + "=" * 90)
    print("1. 每个任务先对所有 bucket 求平均，再比较 PACIFIER vs non-PACIFIER")
    print("=" * 90)

    if task_avg_records:
        task_avg_df = pd.DataFrame(task_avg_records)
        print(task_avg_df.to_string(index=False))

        print("\n所有任务的平均结果：")
        print(
            f"PACIFIER 平均超越 non-PACIFIER best       : "
            f"{task_avg_df['pac_over_non_best_pct'].mean():.6f}%"
        )
        print(
            f"PACIFIER 平均超越 non-PACIFIER second-best: "
            f"{task_avg_df['pac_over_non_second_pct'].mean():.6f}%"
        )

        if args.save_task_avg:
            task_avg_df.to_csv(args.save_task_avg, index=False)
            print(f"\n[SAVED] {args.save_task_avg}")
    else:
        print("No valid PACIFIER vs non-PACIFIER data.")

    print("\n" + "=" * 90)
    print("2. PACIFIER-RL vs PACIFIER-Greedy：每个任务分开统计")
    print("=" * 90)

    if rl_greedy_records:
        rg_df = pd.DataFrame(rl_greedy_records)

        per_task_rg = rg_df.groupby("task").agg(
            min_bucket_improve_pct=("best_over_worse_pct", "min"),
            max_bucket_improve_pct=("best_over_worse_pct", "max"),
            avg_gap_pct=("best_over_worse_pct", "mean"),
        )

        print(per_task_rg.to_string())

        if args.save_rl_greedy:
            rg_df.to_csv(args.save_rl_greedy, index=False)
            print(f"\n[SAVED] {args.save_rl_greedy}")
    else:
        print("No valid PACIFIER-RL vs PACIFIER-Greedy data.")

    print("\n" + "=" * 90)
    print("3. 每个任务分数上下限、区间大小、以及用平均分数归一化后的区间")
    print("=" * 90)

    if score_range_records:
        score_range_df = pd.DataFrame(score_range_records)
        print(score_range_df.to_string(index=False))

        if args.save_score_range:
            score_range_df.to_csv(args.save_score_range, index=False)
            print(f"\n[SAVED] {args.save_score_range}")
    else:
        print("No scores found.")


if __name__ == "__main__":
    main()