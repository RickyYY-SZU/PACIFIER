#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import pandas as pd


def extract_node_count(dataset):
    for p in str(dataset).split("_"):
        if p.isdigit():
            return int(p)
    return None


def choose_three_datasets(datasets, threshold=20000):
    items = sorted(
        [(d, extract_node_count(d)) for d in datasets if extract_node_count(d) is not None],
        key=lambda x: x[1]
    )
    if not items:
        return []

    under = [x for x in items if x[1] < threshold]
    candidates = [items[0][0], under[-1][0] if under else items[0][0], items[-1][0]]

    selected = []
    for d in candidates:
        if d not in selected:
            selected.append(d)

    for d, _ in items:
        if len(selected) >= 3:
            break
        if d not in selected:
            selected.append(d)

    return selected[:3]


def unify_method_name(method):
    return "PACIFIER-RL" if method in ("PACIFIER", "finder") else method


def is_pacifier(method):
    return unify_method_name(method).startswith("PACIFIER")


def read_traj_csv(path):
    df = pd.read_csv(path, header=None)
    x_col, y_col = (1, 2) if df.shape[1] >= 3 else (0, 1)

    x = pd.to_numeric(df.iloc[:, x_col], errors="coerce")
    y = pd.to_numeric(df.iloc[:, y_col], errors="coerce")
    mask = x.notna() & y.notna()

    x = x[mask].to_numpy(float)
    y = y[mask].to_numpy(float)

    if len(x) == 0:
        return None, None

    order = np.argsort(x)
    return x[order], y[order]


def rel_improve_lower_is_better(score, baseline):
    if pd.isna(score) or pd.isna(baseline) or np.isclose(baseline, 0.0):
        return np.nan
    return (baseline - score) / abs(baseline) * 100.0


def collect_all(data_dir):
    records = []
    curves = {}

    for dataset in sorted(os.listdir(data_dir)):
        dataset_dir = os.path.join(data_dir, dataset)
        if not os.path.isdir(dataset_dir):
            continue

        curves[dataset] = {}

        for raw_method in sorted(os.listdir(dataset_dir)):
            traj_file = os.path.join(dataset_dir, raw_method, "traj.csv")
            if not os.path.isfile(traj_file):
                continue

            x, y = read_traj_csv(traj_file)
            if x is None:
                continue

            method = unify_method_name(raw_method)
            auc = np.trapz(y, x)

            records.append({
                "dataset": dataset,
                "method": method,
                "auc": auc,
            })
            curves[dataset][method] = (x, y)

    if not records:
        return pd.DataFrame(), curves

    auc_table = pd.DataFrame(records).pivot_table(
        index="dataset",
        columns="method",
        values="auc",
        aggfunc="min"
    )

    return auc_table, curves


def analyze_pacifier_vs_nonpacifier(name, auc_table):
    if auc_table.empty:
        print(f"{name}: empty")
        return

    pac_cols = [c for c in auc_table.columns if is_pacifier(c)]
    non_cols = [c for c in auc_table.columns if not is_pacifier(c)]

    if not pac_cols or len(non_cols) < 2:
        print(f"{name}: insufficient methods")
        return

    pacifier_series = auc_table[pac_cols].min(axis=1, skipna=True)
    pacifier_avg_score = pacifier_series.mean(skipna=True)

    non_avg = auc_table[non_cols].mean(axis=0, skipna=True).dropna().sort_values()
    non_best_method = non_avg.index[0]
    non_best_score = non_avg.iloc[0]
    non_second_method = non_avg.index[1]
    non_second_score = non_avg.iloc[1]

    detail_records = []
    for dataset, row in auc_table.iterrows():
        pac_values = row[pac_cols].dropna()
        non_values = row[non_cols].dropna()

        if pac_values.empty or non_values.empty:
            continue

        detail_records.append({
            "dataset": dataset,
            "pac_best_method": pac_values.idxmin(),
            "non_best_method": non_values.idxmin(),
            "pac_over_non_best_pct": rel_improve_lower_is_better(
                pac_values.min(),
                non_values.min()
            ),
        })

    detail_df = pd.DataFrame(detail_records).dropna(subset=["pac_over_non_best_pct"])

    print(name)
    print(f"datasets: {len(auc_table)}")
    print(
        f"avg_scores: PACIFIER={pacifier_avg_score:.6f}, "
        f"{non_best_method}={non_best_score:.6f}, "
        f"{non_second_method}={non_second_score:.6f}"
    )
    print(
        f"avg_over_best: PACIFIER vs {non_best_method}, "
        f"{rel_improve_lower_is_better(pacifier_avg_score, non_best_score):.6f}%"
    )
    print(
        f"avg_over_second: PACIFIER vs {non_second_method}, "
        f"{rel_improve_lower_is_better(pacifier_avg_score, non_second_score):.6f}%"
    )

    if not detail_df.empty:
        min_row = detail_df.loc[detail_df["pac_over_non_best_pct"].idxmin()]
        max_row = detail_df.loc[detail_df["pac_over_non_best_pct"].idxmax()]

        print(
            f"min_dataset_over_best: {min_row['dataset']}, "
            f"{min_row['pac_best_method']} vs {min_row['non_best_method']}, "
            f"{min_row['pac_over_non_best_pct']:.6f}%"
        )
        print(
            f"max_dataset_over_best: {max_row['dataset']}, "
            f"{max_row['pac_best_method']} vs {max_row['non_best_method']}, "
            f"{max_row['pac_over_non_best_pct']:.6f}%"
        )

    print()


def analyze_all_rl_vs_greedy(auc_table):
    print("2.")
    print("ALL_DATASETS_RL_VS_GREEDY")

    if "PACIFIER-RL" not in auc_table.columns or "PACIFIER-Greedy" not in auc_table.columns:
        print("insufficient methods\n")
        return

    method_avg = auc_table.mean(axis=0, skipna=True)
    rl_avg = method_avg["PACIFIER-RL"]
    greedy_avg = method_avg["PACIFIER-Greedy"]

    records = []
    for dataset, row in auc_table.iterrows():
        rl = row.get("PACIFIER-RL", np.nan)
        greedy = row.get("PACIFIER-Greedy", np.nan)
        if pd.isna(rl) or pd.isna(greedy):
            continue

        records.append({
            "dataset": dataset,
            "pct": rel_improve_lower_is_better(rl, greedy),
        })

    df = pd.DataFrame(records).dropna(subset=["pct"])

    print(f"datasets: {len(df)}")
    print(f"avg_scores: PACIFIER-RL={rl_avg:.6f}, PACIFIER-Greedy={greedy_avg:.6f}")
    print(
        f"avg_rl_over_greedy: PACIFIER-RL vs PACIFIER-Greedy, "
        f"{rel_improve_lower_is_better(rl_avg, greedy_avg):.6f}%"
    )

    if not df.empty:
        mn = df.loc[df["pct"].idxmin()]
        mx = df.loc[df["pct"].idxmax()]
        print(f"min_dataset_rl_over_greedy: {mn['dataset']}, PACIFIER-RL vs PACIFIER-Greedy, {mn['pct']:.6f}%")
        print(f"max_dataset_rl_over_greedy: {mx['dataset']}, PACIFIER-RL vs PACIFIER-Greedy, {mx['pct']:.6f}%")
    print()


def max_abs_traj_distance(x1, y1, x2, y2):
    common_x = np.unique(np.concatenate([x1, x2]))
    common_x = common_x[
        (common_x >= max(x1.min(), x2.min())) &
        (common_x <= min(x1.max(), x2.max()))
    ]

    if len(common_x) == 0:
        return None

    y1i = np.interp(common_x, x1, y1)
    y2i = np.interp(common_x, x2, y2)

    diff = y2i - y1i
    idx = np.argmax(np.abs(diff))

    return common_x[idx], diff[idx]


def analyze_representative_datasets(auc_table, curves, threshold):
    print("3.")
    print("REPRESENTATIVE_DATASETS")

    selected = choose_three_datasets(list(auc_table.index), threshold=threshold)
    pac_cols = [c for c in auc_table.columns if is_pacifier(c)]
    non_cols = [c for c in auc_table.columns if not is_pacifier(c)]

    for dataset in selected:
        row = auc_table.loc[dataset]
        pac = row[pac_cols].dropna()
        non = row[non_cols].dropna().sort_values()

        if pac.empty or len(non) < 2 or dataset not in curves:
            continue

        pac_method = pac.idxmin()
        non_best_method = non.index[0]
        non_second_method = non.index[1]

        all_scores = row.dropna()
        avg_score = all_scores.mean()
        min_score = all_scores.min()
        max_score = all_scores.max()

        print(f"{dataset}: avg_score={avg_score:.6f}, min_score={min_score:.6f}, max_score={max_score:.6f}")

        if pac_method in curves[dataset] and non_best_method in curves[dataset]:
            px, py = curves[dataset][pac_method]
            nx, ny = curves[dataset][non_best_method]
            res = max_abs_traj_distance(px, py, nx, ny)

            if res is not None:
                ratio, gap = res
                print(
                    f"{dataset}: max_traj_distance_best_at={ratio:.6f}, "
                    f"{pac_method} vs {non_best_method}, "
                    f"polar_gap={gap:.6f}"
                )

        if pac_method in curves[dataset] and non_second_method in curves[dataset]:
            px, py = curves[dataset][pac_method]
            sx, sy = curves[dataset][non_second_method]
            res = max_abs_traj_distance(px, py, sx, sy)

            if res is not None:
                ratio, gap = res
                print(
                    f"{dataset}: max_traj_distance_second_at={ratio:.6f}, "
                    f"{pac_method} vs {non_second_method}, "
                    f"polar_gap={gap:.6f}"
                )

    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="./traj_result_final")
    ap.add_argument("--threshold", type=int, default=20000)
    args = ap.parse_args()

    auc_table, curves = collect_all(args.data_dir)

    if auc_table.empty:
        print("[ERROR] no valid traj.csv found")
        return

    with_bomp = []
    without_bomp = []

    for dataset, row in auc_table.iterrows():
        if "BOMP" in row.index and pd.notna(row["BOMP"]):
            with_bomp.append(dataset)
        else:
            without_bomp.append(dataset)

    print("=" * 90)
    print("1.")
    analyze_pacifier_vs_nonpacifier("ALL_DATASETS", auc_table)
    analyze_pacifier_vs_nonpacifier("WITH_BOMP", auc_table.loc[with_bomp])
    analyze_pacifier_vs_nonpacifier("WITHOUT_BOMP", auc_table.loc[without_bomp])

    print("=" * 90)
    analyze_all_rl_vs_greedy(auc_table)

    print("=" * 90)
    analyze_representative_datasets(auc_table, curves, args.threshold)


if __name__ == "__main__":
    main()