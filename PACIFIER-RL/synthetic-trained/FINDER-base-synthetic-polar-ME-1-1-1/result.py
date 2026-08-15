#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build bar-plot CSVs from ./results/*/synthetic/*_score.txt

Expected score file content (one line):
  12.34±0.56,11.11±0.22, ... (same order as ranges)
(Usually means/std are in "percent" units.)

This script scans (NO special-casing of ./results/synthetic anymore):
  - ./results/<METHOD>_results/synthetic/<cost>_score.txt   -> method = METHOD
  - ./results/<METHOD>/synthetic/<cost>_score.txt           -> method = METHOD

Outputs (under ./results/ by default):
  - bar_wide_mean_<cost>.csv  (rows=method, cols=ranges, values=mean)
  - bar_wide_std_<cost>.csv   (rows=method, cols=ranges, values=std)
  - bar_long_<cost>.csv       (method, range, mean, std)

Modifications:
  - mean/std -> abs()
  - mean/std -> / 100.0

Ordering:
  - Methods sorted alphabetically by default
  - But enforce tail ordering:
      ... , PACIFIER-Greedy (2nd last), PACIFIER-RL (last)
"""

import os
import re
import csv
import argparse
from typing import Dict, List, Tuple, Optional


DEFAULT_ROOT = "./results"
DEFAULT_COST = "random_cost"
DEFAULT_RANGES = ["30-50", "50-100", "100-200", "200-300", "300-400", "400-500"]


def normalize_method_name(folder_name: str) -> str:
    name = folder_name
    if name.endswith("_results"):
        name = name[:-len("_results")]
    return name


def parse_score_line(line: str) -> List[Tuple[float, float]]:
    line = line.strip().rstrip(",")
    if not line:
        return []

    parts = [p.strip() for p in line.split(",") if p.strip()]
    out: List[Tuple[float, float]] = []

    for p in parts:
        if "±" in p:
            a, b = p.split("±", 1)
        elif "+-" in p:
            a, b = p.split("+-", 1)
        else:
            a, b = p, "0"

        try:
            mean = float(a)
            std = float(b)
        except ValueError:
            m = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", p)
            if len(m) >= 2:
                mean, std = float(m[0]), float(m[1])
            elif len(m) == 1:
                mean, std = float(m[0]), 0.0
            else:
                continue

        out.append((mean, std))
    return out


def read_score_file(path: str, ranges: List[str]) -> Optional[Dict[str, Tuple[float, float]]]:
    if not os.path.isfile(path):
        return None

    with open(path, "r", encoding="utf-8") as f:
        line = ""
        for ln in f:
            if ln.strip():
                line = ln.strip()
                break

    pairs = parse_score_line(line)
    if not pairs:
        return None

    if len(pairs) < len(ranges):
        pairs = pairs + [(float("nan"), float("nan"))] * (len(ranges) - len(pairs))
    else:
        pairs = pairs[:len(ranges)]

    return {r: pairs[i] for i, r in enumerate(ranges)}


def find_method_score_files(root: str, cost: str) -> Dict[str, str]:
    """
    Scan:
      ./results/<METHOD*>/synthetic/<cost>_score.txt
    No more special-casing of ./results/synthetic/<cost>_score.txt.
    """
    mapping: Dict[str, str] = {}
    cost_file = f"{cost}_score.txt"

    if not os.path.isdir(root):
        return mapping

    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if not os.path.isdir(p):
            continue
        if name == "synthetic":
            # ignore legacy flat folder if it exists
            continue

        method = normalize_method_name(name)

        candidate = os.path.join(p, "synthetic", cost_file)
        if os.path.isfile(candidate):
            mapping[method] = candidate

    return mapping


def ordered_methods(methods: List[str]) -> List[str]:
    """
    Default: alphabetical
    Enforced tail order:
      ... , PACIFIER-Greedy (2nd last), PACIFIER-RL (last)

    Notes:
      - If only one of them exists, only that one is pinned at the end.
      - Other PACIFIER-* (if any) are treated as normal methods (alphabetical).
    """
    pinned_tail = ["PACIFIER-Greedy", "PACIFIER-RL"]
    mset = set(methods)

    # Remove pinned if present
    core = [m for m in methods if m not in pinned_tail]
    core_sorted = sorted(core)

    tail = [m for m in pinned_tail if m in mset]
    return core_sorted + tail


def write_wide_csv(path: str, ranges: List[str], data: Dict[str, Dict[str, float]]):
    methods = ordered_methods(list(data.keys()))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method"] + ranges)
        for m in methods:
            w.writerow([m] + [data[m].get(r, "") for r in ranges])


def write_long_csv(path: str, ranges: List[str],
                   mean_data: Dict[str, Dict[str, float]],
                   std_data: Dict[str, Dict[str, float]]):
    methods = ordered_methods(sorted(set(mean_data.keys()) | set(std_data.keys())))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "range", "mean", "std"])
        for m in methods:
            for r in ranges:
                w.writerow([m, r, mean_data.get(m, {}).get(r, ""), std_data.get(m, {}).get(r, "")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", type=str, default=DEFAULT_COST, help="Cost type (default: random_cost)")
    ap.add_argument("--root", type=str, default=DEFAULT_ROOT, help="Results root dir (default: ./results)")
    ap.add_argument("--ranges", nargs="*", default=None, help="Ranges order (default: 30-50 ... 400-500)")
    args = ap.parse_args()

    root = args.root
    ranges = args.ranges if args.ranges else DEFAULT_RANGES

    os.makedirs(root, exist_ok=True)

    method_files = find_method_score_files(root, args.cost)
    if not method_files:
        print(f"[WARN] No score files found under: {os.path.abspath(root)} for cost={args.cost}")
        print("Expected patterns:")
        print(f"  {os.path.join(root,'<METHOD>_results','synthetic',args.cost+'_score.txt')}")
        print(f"  {os.path.join(root,'<METHOD>','synthetic',args.cost+'_score.txt')}")
        return

    mean_wide: Dict[str, Dict[str, float]] = {}
    std_wide: Dict[str, Dict[str, float]] = {}

    for method, fp in method_files.items():
        parsed = read_score_file(fp, ranges=ranges)
        if not parsed:
            print(f"[SKIP] {method}: cannot parse file: {fp}")
            continue

        # ✅ abs + /100
        mean_wide[method] = {r: round(abs(parsed[r][0]) / 100.0, 8) for r in ranges}
        std_wide[method]  = {r: round(abs(parsed[r][1]) / 100.0, 8) for r in ranges}

        print(f"[OK] {method}: {fp}")

    mean_csv = os.path.join(root, f"bar_wide_mean_{args.cost}.csv")
    std_csv  = os.path.join(root, f"bar_wide_std_{args.cost}.csv")
    long_csv = os.path.join(root, f"bar_long_{args.cost}.csv")

    write_wide_csv(mean_csv, ranges, mean_wide)
    write_wide_csv(std_csv, ranges, std_wide)
    write_long_csv(long_csv, ranges, mean_wide, std_wide)

    print("\n[DONE] Wrote:")
    print("  -", os.path.abspath(mean_csv))
    print("  -", os.path.abspath(std_csv))
    print("  -", os.path.abspath(long_csv))


if __name__ == "__main__":
    main()