#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prune ./traj_result datasets that do NOT contain a given method folder (default: PACIFIER).

It will scan:
  ./traj_result/<dataset_name>/<method_name>/

If <method_name> folder is missing under a dataset, delete the whole dataset folder:
  ./traj_result/<dataset_name>/

Examples:
  # 预览（不真删）
  python prune_traj_result_no_method.py --method PACIFIER

  # 真删
  python prune_traj_result_no_method.py --method PACIFIER --yes

  # 自定义 root
  python prune_traj_result_no_method.py --root ./traj_result --method PACIFIER --yes
"""

import os
import argparse
import shutil


def list_datasets(root: str):
    if not os.path.isdir(root):
        return []
    ds = []
    for name in os.listdir(root):
        p = os.path.join(root, name)
        if os.path.isdir(p):
            ds.append(name)
    ds.sort()
    return ds


def rm_dir(path: str, dry_run: bool):
    if not os.path.isdir(path):
        return False
    if dry_run:
        print(f"[DRY] remove dataset dir: {path}")
        return True
    shutil.rmtree(path)
    print(f"[OK ] removed dataset dir: {path}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="./traj_result",
                        help="Root folder, default: ./traj_result")
    parser.add_argument("--method", type=str, default="PACIFIER",
                        help="Keep datasets that have this method folder, e.g., PACIFIER")
    parser.add_argument("--yes", default="yes", action="store_true",
                        help="Actually delete. Without this flag, it is dry-run.")
    args = parser.parse_args()

    root = args.root
    method = args.method
    dry_run = (not args.yes)

    datasets = list_datasets(root)
    if not datasets:
        print(f"[WARN] No dataset folders found under: {os.path.abspath(root)}")
        return

    print(f"[INFO] root  : {os.path.abspath(root)}")
    print(f"[INFO] keep  : datasets WITH method folder '{method}'")
    print(f"[INFO] mode  : {'dry-run' if dry_run else 'DELETE'}")
    print(f"[INFO] found : {len(datasets)} dataset(s)\n")

    to_delete = []
    to_keep = []

    for ds in datasets:
        ds_dir = os.path.join(root, ds)
        method_dir = os.path.join(ds_dir, method)
        if os.path.isdir(method_dir):
            to_keep.append(ds)
        else:
            to_delete.append(ds)

    print(f"[INFO] keep   : {len(to_keep)} dataset(s)")
    print(f"[INFO] delete : {len(to_delete)} dataset(s)\n")

    removed_any = False
    for ds in to_delete:
        ds_dir = os.path.join(root, ds)
        removed_any = rm_dir(ds_dir, dry_run=dry_run) or removed_any

    if not removed_any:
        print("[INFO] Nothing to delete (all datasets have the method folder).")
    else:
        if dry_run:
            print("\n[HINT] Add --yes to actually delete.")
        else:
            print("\n[DONE] Prune finished.")


if __name__ == "__main__":
    main()
