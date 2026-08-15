#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Hard clean: remove ALL PACIFIER folders under ./traj_result.

Assumed layout:
  ./traj_result/<dataset_name>/PACIFIER/...

Behavior:
  - Delete ./traj_result/<dataset>/PACIFIER for ALL datasets if exists.
  - If after deletion a dataset folder becomes empty, delete the dataset folder too.
  - No CLI arguments. Just run:
      python clean_traj_result.py
"""

import os
import shutil

ROOT = "./traj_result"
METHOD = "PACIFIER"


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


def is_dir_empty(path: str) -> bool:
    try:
        return os.path.isdir(path) and (len(os.listdir(path)) == 0)
    except Exception:
        return False


def main():
    root = ROOT
    method = METHOD

    if not os.path.isdir(root):
        print(f"[WARN] root not found: {os.path.abspath(root)}")
        return

    datasets = list_datasets(root)
    if not datasets:
        print(f"[WARN] no dataset folders under: {os.path.abspath(root)}")
        return

    removed_method_dirs = 0
    removed_empty_ds_dirs = 0

    print(f"[INFO] root  : {os.path.abspath(root)}")
    print(f"[INFO] action: delete all '{method}' folders under each dataset\n")

    for ds in datasets:
        ds_dir = os.path.join(root, ds)
        method_dir = os.path.join(ds_dir, method)

        # 1) delete PACIFIER folder if exists
        if os.path.isdir(method_dir):
            shutil.rmtree(method_dir)
            removed_method_dirs += 1
            print(f"[OK ] removed: {method_dir}")
        else:
            # 不存在就跳过，不算错误
            print(f"[SKIP] not found: {method_dir}")

        # 2) if dataset folder becomes empty, delete dataset folder too
        if is_dir_empty(ds_dir):
            shutil.rmtree(ds_dir)
            removed_empty_ds_dirs += 1
            print(f"[OK ] removed empty dataset dir: {ds_dir}")

    print("\n[DONE] cleanup finished.")
    print(f"       removed method dirs : {removed_method_dirs}")
    print(f"       removed empty datasets: {removed_empty_ds_dirs}")


if __name__ == "__main__":
    main()
