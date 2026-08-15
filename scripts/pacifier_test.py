#!/usr/bin/env python
"""PACIFIER testing/evaluation entry-point wrapper."""

from __future__ import print_function

import argparse
import json
import os
import subprocess
import sys


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "experiments.json")


def load_config(path):
    with open(path, "r") as f:
        return json.load(f)["experiments"]


def experiment_key(args):
    return "%s.%s.%s" % (args.pipeline, args.dataset, args.experiment)


def list_experiments(experiments):
    for key in sorted(experiments):
        methods = ", ".join(sorted(experiments[key].get("tests", {})))
        print("%s: %s" % (key, methods))


def main():
    parser = argparse.ArgumentParser(description="Run PACIFIER evaluation for a configured experiment.")
    parser.add_argument("--pipeline", choices=["greedy", "rl"], help="PACIFIER pipeline.")
    parser.add_argument("--dataset", choices=["synthetic", "real"], help="Dataset family.")
    parser.add_argument("--experiment", choices=["MI", "ME", "node_removal"], help="Experiment type.")
    parser.add_argument("--method", default="pacifier", help="Evaluation script alias from the config.")
    parser.add_argument("--python", default=sys.executable, help="Python executable used for the legacy script.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Experiment config JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved command without running it.")
    parser.add_argument("--list", action="store_true", help="List configured experiments and methods.")
    args = parser.parse_args()

    experiments = load_config(args.config)
    if args.list:
        list_experiments(experiments)
        return 0

    if not (args.pipeline and args.dataset and args.experiment):
        parser.error("--pipeline, --dataset, and --experiment are required unless --list is used")

    key = experiment_key(args)
    if key not in experiments:
        parser.error("Unknown experiment key: %s" % key)

    entry = experiments[key]
    tests = entry.get("tests", {})
    if args.method not in tests:
        parser.error("Unknown method '%s' for %s. Available: %s" % (args.method, key, ", ".join(sorted(tests))))

    workdir = os.path.join(ROOT, entry["path"])
    script = tests[args.method]
    command = [args.python, script]

    print("Experiment: %s" % key)
    print("Method: %s" % args.method)
    print("Working directory: %s" % workdir)
    print("Command: %s" % " ".join(command))

    if args.dry_run:
        return 0

    return subprocess.call(command, cwd=workdir)


if __name__ == "__main__":
    sys.exit(main())
