# PACIFIER: Pacing Opinion Depolarization via a Unified Graph Learning Framework

Official implementation for the CIKM 2026 paper:

PACIFIER: Pacing Opinion Depolarization via a Unified Graph Learning Framework

PACIFIER is a unified graph learning framework for opinion depolarization under the Friedkin-Johnsen (FJ) opinion dynamics model. The repository contains both greedy and reinforcement-learning based intervention strategies for selecting graph interventions that reduce opinion polarization.

The overall workflow of PACIFIER is illustrated below:

<p align="center">
  <img src="assets/pacifier-workflow.png" width="850">
</p>

PACIFIER formulates opinion depolarization as a graph intervention problem and learns effective intervention policies through graph-based representations, optimization strategies, and reinforcement learning. The framework supports multiple intervention settings, including Moderate Internal (MI), Moderate Expressed (ME), and Node Removal.

This codebase is based on and extends the FINDER graph intervention framework. Low-level Cython modules and several inherited class/module names are intentionally kept for compatibility with the original framework, compiled extensions, checkpoints, and experiment scripts.

---

## Overview

PACIFIER supports two implementation tracks:

- PACIFIER-Greedy/: greedy intervention strategies and related evaluation scripts.
- PACIFIER-RL/: reinforcement-learning based intervention strategies and baseline evaluations.

The root-level scripts/ directory provides PACIFIER-named wrappers around the legacy experiment folders. These wrappers preserve the original working directories so relative paths, Cython imports, and checkpoints continue to resolve as before.

---

## Supported Experiments

The current release supports:

- Moderate Internal (MI)
- Moderate Expressed (ME)
- Node Removal

Both synthetic and real-data experiment folders are included where available.

---

## Installation

Create an environment with Python, TensorFlow, Cython, and the scientific Python stack:

pip install -r requirements.txt

The inherited FINDER implementation uses Cython extensions. If prebuilt extensions are not usable on your platform, compile them inside the target experiment directory:

cd PACIFIER-RL/synthetic-trained/FINDER-base-synthetic-polar-MI-1-1-1
python setup.py build_ext --inplace

Repeat compilation for the experiment directory you plan to run.

The original implementation uses TensorFlow v1-style APIs through tensorflow.compat.v1.

---

## Dataset Preparation

### Synthetic Data

Synthetic graph data can be generated using the provided script:

```bash
python data/gen_test_graph.py
```

The generated synthetic graphs should be placed according to the expected experiment directory structure, for example:

```text
data/synthetic/random_cost/30-50
data/synthetic/random_cost/50-100
```

Please keep the original relative directory layout unless you also update the experiment scripts, because the inherited code resolves data paths relative to the current working directory.

### Real Data

Real-world experiments require the corresponding real graph datasets.

The real datasets used in PACIFIER should be downloaded from the original dataset source paper and prepared according to the original dataset release instructions.

After downloading and preprocessing the real data, place the graph files under:

```text
../data/real/Cost/
```

from the corresponding real experiment directory.

The original relative directory structure should be maintained so that the provided experiment scripts can locate the files correctly.

---

## Important Training and Evaluation Workflow

Real-data experiments are designed for evaluation and do not directly perform training.

The recommended workflow is:

1. Train PACIFIER on synthetic datasets.
2. Save the trained model/checkpoint generated during synthetic training.
3. Copy the trained model/checkpoint to the corresponding real-data experiment directory.
4. Run real-data evaluation using the transferred trained model.

The real-data experiments reuse models trained on synthetic graphs. Therefore, synthetic training should be completed before running real-world evaluation.

---

## Running Experiments

List available configured experiments:

python scripts/pacifier_train.py --list
python scripts/pacifier_test.py --list

PACIFIER-Greedy training:

python scripts/pacifier_train.py --pipeline greedy --dataset synthetic --experiment MI

python scripts/pacifier_train.py --pipeline greedy --dataset synthetic --experiment ME

python scripts/pacifier_train.py --pipeline greedy --dataset synthetic --experiment node_removal

PACIFIER-RL training:

python scripts/pacifier_train.py --pipeline rl --dataset synthetic --experiment MI

python scripts/pacifier_train.py --pipeline rl --dataset synthetic --experiment ME

python scripts/pacifier_train.py --pipeline rl --dataset synthetic --experiment node_removal

Evaluation:

python scripts/pacifier_test.py --pipeline rl --dataset synthetic --experiment MI --method pacifier

Baseline methods:

python scripts/pacifier_test.py --pipeline rl --dataset synthetic --experiment MI --method random

python scripts/pacifier_test.py --pipeline rl --dataset synthetic --experiment MI --method pagerank

python scripts/pacifier_test.py --pipeline rl --dataset synthetic --experiment MI --method extreme_neighbours

python scripts/pacifier_test.py --pipeline rl --dataset synthetic --experiment MI --method extreme_expressed

python scripts/pacifier_test.py --pipeline rl --dataset synthetic --experiment MI --method bomp

Use --dry-run to inspect the resolved legacy script and working directory before launching a long run.

---

## Reproducibility Notes

- Synthetic graph generation scripts expose a --seed argument and default to seed 12345 where implemented.
- Training and testing are separated:
  - train.py trains and saves models/checkpoints.
  - testSynthetic-*.py and testReal-*.py evaluate trained policies and baseline methods.
- Important hyperparameters are defined near the top of inherited FINDER.pyx modules.
- Checkpoint discovery follows the inherited naming convention:

models/Model_powerlaw/ModelVC_*.csv

nrange_*_iter_*.ckpt

These names are intentionally preserved for compatibility.

---

## Citation

@inproceedings{pacifier2026,
  title     = {PACIFIER: Pacing Opinion Depolarization via a Unified Graph Learning Framework},
  author    = {Mingkai Liao and Zijun Zhang and Mingyang Zhou},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
  year      = {2026}
}

---

## Acknowledgement

This repository builds on the FINDER graph intervention framework.

We keep FINDER attribution and selected internal names where they refer to inherited framework components or where renaming would break compiled modules, checkpoints, or experiment scripts.

The PACIFIER framework extends the original graph intervention framework to opinion depolarization under Friedkin-Johnsen opinion dynamics.
