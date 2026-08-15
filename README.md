# PACIFIER: Pacing Opinion Depolarization via a Unified Graph Learning Framework

Official implementation for the CIKM 2026 paper:

**PACIFIER: Pacing Opinion Depolarization via a Unified Graph Learning
Framework**

PACIFIER is a unified graph learning framework for opinion
depolarization under the Friedkin-Johnsen (FJ) opinion dynamics model.
The repository contains greedy and reinforcement-learning based
intervention strategies for graph interventions.

The overall workflow of PACIFIER is illustrated below:

```{=html}
<p align="center">
```
`<img src="assets/pacifier-workflow.png" width="850">`{=html}
```{=html}
</p>
```
PACIFIER supports Moderate Internal (MI), Moderate Expressed (ME), and
Node Removal settings.

This codebase is based on and extends the FINDER graph intervention
framework. Some inherited Cython modules and names are intentionally
preserved for compatibility with compiled extensions, checkpoints, and
experiment scripts.

------------------------------------------------------------------------

## Installation

### Option 1: Conda environment (recommended)

``` bash
conda env create -f environment.yml
conda activate pacifier
```

### Option 2: pip

``` bash
pip install -r requirements.txt
```

The inherited FINDER implementation uses Cython extensions. Compile
inside the target experiment directory if needed:

``` bash
cd PACIFIER-RL/synthetic-trained/FINDER-base-synthetic-polar-MI-1-1-1
python setup.py build_ext --inplace
```

------------------------------------------------------------------------

## Dataset Preparation

### Synthetic Data

Synthetic polarized graph instances can be generated using:

``` bash
python data/gen_test_graph.py
```

Generated graphs should follow the original directory structure, for
example:

``` text
data/synthetic/random_cost/30-50
data/synthetic/random_cost/50-100
```

### Real-world Data

Real-world experiments use Twitter topic graph datasets from the
original dataset paper:

Garimella et al., *Political Discourse on Social Media: Twitter Data
Collection and Analysis*.

Please download the datasets from the original release source and
preprocess them according to the original instructions.

After preparation, place the graph files under:

``` text
../data/real/Cost/
```

from the corresponding real experiment directory.

------------------------------------------------------------------------

## Training and Evaluation Workflow

Real-world experiments are evaluation-only and do not train models
directly.

Recommended workflow:

1.  Generate synthetic training instances.
2.  Train PACIFIER on synthetic graphs.
3.  Save the trained checkpoint.
4.  Copy the trained model/checkpoint into the corresponding real-data
    experiment directory.
5.  Run real-world evaluation.

The real-data experiments reuse models trained on synthetic graphs.

------------------------------------------------------------------------

## Running Experiments

List experiments:

``` bash
python scripts/pacifier_train.py --list
python scripts/pacifier_test.py --list
```

Train:

``` bash
python scripts/pacifier_train.py --pipeline rl --dataset synthetic --experiment MI
python scripts/pacifier_train.py --pipeline rl --dataset synthetic --experiment ME
python scripts/pacifier_train.py --pipeline rl --dataset synthetic --experiment node_removal
```

Evaluate:

``` bash
python scripts/pacifier_test.py --pipeline rl --dataset synthetic --experiment MI --method pacifier
```

Use `--dry-run` before long experiments to inspect paths.

------------------------------------------------------------------------

## Citation

``` bibtex
@inproceedings{pacifier2026,
 title={PACIFIER: Pacing Opinion Depolarization via a Unified Graph Learning Framework},
 author={Mingkai Liao and Zijun Zhang and Mingyang Zhou},
 booktitle={Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
 year={2026}
}
```

------------------------------------------------------------------------

## Acknowledgement

This repository builds on the FINDER graph intervention framework.

FINDER attribution and selected internal names are retained where
required for compatibility with inherited modules, checkpoints, and
experiment scripts.
