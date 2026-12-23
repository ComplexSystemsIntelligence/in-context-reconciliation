# In-context reconciliation

[![tests](https://github.com/ComplexSystemsIntelligence/in-context-reconciliation/actions/workflows/tests.yml/badge.svg)](https://github.com/ComplexSystemsIntelligence/in-context-reconciliation/actions/workflows/tests.yml) [![results](https://img.shields.io/badge/results-interactive%20page-0072B2)](https://complexsystemsintelligence.github.io/in-context-reconciliation/) [![code: MIT](https://img.shields.io/badge/code-MIT-14303f)](LICENSE) [![data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-14303f)](data/README.md)

Corrects noisy plant measurements and finds faulty sensors with a pretrained tabular network. The network reads the plant history as context and returns, for each sensor, the distribution of its reading given all the others. No model is trained on the plant.

The [results page](https://complexsystemsintelligence.github.io/in-context-reconciliation/) shows the findings and an interactive example.

## Rebuild every result

```bash
git clone https://github.com/ComplexSystemsIntelligence/in-context-reconciliation
cd in-context-reconciliation
pip install -e .
python reproduce.py
```

This reads the stored runs in `data/` and rebuilds the tables, the figures and the data of the results page. It takes about a minute and needs no GPU.

## Use it on your own data

```python
from reconcile import reconcile

result = reconcile(history, readings, sigma, A)   # balances A x = 0; leave A out if none is known
result.corrected    # reconciled values
result.faulty       # index of the suspected sensor for each reading, -1 if none
```

Install the network with `pip install -e .[tabpfn]`. With `backend="lingauss"` a linear fit takes its place, which is enough for a first try and needs no download. [`notebooks/experiments.ipynb`](notebooks/experiments.ipynb) goes through both steps and [opens in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/in-context-reconciliation/blob/main/notebooks/experiments.ipynb).

## Compute the runs again

| What | Command | Time |
| --- | --- | --- |
| TabPFN on all systems | `python reproduce.py --fresh --runs runs` | about 8 h on a T4 GPU |
| Quadratic regression and Gaussian process | `python experiments/nonlinear_baselines.py` | hours on a CPU |
| One sensor at a time against a joint model | `python experiments/joint_law.py --weights <folder>` | hours on a CPU |
| Conditioning of the variance estimate | `python experiments/conditioning.py` | seconds |
| Estimating and monitoring sensor variances | scripts in `experiments/variance_study/` | hours on a CPU |

Kumo Tabular and TabICLv2 run through NVIDIA's `structured-data-models` (0.2.1), and `tabpfn_dr.run_model_study` computes their runs. The joint model uses [EpICL](https://github.com/ElSacho/EpICL) 0.1.0. The networks and their weights have their own licences.

## Contents

| Folder | Contents |
| --- | --- |
| `src/` | `tabpfn_dr.py` (systems, estimators, tests, experiments), `reconcile.py` (one-call interface), `extended_tables.py`, `runstore.py` |
| `experiments/` | Scripts of the additional studies |
| `data/` | Result of every run |
| `results/`, `figures/` | Tables (LaTeX, CSV) and figures (PDF) |
| `docs/` | The results page |
| `tests/` | Rebuild all tables and values and compare them with the stored ones |

The heat-exchanger network follows the benchmark data of do Valle et al., [Computers & Chemical Engineering 111 (2018) 134–148](https://doi.org/10.1016/j.compchemeng.2018.01.002).

## Licence and support

Code: MIT. Data: CC BY 4.0. Supported by the National Research, Development and Innovation Office (NKFIH) of Hungary, grant ADVANCED_26 – 157695.
