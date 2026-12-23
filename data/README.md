# Stored runs

Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All data are simulated.

Each file holds one JSON record per run. `spec` describes the system, the noise and the balances that are known, `rep` is the replicate, and the remaining fields are the metrics. `ERR` is the squared error left after correction relative to the raw readings, in units of the sensor noise.

| File | Runs | Conditional model |
| --- | ---: | --- |
| `runs_tabpfn.jsonl.gz` | 790 | TabPFN v2, with the linear and nearest-neighbour models and all classical methods on the same data. One run failed numerically and is marked `failed`. |
| `runs_kumo-small.jsonl.gz` | 270 | Kumo Tabular, small |
| `runs_kumo-large.jsonl.gz` | 40 | Kumo Tabular, large |
| `runs_tabiclv2.jsonl.gz` | 270 | TabICLv2 |
| `runs_nonlinear.jsonl.gz` | 240 | Quadratic ridge regression and Gaussian process |
| `runs_joint.jsonl.gz` | up to 10 per case | EpICL, one sensor at a time and as an explicit joint model |
| `heater_demo.json` | | Conditional medians and scales of the two-sensor heater on the results page |

`python -c "import runstore; print(runstore.read('runs_joint')[0])"` shows one record after `pip install -e .`.
