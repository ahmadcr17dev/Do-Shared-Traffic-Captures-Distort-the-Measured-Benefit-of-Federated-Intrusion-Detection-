# Shared recordings and federated intrusion detection

Code, client partitions and results for the study *Do Shared Traffic Captures Distort the Measured Benefit of Federated Intrusion Detection? A Matched-Partition Study on IoT Traffic* by Chaudary Ahmad Mobeen.

**Status:** manuscript in preparation, not peer reviewed.

## Question

Studies of federated intrusion detection usually simulate clients by dealing the rows of one dataset at random or with label skew. Every client then holds a piece of nearly every recording. Does this distort the measured benefit of federation?

Two sets of clients are compared. Both have the same rows and the same class counts per client.

- **Shared:** the rows of a recording are spread over the clients.
- **Exclusive:** each recording belongs to one client.

The **gain** is the macro-F1 of FedAvg minus the mean macro-F1 of clients that train alone.

## Main results

New recordings, mean over two levels of label skew and five seeds.

| | DataSense | CICIoT2023 |
|---|---|---|
| Gain, shared recordings | 0.147 | 0.098 |
| Gain, exclusive recordings | 0.249 | 0.201 |
| Change (95% interval) | 0.102 (0.090 to 0.122) | 0.103 (0.090 to 0.119) |
| Change with two classes, attack and benign | 0.033 (0.029 to 0.037) | 0.036 (0.030 to 0.045) |

## Contents

| Path | Content |
|---|---|
| `notebook/fl_ids_shared_recordings.ipynb` | The experiments: data download, partitions, tuning, pilot, 340 runs |
| `protocol/protocol.json` | Protocol and technical decisions, as stored with the run |
| `results/phase1_results.zip` | Raw output of the run (see `results/README.md`) |
| `results/tables/` | Tables written by the analysis scripts |
| `results/figures/` | Fig. 2 and Fig. 3 |
| `analysis/main_results.py` | Main analysis and planned checks |
| `analysis/later_checks.py` | Checks added after the run |
| `analysis/figures.py` | Figures |
| `audit/` | Rules and codes of the audit of 25 articles |

## Reproduce the numbers

No GPU and no dataset are needed. Python 3.11 or later.

```
pip install -r requirements.txt
python analysis/main_results.py     # about 1 minute
python analysis/later_checks.py     # about 3 minutes
python analysis/figures.py
```

`main_results.py` first checks the files. It recomputes every score from the confusion counts and confirms that both sets of clients have equal class counts.

| In the paper | File in `results/tables/` |
|---|---|
| Table 4 (partitions) | `table4_partitions.csv` |
| Table 5 (gains) | `table5_gain.csv` |
| Scores of all methods | `method_scores.csv` |
| Mixing levels | `mixing_levels.csv` |
| Recall by class | `recall_by_class.csv` |
| Duplicates, tuning, second model | `planned_checks.csv` |
| RQ2, RQ3, noise floor, false alarms, p-values | `other_numbers.csv` |
| Class schemes, seeds, whole attacks, missed attacks, cut recordings without reconnaissance | `later_*.csv` |

Interval ends carry resampling noise. With another random seed, the third decimal can change by 1.

## Repeat the experiments

1. Import the notebook into Kaggle. Switch the internet on and choose a GPU.
2. Choose "Save Version", then "Save & Run All".
3. Download `phase1_results.zip` from the output.

The notebook downloads the data (6 GB). The run took 4.2 hours on a Tesla T4.

## Data

The experiments use [IoT-PRISM release 1.3](https://doi.org/10.5281/zenodo.24382005) by H. N. Noura and O. Salman (CC BY 4.0), which contains DataSense (called CIC IIoT 2025 there, `iiot2025` in the files) and CICIoT2023. The dataset is not copied here.

## What was fixed before the run, and what was not

| Date (2026) | Step |
|---|---|
| 23 December | Protocol: clients, seeds, methods, test sets, pilot limits, margin of 0.02 |
| 24 December | Technical decisions |
| 25 December, before the run | Mixing levels, tuning check, second model |
| 25 December, 13:16 to 17:28 UTC | Run |
| 26 December | `later_checks.py`: class schemes, seeds, whole attacks, missed attacks, cut recordings |

The dates come from the files of the run. The protocol was not registered in public before the run.

## Limits

- Both datasets come from one laboratory.
- Ten clients, two small networks, full participation.
- New recordings repeat attacks that also occur in training. Unseen attacks were not tested.
- The labels are derived from rules. The rule for DDoS overlaps with one input.

## Use of AI

An AI assistant (Claude, Anthropic) was used to plan the experiments, write the code, compute the statistics, search the literature and code the audited articles. The author is responsible for the content.

## Licence

- Code: MIT (`LICENSE`).
- Results, partitions, tables, figures and audit: CC BY 4.0 (`LICENSE-DATA.md`).
