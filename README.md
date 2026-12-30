# Hidden attack types, shared recordings and federated intrusion detection

Code, client partitions and results for the study *Hidden Attack Types and Shared Recordings Distort the Measured Benefit of Federated Intrusion Detection: A Matched-Partition Study on IoT Traffic* by Chaudary Ahmad Mobeen.

**Status:** manuscript in preparation, not peer reviewed.

## Question

Studies of federated intrusion detection usually simulate clients by dealing the rows of one dataset at random or with label skew. Every client then holds a piece of nearly every recording. Does this distort the measured benefit of federation?

Three sets of clients (arms) are compared. All have the same class counts per client.

- **Shared:** rows are dealt at random inside each class.
- **Type-matched** (`types` in the files): rows are dealt at random inside each attack type, so that every client holds the attack types of its exclusive counterpart in the same amounts.
- **Exclusive:** each recording belongs to one client.

The **gain** is the macro-F1 of FedAvg minus the mean macro-F1 of clients that train alone.

## Main results

New recordings, mean over two levels of label skew and five seeds.

| | DataSense | CICIoT2023 |
|---|---|---|
| Gain, shared recordings | 0.147 | 0.098 |
| Gain, type-matched clients | 0.232 | 0.184 |
| Gain, exclusive recordings | 0.249 | 0.201 |
| Change, exclusive minus shared (95% interval) | 0.102 (0.090 to 0.122) | 0.103 (0.090 to 0.119) |
| Part due to attack types | 0.085 (0.077 to 0.097) | 0.086 (0.076 to 0.099) |
| Part due to recordings | 0.017 (0.009 to 0.029) | 0.016 (0.008 to 0.026) |
| Change with models trained on two classes, attack and benign | 0.025 (0.022 to 0.028) | 0.030 (0.024 to 0.038) |

## Contents

| Path | Content |
|---|---|
| `notebook/fl_ids_shared_recordings.ipynb` | First round: data download, partitions, tuning, pilot, 340 runs |
| `notebook/fl_ids_attack_type_control.ipynb` | Second round: three arms, common scaling, two classes, 5 and 20 clients, 420 runs |
| `protocol/protocol.json` | Protocol and technical decisions of the first round, as stored with the run |
| `protocol/protocol_second_round.json` | Protocol of the second round |
| `results/phase1_results.zip`, `results/phase2_results.zip` | Raw output of the two rounds (see `results/README.md`) |
| `results/tables/` | Tables written by the analysis scripts; `second_round_*.csv` belong to the second round |
| `results/figures/` | Figures of the paper; `first_round/` holds two older figures |
| `analysis/attack_type_control.py` | Second round: main analysis of the paper |
| `analysis/main_results.py` | First round: main analysis and planned checks |
| `analysis/later_checks.py` | First round: checks added after the run |
| `analysis/figures.py`, `analysis/figures_first_round.py` | Figures |
| `audit/` | Rules and codes of the audit of 25 articles |

## Reproduce the numbers

No GPU and no dataset are needed. Python 3.11 or later.

```
pip install -r requirements.txt
python analysis/attack_type_control.py   # second round
python analysis/main_results.py          # first round
python analysis/later_checks.py          # first round
python analysis/figures.py
```

The scripts first check the files. They recompute every score from the confusion counts and confirm that all arms have equal class counts, and that the type-matched and the exclusive arm have equal attack-type counts.

| In the paper | File in `results/tables/` |
|---|---|
| Table 4 (what a client holds) | `second_round_holdings.csv` |
| Table 5 (scores and gains) | `second_round_scores.csv`, `second_round_parts.csv` |
| Table 6, Fig. 3 (the two parts) | `second_round_parts.csv` |
| Table 7 (recall by attack type) | `second_round_recall.csv` |
| First round, scores of all methods | `method_scores.csv` |
| First round, partly dealt rows | `mixing_levels.csv` |
| First round, recall by class | `recall_by_class.csv` |
| First round, duplicates, tuning, second model | `planned_checks.csv` |
| First round, best method, seen recordings, noise floor, false alarms, p-values | `other_numbers.csv` |
| First round, class schemes, seeds, whole attacks, missed attacks, cut recordings | `later_*.csv` |

Interval ends carry resampling noise. With another random seed, the third decimal can change by 1.

## Repeat the experiments

1. Import a notebook into Kaggle. Switch the internet on and choose a GPU.
2. Choose "Save Version", then "Save & Run All".
3. Download `phase1_results.zip` or `phase2_results.zip` from the output.

The notebooks download the data (6 GB). The first round took 4.2 hours and the second 4.1 hours on a Tesla T4. The second notebook needs no file from the first.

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
| 29 December | Protocol of the second round, written after the first round was analysed and before any run of the second |
| 30 December, 05:53 to 10:01 UTC | Run of the second round |

The dates come from the files of the runs. Neither protocol was registered in public before its run.

## Limits

- Both datasets come from one laboratory.
- Two small networks, full participation, 5 to 20 clients (5 and 20 on DataSense only).
- The attack type is the first folder of the recording name. A coarser definition would shift the split between the two parts.
- New recordings repeat attacks that also occur in training. Unseen attacks were not tested.
- The labels are derived from rules. The rule for DDoS overlaps with one input.

## Use of AI

An AI assistant (Claude, Anthropic) was used to plan the experiments, write the code, compute the statistics, search the literature and code the audited articles. The author is responsible for the content.

## Licence

- Code: MIT (`LICENSE`).
- Results, partitions, tables, figures and audit: CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

If you use this code or these results, please give credit by citing this repository:

```bibtex
@misc{mobeen2026code,
  author       = {Mobeen, Chaudary Ahmad},
  title        = {Hidden Attack Types, Shared Recordings and Federated Intrusion Detection: Code, Client Partitions and Results. Release v1.1.0},
  year         = {2026},
  howpublished = {\url{https://github.com/ahmadcr17dev/hidden-attack-types-fl-ids}}
}
```

The paper will be added here when it is published.
