# Hidden attack types, shared recordings and federated intrusion detection

Code, client partitions and results for the study *Hidden Attack Types Distort the Measured Benefit of Federated Intrusion Detection: A Matched-Partition Study on IoT Traffic* by Chaudary Ahmad Mobeen.

**Status:** manuscript in preparation, not peer reviewed.

## Question

Studies of federated intrusion detection usually simulate clients by dealing the rows of one dataset at random or with label skew. Every client then holds a piece of nearly every recording. Does this distort the measured benefit of federation?

Five sets of clients (arms) are compared. All have the same class counts per client.

- **Shared:** rows are dealt at random inside each class.
- **Type-matched** (`types` in the files): rows are dealt at random inside each attack type, so that every client holds the attack types of its exclusive counterpart in the same amounts.
- **Type-and-block** (`types_blocks`): attack rows as type-matched, benign rows in whole blocks.
- **Exclusive:** each recording belongs to one client.
- **Clusters:** rows of similar traffic are dealt cluster by cluster. This is an attempted repair for data without attack names. **It did not work.**

The **gain** is the macro-F1 of FedAvg minus the mean macro-F1 of clients that train alone.

## Main results

New recordings, mean over two levels of label skew and five seeds.

|                                                          | DataSense              | CICIoT2023             | N-BaIoT                   |
| -------------------------------------------------------- | ---------------------- | ---------------------- | ------------------------- |
| Gain, rows dealt at random                               | 0.147                  | 0.098                  | 0.154                     |
| Gain, type-matched clients                               | 0.232                  | 0.184                  | 0.281                     |
| Gain, exclusive recordings                               | 0.249                  | 0.201                  | 0.278                     |
| Change, exclusive minus shared (95% interval)            | 0.102 (0.090 to 0.123) | 0.103 (0.090 to 0.118) | 0.124 (0.106 to 0.158)    |
| Part due to attack types                                 | 0.085 (0.077 to 0.097) | 0.086 (0.076 to 0.099) | 0.127 (0.115 to 0.154)    |
| Part due to recordings                                   | 0.017 (0.008 to 0.029) | 0.016 (0.008 to 0.026) | -0.003 (-0.010 to 0.005)  |
| Change, models trained with DoS and DDoS as one class    | 0.062 (0.052 to 0.084) | 0.043 (0.037 to 0.051) | does not apply            |
| Change, models trained on two classes, attack and benign | 0.025 (0.022 to 0.028) | 0.030 (0.024 to 0.038) | 0.049 (0.042 to 0.059)    |
| Cluster clients minus exclusive clients (50 clusters)    | 0.089 (0.077 to 0.104) | 0.101 (0.085 to 0.115) | -0.009 (-0.022 to -0.002) |

## Contents

| Path                                                                                           | Content                                                                                                                                |
| ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `notebook/fl_ids_shared_recordings.ipynb`                                                    | First round: data download, partitions, tuning, pilot, 340 runs                                                                        |
| `notebook/fl_ids_attack_type_control.ipynb`                                                  | Second round: three arms, common scaling, two classes, 5 and 20 clients, 420 runs                                                      |
| `notebook/fl_ids_third_round.ipynb`                                                          | Third round: N-BaIoT, five arms, one flood class, four methods, cluster rule, 1,080 runs                                               |
| `protocol/protocol.json`                                                                     | Protocol and technical decisions of the first round, as stored with the run                                                            |
| `protocol/protocol_second_round.json`, `protocol/protocol_third_round.json`                | Protocols of the second and the third round                                                                                            |
| `results/phase1_results.zip`, `results/phase2_results.zip`, `results/phase3_results.zip` | Raw output of the three rounds (see `results/README.md`)                                                                             |
| `results/tables/`                                                                            | Tables written by the analysis scripts; `second_round_*.csv` and `third_round_*.csv` belong to those rounds                        |
| `results/paper/`                                                                             | Tables and Figures 2 and 3 of the paper                                                                                                |
| `results/figures/`                                                                           | Figure 1 of the paper; `first_round/` and `second_round/` hold older figures                                                       |
| `analysis/paper_tables_and_figures.py`                                                       | Tables and Figures 2 and 3 of the paper                                                                                                |
| `analysis/third_round_checks.py`                                                             | Third round: independent recalculation, and checks added after the run (drawn seeds, recordings left out, effect per class and attack) |
| `analysis/attack_type_control.py`                                                            | Second round: main analysis                                                                                                            |
| `analysis/second_round_checks.py`                                                            | Second round: checks added after the run (merged flood classes, drawn seeds, clients weighted by size, recall by what a client holds)  |
| `analysis/main_results.py`                                                                   | First round: main analysis and planned checks                                                                                          |
| `analysis/later_checks.py`                                                                   | First round: checks added after the run                                                                                                |
| `analysis/figures.py`, `analysis/figures_first_round.py`                                   | Figures                                                                                                                                |
| `audit/`                                                                                     | Rules and codes of the audit of 25 articles                                                                                            |

## Reproduce the numbers

No GPU and no dataset are needed. Python 3.11 or later.

```
pip install -r requirements.txt
python analysis/paper_tables_and_figures.py
python analysis/third_round_checks.py
python analysis/attack_type_control.py   # second round
python analysis/second_round_checks.py   # second round, later checks
python analysis/main_results.py          # first round
python analysis/later_checks.py          # first round
python analysis/figures.py               # second round
```

The scripts first check the files. They recompute every score from the confusion counts and confirm that all arms have equal class counts, and that the type-matched and the exclusive arm have equal attack-type counts.

| In the paper                                                                     | File in `results/tables/`                                                                                                                                                                 |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Table 3, N-BaIoT (recordings)                                                    | `third_round_dataset_statistics.csv`                                                                                                                                                      |
| Table 5 (what a client holds)                                                    | `third_round_client_partitions.csv`                                                                                                                                                       |
| Table 6, Fig. 2 (scores and gains)                                               | `third_round_gains.csv`                                                                                                                                                                   |
| Tables 7, 9 and 10, Fig. 3 (the parts, other settings, clusters)                 | `third_round_confidence_intervals.csv`; 5 and 20 clients, common scaling and attack detection on DataSense, common scaling and attack detection on CICIoT2023: `second_round_parts.csv` |
| Table 8 (recall by what a client holds)                                          | `third_round_recall_by_group.csv`                                                                                                                                                         |
| Drawn seeds, recordings left out, change per class and attack                    | `third_round_check_*.csv`                                                                                                                                                                 |
| Flood classes merged after training, clients weighted by size                    | `second_round_check_parts.csv`                                                                                                                                                            |
| Share of the attack types that a client holds                                    | `second_round_check_types_per_class.csv`; N-BaIoT from `partitions.parquet` in `phase3_results.zip`                                                                                   |
| First round, scores of all methods                                               | `method_scores.csv`                                                                                                                                                                       |
| First round, partly dealt rows                                                   | `mixing_levels.csv`                                                                                                                                                                       |
| First round, recall by class                                                     | `recall_by_class.csv`                                                                                                                                                                     |
| First round, duplicates, tuning, second model                                    | `planned_checks.csv`                                                                                                                                                                      |
| First round, best method, seen recordings, noise floor, false alarms, p-values   | `other_numbers.csv`                                                                                                                                                                       |
| First round, class schemes, seeds, whole attacks, missed attacks, cut recordings | `later_*.csv`                                                                                                                                                                             |

Interval ends carry resampling noise. With another random seed, the third decimal can change by 1.

## Repeat the experiments

1. Import a notebook into Kaggle. Switch the internet on and choose a GPU.
2. Choose "Save Version", then "Save & Run All".
3. Download the results file from the output. For the third round it is called `final_results.zip` there and `phase3_results.zip` here.

The notebooks download IoT-PRISM (6 GB). For the third one, also add the Kaggle dataset `mkashifn/nbaiot-dataset` as an input. The rounds took 4.2, 4.1 and 8.0 hours on a Tesla T4. No notebook needs a file from an earlier one. The third can reuse the prepared data of the second.

## Data

The experiments use [IoT-PRISM release 1.3](https://doi.org/10.5281/zenodo.24382005) by H. N. Noura and O. Salman (CC BY 4.0), which contains DataSense (called CIC IIoT 2025 there, `iiot2025` in the files) and CICIoT2023. N-BaIoT by Y. Meidan et al. comes from the [UCI Machine Learning Repository](https://doi.org/10.24432/C5RC8J) (CC BY 4.0). The datasets are not copied here.

## What was fixed before the run, and what was not

| Date (2026, last rows 2027)     | Step                                                                                                                                                                                                                     |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 23 December                     | Protocol: clients, seeds, methods, test sets, pilot limits, margin of 0.02                                                                                                                                               |
| 24 December                     | Technical decisions                                                                                                                                                                                                      |
| 25 December, before the run     | Mixing levels, tuning check, second model                                                                                                                                                                                |
| 25 December, 13:16 to 17:28 UTC | Run                                                                                                                                                                                                                      |
| 26 December                     | `later_checks.py`: class schemes, seeds, whole attacks, missed attacks, cut recordings                                                                                                                                 |
| 29 December                     | Protocol of the second round, written after the first round was analysed and before any run of the second                                                                                                                |
| 30 December, 05:53 to 10:01 UTC | Run of the second round                                                                                                                                                                                                  |
| 31 December                     | `second_round_checks.py`: checks on stored predictions, not part of the second protocol                                                                                                                                |
| 31 December                     | Protocol of the third round, written after the second round was analysed and before any run of the third. 20 clients on N-BaIoT were removed the same day, because a software test showed that no valid partition exists |
| 1 January, 09:21 to 17:24 UTC   | Run of the third round                                                                                                                                                                                                   |
| 1 January                       | `third_round_checks.py`: checks on stored predictions, not part of the third protocol                                                                                                                                  |

The dates come from the files of the runs. No protocol was registered in public before its run.

## Limits

- DataSense and CICIoT2023 come from one laboratory and N-BaIoT from a second one.
- Two small networks, full participation, 5 to 20 clients (5 and 10 on N-BaIoT).
- The attack type is the first folder of the recording name, or the name of the attack in N-BaIoT. A coarser definition would shift the split between the two parts.
- New recordings repeat attacks that also occur in training. Unseen attacks were not tested.
- On DataSense and CICIoT2023, the effect comes mainly from flood attacks. Its size depends on the class scheme.
- Some new test rows have the same inputs as a training row: 1.8% in DataSense, 1.1% in CICIoT2023, 10.9% in N-BaIoT.
- In N-BaIoT, the TCP and UDP floods of Gafgyt consist almost entirely of equal rows. At most 13 rows per file are left after duplicates are removed.
- The labels are derived from rules. The rule for DDoS overlaps with one input.

## Licence

- Code: MIT (`LICENSE`).
- Results, partitions, tables, figures and audit: CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

If you use this code or these results, please give credit by citing this repository:

```bibtex
@misc{mobeen2026code,
  author       = {Mobeen, Chaudary Ahmad},
  title        = {Hidden Attack Types, Shared Recordings and Federated Intrusion Detection: Code, Client Partitions and Results. Release v1.1.0},
  year         = {2027},
  howpublished = {\url{https://github.com/ahmadcr17dev/hidden-attack-types-fl-ids}}
}
```

The paper will be added here when it is published.
