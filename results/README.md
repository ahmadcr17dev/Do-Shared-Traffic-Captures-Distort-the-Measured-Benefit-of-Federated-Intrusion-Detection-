# Files of the runs

## First round (25 December 2026)

`phase1_results.zip` holds:

| File | One row per | Columns |
|---|---|---|
| `runs.csv` | run, client and test set | `role` (grid, centralised, noise, robustness, mixing, tuning_check, second_model), `testbed`, `pool` (dedup or nodedup), `arm`, `alpha`, `seed`, `method`, `client`, `test_set` (new, seen, cut), `macro_f1`, `benign_fpr`, `train_rows`, `seconds`, `model`, `tuned_on` |
| `confusions.parquet` | run, client, test set, recording, true class and predicted class | `n`: number of rows |
| `partitions.csv` | client, recording and class | `rows`: training rows of this class that the client received |
| `recordings.csv` | recording, side of the split and class | `rows`; `filed_under`: class used to assign the recording |
| `tuning.csv` | tuned setting | macro-F1 on held-out training recordings |
| `meta.json` | - | protocol, decisions, inputs, library versions, times, checksums of the data |
| `pilot_report.json` | - | the four pilot checks and their results |

- `iiot2025` is DataSense.
- `...|m0101` at the end of a recording name marks a benign block of 60 seconds.
- `partitions.csv` has 61 MB when unpacked. The scripts read it from the archive, so keep the archive zipped.

`tables/` and `figures/` are written by the scripts in `analysis/`.

## Second round (30 December 2026)

`phase2_results.zip` holds `runs.csv`, `confusions.parquet`, `partitions.csv` and `meta.json` in the same form, with these differences:

- `role`: `types` (main setting), `common_scaling` (local-only clients with the common standardisation), `two_classes`, `clients` (5 and 20 clients).
- `arm`: `exclusive`, `types` (type-matched) or `shared`; `k`: number of clients; `method`: `local`, `fedavg` or `local_common`.
