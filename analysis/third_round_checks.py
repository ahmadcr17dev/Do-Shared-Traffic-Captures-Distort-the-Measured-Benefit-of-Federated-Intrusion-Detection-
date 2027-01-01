#!/usr/bin/env python3
"""Third round: independent recalculation of the main effects and checks that were added after the run.

Reads results/phase3_results.zip. Shares no code with the notebook. Writes results/tables/third_round_check_*.csv.
"""
import functools
import io
import itertools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1] / "results"
ZIP = zipfile.ZipFile(HERE / "phase3_results.zip")
TESTBEDS = {"DataSense": "iiot2025", "CICIoT2023": "ciciot2023", "N-BaIoT": "nbaiot"}
SETS = list(itertools.product((0.3, 5.0), range(5)))                     # alpha and seed
PARTS = {"type_part": ("types", "shared"), "recording_part": ("exclusive", "types"), "whole": ("exclusive", "shared"), "cluster_minus_exclusive": ("clusters", "exclusive")}
DRAWS = 2000


def read(name, **k):
    data = io.BytesIO(ZIP.read(f"results/{name}"))
    return pd.read_parquet(data, **k) if name.endswith("parquet") else pd.read_csv(data, **k)


raw = read("raw_results.csv")
runs = raw.drop_duplicates("run_id").set_index("run_id")
conf = read("confusions.parquet", filters=[("test_set", "=", "new")])
COLS = ("run_id", "client", "recording_id", "true_class", "pred_class")
for x in COLS:
    conf[x] = conf[x].astype(str).astype("category")
NAMES = {x: np.array(conf[x].cat.categories) for x in COLS}
order = np.argsort(conf["run_id"].cat.codes.to_numpy(), kind="stable")
CODES = {x: conf[x].cat.codes.to_numpy()[order] for x in COLS} | {"n": conf["n"].to_numpy()[order]}
ENDS = np.searchsorted(CODES["run_id"], np.arange(len(NAMES["run_id"]) + 1))
NUMBER = {r: i for i, r in enumerate(NAMES["run_id"])}


def part(run):
    return slice(ENDS[NUMBER[run]], ENDS[NUMBER[run] + 1])


@functools.lru_cache(None)
def table(testbed, stage="main"):
    q = runs[(runs["testbed"] == testbed) & (runs["stage"] == stage) & runs["method"].isin(["local", "fedavg"])]
    return {(z.arm, z.alpha, z.seed, z.method): r for r, z in q.iterrows()}


@functools.lru_cache(None)
def units(testbed):
    return np.unique(CODES["recording_id"][part(next(iter(table(testbed).values())))])


@functools.lru_cache(None)
def counts(run):
    """Counts with the axes client, recording, true class, predicted class."""
    s, u = part(run), units(runs.at[run, "testbed"])
    labels = sorted(set(NAMES["true_class"][np.unique(CODES["true_class"][s])]) | set(NAMES["pred_class"][np.unique(CODES["pred_class"][s])]))
    code = lambda c: np.array([labels.index(x) if x in labels else -1 for x in NAMES[c]])[CODES[c][s]]
    client = np.unique(CODES["client"][s], return_inverse=True)[1]
    out = np.zeros((client.max() + 1, len(u), len(labels), len(labels)), np.float32)
    np.add.at(out, (client, np.searchsorted(u, CODES["recording_id"][s]), code("true_class"), code("pred_class")), CODES["n"][s])
    return out, labels


def f1(c):
    both = c.sum(-1) + c.sum(-2)
    return np.where(both > 0, 2 * np.diagonal(c, axis1=-2, axis2=-1) / np.maximum(both, 1e-12), 0.0)


def score(run, weights):
    """Macro-F1, mean over clients, for every row of weights (draws x recordings)."""
    return f1(np.einsum("dr,krtp->dktp", weights, counts(run)[0], optimize=True)).mean(-1).mean(-1)


def gains(testbed, weights, arms=("shared", "types", "exclusive", "clusters")):
    t = table(testbed)
    return {a: np.stack([score(t[a, al, s, "fedavg"], weights) - score(t[a, al, s, "local"], weights) for al, s in SETS]) for a in arms}


def strata(testbed):
    rec = read(f"recordings_{TESTBEDS[testbed]}.csv").dropna(subset=["filed_under"]).drop_duplicates("recording_id")
    filed = dict(zip(rec["recording_id"].astype(str), rec["filed_under"].astype(str)))
    return np.array(["Benign" if "|m" in n else filed[n] for n in NAMES["recording_id"][units(testbed)]])


def main():
    rng = np.random.default_rng(5)
    some = list(runs.index[::7])
    worst = max(abs(score(r, np.ones((1, len(units(runs.at[r, "testbed"]))), np.float32))[0] - raw.loc[(raw["run_id"] == r) & (raw["test_set"] == "new"), "macro_f1"].mean()) for r in some)
    print(f"{len(some)} runs: stored scores and scores from the counts differ by at most {worst:.1e}")
    assert worst < 1e-5

    stored, rows = read("confidence_intervals.csv", dtype={"alpha": str}), []
    for tb in TESTBEDS:
        st = strata(tb)
        w = np.ones((DRAWS + 1, len(st)), np.float32)                     # row 0: all recordings once
        for c in np.unique(st):
            i = np.flatnonzero(st == c)
            w[1:, i] = rng.multinomial(len(i), np.ones(len(i)) / len(i), size=DRAWS)
        g = gains(tb, w)
        seeds = np.stack([np.concatenate([rng.integers(0, 5, 5), 5 + rng.integers(0, 5, 5)]) for _ in range(DRAWS)])
        for name, (a, b) in PARTS.items():
            v = g[a] - g[b]
            m, both = v.mean(0), np.array([v[seeds[j], j + 1].mean() for j in range(DRAWS)])
            file = stored[(stored["analysis"] == f"main, {tb}") & (stored["alpha"] == "both") & (stored["contrast"] == name)].iloc[0]
            assert abs(file["value"] - m[0]) < 1e-5, (tb, name)
            rows.append({"testbed": tb, "contrast": name, "value": m[0], "value_in_file": file["value"], **dict(zip(("ci95_low", "ci95_high"), np.quantile(m[1:], [0.025, 0.975]))),
                         "ci95_low_in_file": file["ci95_low"], "ci95_high_in_file": file["ci95_high"], **dict(zip(("with_seeds_ci95_low", "with_seeds_ci95_high"), np.quantile(both, [0.025, 0.975])))})
    d = pd.DataFrame(rows)
    d.round(5).to_csv(HERE / "tables/third_round_check_intervals.csv", index=False)
    print("All main effects equal those of the notebook.")

    tb, rows = "N-BaIoT", []
    names = NAMES["recording_id"][units(tb)]
    attack = [i for i, n in enumerate(names) if "|m" not in n]
    kind = np.array([n.split("/")[0] for n in names])
    size = counts(table(tb)["shared", 0.3, 0, "fedavg"])[0][0].sum((1, 2))
    cases = [("all", np.ones(len(names), bool))] + [(f"without {names[i]}", np.arange(len(names)) != i) for i in attack] + [(f"without all {k}", kind != k) for k in sorted(set(kind[attack]))]
    large = [i for i in attack if size[i] > 13]
    cases += [("without " + " ".join(names[list(c)]), ~np.isin(np.arange(len(names)), c)) for c in itertools.combinations(large, 4)]
    w = np.array([c[1] for c in cases], np.float32)
    g = [gains(tb, w[i:i + 300], ("shared", "types", "exclusive")) for i in range(0, len(w), 300)]
    g = {a: np.concatenate([x[a].mean(0) for x in g]) for a in g[0]}
    d = pd.DataFrame({"case": [c[0] for c in cases], "type_part": g["types"] - g["shared"], "recording_part": g["exclusive"] - g["types"], "whole": g["exclusive"] - g["shared"]})
    d.round(5).to_csv(HERE / "tables/third_round_check_left_out.csv", index=False)
    four = d.iloc[1 + len(attack) + len(set(kind[attack])):]
    print(f"N-BaIoT without any four of {len(large)} recordings: type part {four['type_part'].min():.3f} to {four['type_part'].max():.3f}")

    rows = []
    for tb in TESTBEDS:
        t, names = table(tb), NAMES["recording_id"][units(tb)]
        mean = lambda a, m: np.mean([f1(counts(t[a, al, s, m])[0].sum(1)).mean(0) for al, s in SETS], axis=0)
        labels = counts(t["shared", 0.3, 0, "local"])[1]
        f = {(a, m): mean(a, m) for a in ("shared", "types", "exclusive", "clusters") for m in ("local", "fedavg")}
        for i, c in enumerate(labels):
            rows.append({"testbed": tb, "class": c, **{f"{m}_{a}": f[a, m][i] for a, m in f}, "type_part": (f["types", "fedavg"] - f["types", "local"] - f["shared", "fedavg"] + f["shared", "local"])[i]})
    pd.DataFrame(rows).round(5).to_csv(HERE / "tables/third_round_check_classes.csv", index=False)

    rows = []
    for tb in TESTBEDS:
        t, names = table(tb), NAMES["recording_id"][units(tb)]
        keep = [i for i, n in enumerate(names) if "|m" not in n]
        kind = np.array([names[i].split("/")[0] for i in keep])
        for a in ("shared", "types", "exclusive", "clusters"):
            hit, total = 0, 0
            for al, s in SETS:
                x = counts(t[a, al, s, "local"])[0][:, keep][:, :, 1:]     # class 0 is benign
                hit, total = hit + np.einsum("krtt->r", x[:, :, :, 1:]), total + x.sum((0, 2, 3))
            for k in sorted(set(kind)):
                rows.append({"testbed": tb, "attack_type": k, "arm": a, "recall_local_only": hit[kind == k].sum() / total[kind == k].sum(), "test_rows": int(total[kind == k].sum() / 100)})
    d = pd.DataFrame(rows).pivot_table(index=["testbed", "attack_type", "test_rows"], columns="arm", values="recall_local_only").reset_index()
    d.round(4).to_csv(HERE / "tables/third_round_check_attack_types.csv", index=False)
    print("Tables written to results/tables/third_round_check_*.csv")


if __name__ == "__main__":
    main()
