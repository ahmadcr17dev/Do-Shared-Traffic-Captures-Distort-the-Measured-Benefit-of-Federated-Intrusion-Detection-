"""Shared functions: read the run files, check them, and compute federated gains with bootstrap intervals.

A "unit" is one test recording. A benign recording is cut into blocks of 60 s, and each block is one unit.
"""
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "results" / "phase1_results.zip"
TABLES = ROOT / "results" / "tables"
TESTBEDS = {"iiot2025": "DataSense", "ciciot2023": "CICIoT2023"}   # the release calls DataSense "CIC IIoT 2025"
ALPHAS = [0.3, 5.0]
FEDERATED = ["fedavg", "fedprox", "fedadam", "fedper"]
MAIN_ROLES = {"grid": 200, "robustness": 20, "centralised": 10, "noise": 10}   # the 240 main runs


def load(path=ARCHIVE):
    """Return runs, confusion counts, partitions, recordings and the run description."""
    z = zipfile.ZipFile(path)
    table = lambda name: pd.read_csv(io.BytesIO(z.read(name)))
    runs, parts, recs = table("runs.csv"), table("partitions.csv"), table("recordings.csv")
    conf = pd.read_parquet(io.BytesIO(z.read("confusions.parquet")))
    runs["client"], conf["client"] = runs["client"].astype(str), conf["client"].astype(str)
    info = runs.drop_duplicates("run_id").set_index("run_id")
    for column in ("testbed", "pool", "arm", "alpha", "seed", "method", "role"):
        conf[column] = conf["run_id"].map(info[column])
    return runs, conf, parts, recs, json.loads(z.read("meta.json"))


def macro_f1(cm, keep=None):
    """Macro-F1 over the classes that occur in the test rows. cm has the shape (..., true, predicted)."""
    tp, true, pred = np.einsum("...ii->...i", cm), cm.sum(-1), cm.sum(-2)
    present = true > 0
    if keep is not None:
        present = present & keep
    return (2 * tp / np.maximum(true + pred, 1) * present).sum(-1) / present.sum(-1)


def check(runs, conf, parts):
    """Stop if the files are incomplete or contradict each other."""
    roles = runs.drop_duplicates("run_id")["role"].value_counts().to_dict()
    assert {r: roles.get(r) for r in MAIN_ROLES} == MAIN_ROLES, f"incomplete main grid: {roles}"
    assert not runs.duplicated(["run_id", "client", "test_set"]).any(), "duplicate rows in runs.csv"
    classes = sorted(set(conf["true_class"]) | set(conf["pred_class"]))
    size, code = len(classes), {c: i for i, c in enumerate(classes)}
    group, keys = pd.factorize(pd.MultiIndex.from_frame(conf[["run_id", "client", "test_set"]]))
    cell = group * size**2 + conf["true_class"].map(code).to_numpy() * size + conf["pred_class"].map(code).to_numpy()
    cm = np.bincount(cell, weights=conf["n"], minlength=len(keys) * size**2).reshape(-1, size, size)
    stored = runs.set_index(["run_id", "client", "test_set"])["macro_f1"].reindex(keys).to_numpy()
    assert len(keys) == len(runs) and np.nanmax(np.abs(macro_f1(cm) - stored)) < 1e-9, "scores differ from the confusion counts"
    counts = parts.groupby(["testbed", "pool", "alpha", "seed", "arm", "client", "class"])["rows"].sum().unstack("arm").fillna(0)
    pair = counts[(counts["exclusive"] > 0) | (counts["shared"] > 0)]
    assert (pair["exclusive"] == pair["shared"]).all(), "class counts per client differ between the arms"
    owners = parts[parts["arm"] == "exclusive"].groupby(["testbed", "pool", "alpha", "seed", "recording_id"])["client"].nunique()
    assert owners.max() == 1, "a recording reached two clients in the exclusive arm"
    for (testbed, pool), d in conf[conf["test_set"] == "new"].groupby(["testbed", "pool"]):
        trained = parts[(parts["testbed"] == testbed) & (parts["pool"] == pool)]["recording_id"]
        assert not set(d["recording_id"]) & set(trained), "a recording of the new test set has training rows"
    pairs = len(parts[parts["arm"].isin(["exclusive", "shared"])].drop_duplicates(["testbed", "pool", "alpha", "seed"]))
    print(f"checks passed: {len(roles)} kinds of runs, {sum(roles.values())} runs, {pairs} partition pairs with equal class counts")
    return pairs


class Counts:
    """Confusion counts of local-only and FedAvg models: test units x models x true class x predicted class.

    merge maps class names to coarser names. It changes the stored predictions only; no model is trained again.
    """

    def __init__(self, conf, recs, meta, testbed, test_set, alphas=ALPHAS, arms=("exclusive", "shared"), pool="dedup", merge=None):
        d = conf[(conf["testbed"] == testbed) & (conf["pool"] == pool) & (conf["test_set"] == test_set)
                 & conf["method"].isin(["local", "fedavg"]) & conf["arm"].isin(arms) & conf["alpha"].isin(alphas)]
        merge = merge or {}
        names = [merge.get(c, c) for c in meta["pools"][f"{testbed}_{pool}"]["classes"]]
        self.arms, self.classes = arms, list(dict.fromkeys(names))
        size, code = len(self.classes), {c: i for i, c in enumerate(self.classes)}
        unit, self.units = pd.factorize(d["recording_id"], sort=True)
        columns = ["arm", "alpha", "seed", "method", "client"]
        model, models = pd.factorize(pd.MultiIndex.from_frame(d[columns]), sort=True)
        self.models, self.shape = pd.DataFrame(list(models), columns=columns), (len(models), size, size)
        true, pred = (d[c].map(lambda x: code[merge.get(x, x)]).to_numpy() for c in ("true_class", "pred_class"))
        cell = (unit * len(models) + model) * size**2 + true * size + pred
        self.flat = np.bincount(cell, weights=d["n"], minlength=len(self.units) * len(models) * size**2)
        self.flat = self.flat.reshape(len(self.units), -1).astype(np.float32)
        filed = recs[recs["testbed"] == testbed].dropna(subset=["filed_under"]).drop_duplicates("recording_id")
        filed = filed.set_index("recording_id")["filed_under"]
        self.strata = np.array(["Benign" if "|m" in u else filed[u] for u in self.units])
        self.total = self.flat.sum(0).reshape(self.shape)
        self.point = macro_f1(self.total)

    def weights(self, alphas=ALPHAS, part="G", seeds=None):
        """Weights over the models that give G ("G") or the mean score of one method ("local", "fedavg") in every arm."""
        t, out = self.models, {}
        for arm in self.arms:
            v = np.zeros(len(t))
            for a in alphas:
                here = (t["arm"] == arm) & (t["alpha"] == a)
                if seeds is not None:
                    here &= t["seed"].isin(seeds)
                fed, loc = ((here & (t["method"] == m)).to_numpy() for m in ("fedavg", "local"))
                if part in ("G", "fedavg"):
                    v += fed / fed.sum()
                if part in ("G", "local"):
                    v += (-1 if part == "G" else 1) * loc / loc.sum()
            out[arm] = v / len(alphas)
        return out

    def change(self, alphas=ALPHAS, seeds=None):
        """Weights for the change of the gain, exclusive minus shared."""
        g = self.weights(alphas, "G", seeds)
        return g["exclusive"] - g["shared"]

    def pairs(self):
        """Gain in both arms for every alpha and seed."""
        t = self.models.assign(f=self.point).groupby(["arm", "alpha", "seed", "method"])["f"].mean().unstack("method")
        return (t["fedavg"] - t["local"]).unstack("arm")

    def resample(self, rng, resamples=10_000, batch=500, clusters=None, keep=None):
        """Scores of all models in every bootstrap resample.

        Units are drawn with replacement inside each class. With clusters, whole clusters are drawn instead.
        """
        groups, out = [np.flatnonzero(self.strata == s) for s in np.unique(self.strata)], []
        for _ in range(resamples // batch):
            w = np.zeros((batch, len(self.strata)), np.float32)
            for g in groups:
                if clusters is None:
                    w[:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=batch)
                else:
                    names = sorted(set(clusters[g]))
                    drawn = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=batch)
                    for j, name in enumerate(names):
                        w[:, g[clusters[g] == name]] = drawn[:, [j]]
            out.append(macro_f1((w @ self.flat).reshape(batch, *self.shape), keep))
        return np.concatenate(out)


def interval(x, level=0.95):
    return np.quantile(x, [(1 - level) / 2, (1 + level) / 2])


def wilcoxon(differences):
    """Exact two-sided signed-rank test."""
    d = np.asarray(differences)
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    sums = np.array(list(itertools.product([0, 1], repeat=len(d)))) @ ranks
    return float(np.mean(np.abs(sums - ranks.sum() / 2) >= abs(ranks[d > 0].sum() - ranks.sum() / 2) - 1e-9))


def save(name, rows, digits=4):
    """Write one result table and print it."""
    TABLES.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(TABLES / f"{name}.csv", index=False, float_format=f"%.{digits}f")
    print(f"\n{name}\n" + t.to_string(index=False, float_format=lambda v: f"{v:.{digits}f}"))
    return t
