"""Second round: split the change of the federated gain into an attack-type part and a recording part.

    python analysis/attack_type_control.py

Reads results/phase2_results.zip and writes results/tables/second_round_*.csv. Takes a few minutes.
Class strata come from results/phase1_results.zip (the class that each recording is filed under).
"""
import io
import json
import zipfile

import numpy as np
import pandas as pd

from gains import ARCHIVE, ROOT, TESTBEDS, interval, macro_f1, save

SECOND = ROOT / "results" / "phase2_results.zip"
ARMS = ["shared", "types", "exclusive"]
STAGES = {"main": ("types", 10), "common scaling": ("common_scaling", 10), "two classes": ("two_classes", 10),
          "5 clients": ("clients", 5), "20 clients": ("clients", 20)}


def read(z, name):
    member = next(n for n in z.namelist() if n.endswith(name))
    data = io.BytesIO(z.read(member))
    return json.load(data) if name.endswith("json") else pd.read_parquet(data) if name.endswith("parquet") else pd.read_csv(data)


def load_second():
    z = zipfile.ZipFile(SECOND)
    runs, conf, parts = read(z, "runs.csv"), read(z, "confusions.parquet"), read(z, "partitions.csv")
    runs["client"], conf["client"] = runs["client"].astype(str), conf["client"].astype(str)
    recs = read(zipfile.ZipFile(ARCHIVE), "recordings.csv").dropna(subset=["filed_under"]).drop_duplicates(["testbed", "recording_id"])
    return runs, conf, parts, recs.set_index(["testbed", "recording_id"])["filed_under"]


def attack_rows(parts):
    """Attack rows in attack recordings, with the attack type (first folder of the recording name)."""
    d = parts[(parts["class"] != "Benign") & ~parts["recording_id"].str.contains("|m", regex=False)]
    return d.assign(type=d["recording_id"].str.split("/").str[0])


def check(parts):
    keys = ["testbed", "k", "alpha", "seed", "client"]
    by_class = parts.groupby(keys + ["class", "arm"])["rows"].sum().unstack("arm").fillna(0)
    assert (by_class["exclusive"] == by_class["shared"]).all() and (by_class["exclusive"] == by_class["types"]).all(), "class counts differ"
    by_type = attack_rows(parts).groupby(keys + ["class", "type", "arm"])["rows"].sum().unstack("arm").fillna(0)
    assert (by_type["exclusive"] == by_type["types"]).all(), "attack-type counts differ"
    owners = parts[parts["arm"] == "exclusive"].groupby(["testbed", "k", "alpha", "seed", "recording_id"])["client"].nunique()
    assert owners.max() == 1, "a recording reached two clients in the exclusive arm"
    print("checks passed: equal class counts in three arms, equal attack-type counts in the type-matched and the exclusive arm")


class Models:
    """Confusion counts on new recordings: test recordings x models x true class x predicted class."""

    def __init__(self, runs, conf, filed, testbed, stage):
        role, k = STAGES[stage]
        info = runs.drop_duplicates("run_id").set_index("run_id")
        info = info[(info["testbed"] == testbed) & (info["k"] == k)]
        ids = list(info[info["role"] == role].index)
        if stage == "common scaling":   # FedAvg is the same as in the main stage
            ids += list(info[(info["role"] == "types") & (info["method"] == "fedavg")].index)
        d = conf[conf["run_id"].isin(ids) & (conf["test_set"] == "new")]
        names = sorted(set(d["true_class"]) | set(d["pred_class"]))
        code, size = {c: i for i, c in enumerate(names)}, len(names)
        unit, self.units = pd.factorize(d["recording_id"], sort=True)
        model, keys = pd.factorize(pd.MultiIndex.from_frame(d[["run_id", "client"]]), sort=True)
        cell = (unit * len(keys) + model) * size**2 + d["true_class"].map(code).to_numpy() * size + d["pred_class"].map(code).to_numpy()
        flat = np.bincount(cell, weights=d["n"], minlength=len(self.units) * len(keys) * size**2)
        self.flat = flat.reshape(len(self.units), -1).astype(np.float32)
        self.shape, self.names = (len(keys), size, size), names
        self.models = pd.DataFrame(list(keys), columns=["run_id", "client"]).join(info[["arm", "alpha", "seed", "method"]], on="run_id")
        self.strata = np.array(["Benign" if "|m" in u else filed[testbed, u] for u in self.units])
        self.total = self.flat.sum(0).reshape(self.shape)
        self.point = macro_f1(self.total)
        stored = runs[runs["test_set"] == "new"].set_index(["run_id", "client"])["macro_f1"].reindex(keys).to_numpy()
        assert np.abs(stored - self.point).max() < 1e-6, "scores differ from the confusion counts"

    def gain(self, arm, alphas):
        m, w = self.models, np.zeros(len(self.models))
        for a in alphas:
            here, fed = (m["arm"] == arm) & (m["alpha"] == a), m["method"] == "fedavg"
            w += (here & fed) / (here & fed).sum() / len(alphas) - (here & ~fed) / (here & ~fed).sum() / len(alphas)
        return np.asarray(w)

    def resample(self, resamples=10_000, seed=7, batch=500):
        rng, out = np.random.default_rng(seed), []
        for _ in range(resamples // batch):
            w = np.zeros((batch, len(self.units)), np.float32)
            for s in np.unique(self.strata):
                g = np.flatnonzero(self.strata == s)
                w[:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=batch)
            out.append(macro_f1((w @ self.flat).reshape(batch, *self.shape)))
        return np.concatenate(out)


def parts_table(runs, conf, filed):
    rows = []
    for testbed, name in TESTBEDS.items():
        for stage in STAGES:
            if "clients" in stage and testbed != "iiot2025":
                continue
            m = Models(runs, conf, filed, testbed, stage)
            boot = m.resample()
            for label, alphas in (("0.3", [0.3]), ("5", [5.0]), ("both", [0.3, 5.0])):
                g = {a: m.gain(a, alphas) for a in ARMS}
                row = {"testbed": name, "stage": stage, "alpha": label, **{f"gain_{a}": m.point @ g[a] for a in ARMS}}
                pieces = {"type_part": g["types"] - g["shared"], "recording_part": g["exclusive"] - g["types"], "whole": g["exclusive"] - g["shared"]}
                for key, w in pieces.items():
                    row[key] = m.point @ w
                    row[key + "_ci95_low"], row[key + "_ci95_high"] = interval(boot @ w)
                    row[key + "_ci90_low"], row[key + "_ci90_high"] = interval(boot @ w, 0.90)
                row["type_share"] = row["type_part"] / row["whole"]
                row["type_share_ci95_low"], row["type_share_ci95_high"] = interval((boot @ pieces["type_part"]) / (boot @ pieces["whole"]))
                rows.append(row)
    return save("second_round_parts", rows)


def scores_table(runs):
    d = runs[(runs["test_set"] == "new")].groupby(["role", "k", "testbed", "alpha", "seed", "arm", "method"])["macro_f1"].mean()
    d = d.groupby(["role", "k", "testbed", "alpha", "arm", "method"]).mean().reset_index()
    return save("second_round_scores", d.assign(testbed=d["testbed"].map(TESTBEDS)))


def holdings_table(parts):
    keys = ["testbed", "k", "alpha", "arm"]
    a = attack_rows(parts).groupby(keys + ["seed", "client"]).agg(recordings=("recording_id", "nunique"), attack_types=("type", "nunique")).groupby(keys).mean()
    size = parts.groupby(keys + ["seed", "client"]).agg(rows=("rows", "sum"), classes=("class", "nunique")).groupby(keys)
    a = a.join(size["classes"].mean()).join(size["rows"].min().rename("smallest_client")).join(size["rows"].max().rename("largest_client")).reset_index()
    return save("second_round_holdings", a.assign(testbed=a["testbed"].map(TESTBEDS)), 2)


def recall_table(runs, conf, parts, filed):
    """Recall on new attack recordings, by whether the client holds the attack type in the exclusive arm."""
    held = attack_rows(parts[(parts["arm"] == "exclusive") & (parts["k"] == 10)])
    held = held.assign(client=held["client"].astype(str)).groupby(["testbed", "alpha", "seed", "client"])["type"].apply(set)
    rows = []
    for testbed, name in TESTBEDS.items():
        m = Models(runs, conf, filed, testbed, "main")
        cube, benign = m.flat.reshape(len(m.units), *m.shape), m.names.index("Benign")
        types, attack = np.array([u.split("/")[0] for u in m.units]), m.strata != "Benign"
        fed = {(r.arm, r.alpha, r.seed): i for i, r in m.models.iterrows() if r.method == "fedavg"}
        for i, r in m.models[m.models["method"] == "local"].iterrows():
            known = np.isin(types, list(held.get((testbed, r.alpha, r.seed, r.client), set())))
            for label, pick in (("held", attack & known), ("not held", attack & ~known)):
                for method, j in (("local", i), ("fedavg", fed[r.arm, r.alpha, r.seed])):
                    cm = cube[pick, j].sum(0)
                    cm[benign] = 0
                    if cm.sum():
                        rows.append((name, label, method, r.arm, np.trace(cm) / cm.sum()))
    t = pd.DataFrame(rows, columns=["testbed", "attack_type", "method", "arm", "recall"])
    return save("second_round_recall", t.groupby(["testbed", "attack_type", "method", "arm"])["recall"].mean().reset_index())


if __name__ == "__main__":
    runs, conf, parts, filed = load_second()
    check(parts)
    scores_table(runs)
    holdings_table(parts)
    recall_table(runs, conf, parts, filed)
    parts_table(runs, conf, filed)
