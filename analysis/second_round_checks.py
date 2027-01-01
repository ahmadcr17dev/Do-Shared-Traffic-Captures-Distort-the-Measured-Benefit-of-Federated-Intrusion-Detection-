"""Second round: checks added after the run (31 December 2026), all on stored predictions.

    python analysis/second_round_checks.py

They were not part of the second protocol. Writes results/tables/second_round_check_*.csv.
"""
import re

import numpy as np
import pandas as pd

from attack_type_control import ARMS, Models, attack_rows, load_second
from gains import TESTBEDS, interval, macro_f1, save

BOTH = [0.3, 5.0]


def differences(gain):
    return {"type_part": gain["types"] - gain["shared"], "recording_part": gain["exclusive"] - gain["types"], "whole": gain["exclusive"] - gain["shared"]}


def row(testbed, check, alpha, point, boot, pieces):
    out = {"testbed": testbed, "check": check, "alpha": alpha}
    for key, w in pieces.items():
        out[key] = float(point @ w)
        out[key + "_ci95_low"], out[key + "_ci95_high"] = interval(boot @ w)
    out["type_share"] = out["type_part"] / out["whole"]
    return out


def merged_floods(m, resamples=10_000, seed=7, batch=500):
    """Scores after DoS and DDoS are merged into one class in the stored predictions."""
    names = [n for n in m.names if n not in ("DDoS", "DoS")] + ["Flood"]
    to = [names.index("Flood" if n in ("DDoS", "DoS") else n) for n in m.names]
    cube, size = m.flat.reshape(len(m.units), *m.shape), len(names)
    small = np.zeros((len(m.units), m.shape[0], size, size), np.float32)
    for i, a in enumerate(to):
        for j, b in enumerate(to):
            small[:, :, a, b] += cube[:, :, i, j]
    flat, rng, out = small.reshape(len(small), -1), np.random.default_rng(seed), []
    for _ in range(resamples // batch):
        w = np.zeros((batch, len(flat)), np.float32)
        for s in np.unique(m.strata):
            g = np.flatnonzero(m.strata == s)
            w[:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=batch)
        out.append(macro_f1((w @ flat).reshape(batch, m.shape[0], size, size)))
    return macro_f1(small.sum(0)), np.concatenate(out)


def seeds_drawn(m, boot):
    """Recordings and seeds are both drawn with replacement."""
    rng, info = np.random.default_rng(3), m.models
    pick, total = rng.integers(0, 5, size=(len(boot), 2, 5)), {a: np.zeros(len(boot)) for a in ARMS}
    for j, alpha in enumerate(BOTH):
        for arm in ARMS:
            per_seed = []
            for s in range(5):
                here = (info["arm"] == arm) & (info["alpha"] == alpha) & (info["seed"] == s)
                fed = info["method"] == "fedavg"
                per_seed.append(boot @ np.asarray((here & fed) / (here & fed).sum() - (here & ~fed) / (here & ~fed).sum()))
            total[arm] += np.take_along_axis(np.stack(per_seed, 1), pick[:, j], 1).mean(1) / 2
    return differences(total)


def size_weighted(m, parts, testbed):
    """The local-only mean weights clients by their number of rows."""
    p = parts[(parts["testbed"] == testbed) & (parts["k"] == 10) & (parts["arm"] == "exclusive")]
    rows = p.groupby(["alpha", "seed", "client"])["rows"].sum()
    gain = {a: np.zeros(len(m.models)) for a in ARMS}
    for i, r in enumerate(m.models.itertuples()):
        gain[r.arm][i] = 0.1 if r.method == "fedavg" else -0.1 * rows[r.alpha, r.seed, int(r.client)] / rows[r.alpha, r.seed].sum()
    return differences(gain)


def without_port(attack_type):
    return re.sub(r"-?PORTS?-?.*$", "", re.sub(r"\d+$", "", attack_type.upper().replace("_", "-"))).strip("-")


def recall_groups(m, parts, testbed, name):
    """Recall on new attack recordings by what the client holds in the exclusive arm."""
    p = parts[(parts["testbed"] == testbed) & (parts["k"] == 10) & (parts["arm"] == "exclusive")].assign(client=lambda x: x["client"].astype(str))
    a, keys = attack_rows(p), ["alpha", "seed", "client"]
    types = a.groupby(keys)["type"].apply(set)
    plain = a.assign(type=a["type"].map(without_port)).groupby(keys)["type"].apply(set)
    classes = p[p["class"] != "Benign"].groupby(keys)["class"].apply(set)
    cube, benign = m.flat.reshape(len(m.units), *m.shape), m.names.index("Benign")
    flood = [m.names.index(n) for n in ("DDoS", "DoS")]
    kind = np.array([u.split("/")[0] for u in m.units])
    bare, attack = np.array([without_port(t) for t in kind]), m.strata != "Benign"
    fed = {(r.arm, r.alpha, r.seed): i for i, r in m.models.iterrows() if r.method == "fedavg"}
    rows = []
    for i, r in m.models[m.models["method"] == "local"].iterrows():
        k = (r.alpha, r.seed, r.client)
        t, b, c = np.isin(kind, list(types.get(k, set()))), np.isin(bare, list(plain.get(k, set()))), np.isin(m.strata, list(classes.get(k, set())))
        groups = {"type held": t, "type not held, class held": ~t & c, "class not held": ~t & ~c, "only another port held": ~t & c & b, "attack not held on any port": ~t & c & ~b}
        for label, g in groups.items():
            for method, j in (("local", i), ("fedavg", fed[r.arm, r.alpha, r.seed])):
                cm = cube[attack & g, j].sum(0)
                cm[benign] = 0
                n = cm.sum()
                rows.append({"testbed": name, "group": label, "method": method, "arm": r.arm, "rows": n, "recall": np.trace(cm) / n if n else np.nan,
                             "as_benign": cm[:, benign].sum() / n if n else np.nan, "other_flood_class": (cm[flood[0], flood[1]] + cm[flood[1], flood[0]]) / n if n else np.nan})
    return pd.DataFrame(rows).groupby(["testbed", "group", "method", "arm"]).agg(
        rows=("rows", "sum"), recall=("recall", "mean"), as_benign=("as_benign", "mean"), other_flood_class=("other_flood_class", "mean")).reset_index()


if __name__ == "__main__":
    runs, conf, parts, filed = load_second()
    checks, groups, per_class = [], [], []
    for testbed, name in TESTBEDS.items():
        m = Models(runs, conf, filed, testbed, "main")
        boot, main = m.resample(), differences({a: m.gain(a, BOTH) for a in ARMS})
        point, small = merged_floods(m)
        for label, alphas in (("0.3", [0.3]), ("5", [5.0]), ("both", BOTH)):
            checks.append(row(name, "DoS and DDoS merged", label, point, small, differences({a: m.gain(a, alphas) for a in ARMS})))
        checks.append(row(name, "local clients weighted by size", "both", m.point, boot, size_weighted(m, parts, testbed)))
        drawn, out = seeds_drawn(m, boot), {"testbed": name, "check": "recordings and seeds drawn", "alpha": "both"}
        for key, v in drawn.items():
            out[key] = float(m.point @ main[key])
            out[key + "_ci95_low"], out[key + "_ci95_high"] = interval(v)
        checks.append({**out, "type_share": out["type_part"] / out["whole"]})
        groups.append(recall_groups(m, parts, testbed, name))
        cm = m.total
        f1 = 2 * np.einsum("mii->mi", cm) / np.maximum(cm.sum(2) + cm.sum(1), 1)
        for c, n in enumerate(m.names):
            per_class.append({"testbed": name, "class": n, **{k: float(w @ f1[:, c]) for k, w in main.items()}})
    save("second_round_check_parts", checks)
    save("second_round_check_recall", pd.concat(groups))
    save("second_round_check_classes", per_class)
    a = attack_rows(parts[parts["k"] == 10])
    total = a[a["arm"] == "shared"].groupby(["testbed", "class"])["type"].nunique()
    h = a.groupby(["testbed", "alpha", "arm", "seed", "client", "class"])["type"].nunique().rename("types").reset_index()
    h["share"] = h["types"] / [total[x] for x in zip(h["testbed"], h["class"])]
    h = h.groupby(["testbed", "alpha", "arm"])["share"].agg(["mean", "median"]).reset_index()
    save("second_round_check_types_per_class", h.assign(testbed=h["testbed"].map(TESTBEDS)))
