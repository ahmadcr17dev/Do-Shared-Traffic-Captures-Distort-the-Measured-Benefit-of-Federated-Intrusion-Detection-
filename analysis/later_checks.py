"""Checks that were added after the run. They were not in the protocol.

    python analysis/later_checks.py

All of them use the stored predictions; no model is trained again. The intervals use 100,000 resamples
(about four minutes on two CPU cores), except the one for the cut test set (10,000).
"""
import numpy as np

from gains import ALPHAS, MAIN_ROLES, TESTBEDS, Counts, check, interval, load, macro_f1, save

RESAMPLES, BATCH = 100_000, 250
FLOOD = {"DoS": "Flood", "DDoS": "Flood"}


def limits(x, level=0.95, name="ci95"):
    return dict(zip((f"{name}_low", f"{name}_high"), interval(x, level)))


def attacks_of(q):
    """Name of the attack behind every unit. Benign blocks stay single units."""
    return np.array([u if s == "Benign" else u.split("/")[0] for u, s in zip(q.units, q.strata)])


def resample_with_seeds(q, rng):
    """Draw test recordings and, for each alpha, five of the five seeds with replacement."""
    per_seed = np.column_stack([q.change([a], [s]) for a in ALPHAS for s in range(5)])
    out = []
    for _ in range(RESAMPLES // BATCH):
        f = q.resample(rng, BATCH, BATCH) @ per_seed
        first, second = rng.integers(0, 5, (BATCH, 5)), rng.integers(5, 10, (BATCH, 5))
        out.append((np.take_along_axis(f, first, 1).mean(1) + np.take_along_axis(f, second, 1).mean(1)) / 2)
    return np.concatenate(out)


def left_out(q, w, groups, allowed=None):
    """Smallest and largest change of the gain when any one group of units is removed."""
    allowed = np.ones(len(groups), bool) if allowed is None else allowed
    values = [macro_f1(q.total - q.flat[allowed & (groups == g)].sum(0).reshape(q.shape)) @ w for g in sorted(set(groups[allowed]))]
    return min(values), max(values)


def stability_and_schemes(conf, recs, meta):
    rng, stability, schemes, missed = np.random.default_rng(7), [], [], []
    for testbed, name in TESTBEDS.items():
        q = Counts(conf, recs, meta, testbed, "new")
        w, attacks, attack_units = q.change(), attacks_of(q), q.strata != "Benign"
        for text, boot in (("recordings drawn", q.resample(rng, RESAMPLES, BATCH) @ w),
                           ("whole attacks drawn", q.resample(rng, RESAMPLES, BATCH, clusters=attacks) @ w),
                           ("recordings and seeds drawn", resample_with_seeds(q, rng))):
            low, high = interval(boot)
            stability.append({"testbed": name, "check": f"95% interval, {text}", "change": q.point @ w, "low": low, "high": high})
        low, high = left_out(q, w, q.units.to_numpy())
        stability.append({"testbed": name, "check": "range when any one recording is left out", "change": q.point @ w, "low": low, "high": high})
        low, high = left_out(q, w, attacks, attack_units)
        stability.append({"testbed": name, "check": "range when any one attack is left out", "change": q.point @ w, "low": low, "high": high})
        binary = {c: "Benign" if c == "Benign" else "Attack" for c in q.classes}
        for scheme, merge, sets in (("as trained", {}, ()), ("DoS and DDoS as one class", FLOOD, (ALPHAS,)), ("attack against benign", binary, (ALPHAS, [0.3], [5.0]))):
            m = Counts(conf, recs, meta, testbed, "new", merge=merge)
            for alphas in sets or (ALPHAS, [0.3], [5.0]):
                g, loc, v = m.weights(alphas), m.weights(alphas, "local"), m.change(alphas)
                row = {"testbed": name, "classes": scheme, "alpha": "both" if len(alphas) == 2 else f"{alphas[0]:g}", "local_shared": m.point @ loc["shared"], "local_exclusive": m.point @ loc["exclusive"],
                       "gain_shared": m.point @ g["shared"], "gain_exclusive": m.point @ g["exclusive"], "change": m.point @ v,
                       "gain_hidden_percent": 100 * (1 - (m.point @ g["shared"]) / (m.point @ g["exclusive"]))}
                if sets:
                    boot = m.resample(rng, RESAMPLES, BATCH) @ v
                    row.update({**limits(boot), **limits(boot, 0.90, "ci90")})
                schemes.append(row)
        benign, attack_rows = q.classes.index("Benign"), [i for i, c in enumerate(q.classes) if c != "Benign"]
        called_benign = 100 * q.total[:, attack_rows, benign].sum(1) / q.total[:, attack_rows].sum((1, 2))
        t = q.models.assign(missed=called_benign).groupby(["method", "alpha", "arm"])["missed"].mean().unstack("arm")
        missed += [{"testbed": name, "method": m, "alpha": a, "missed_percent_shared": r["shared"], "missed_percent_exclusive": r["exclusive"]} for (m, a), r in t.iterrows()]
    save("later_stability", stability)
    save("later_class_schemes", schemes)
    save("later_missed_attacks", missed, 2)


def cut_set(conf, recs, meta):
    """The cut test set of DataSense holds only one recording with reconnaissance rows."""
    rng, rows = np.random.default_rng(20261226), []
    q = Counts(conf, recs, meta, "iiot2025", "cut")
    w = q.change()
    for text, keep in (("all classes", None), ("without reconnaissance", np.array([c != "Reconnaissance" for c in q.classes]))):
        boot = q.resample(rng, 10_000, BATCH, keep=keep) @ w
        rows.append({"testbed": "DataSense", "classes": text, "change": macro_f1(q.total, keep) @ w, **limits(boot)})
    save("later_cut_set", rows)


def main():
    runs, conf, parts, recs, meta = load()
    check(runs, conf, parts)
    conf = conf[conf["role"].isin(MAIN_ROLES)]
    cut_set(conf, recs, meta)
    stability_and_schemes(conf, recs, meta)


if __name__ == "__main__":
    main()
