"""Numbers of the main analysis and of the checks that were planned before the run.

    python analysis/main_results.py

Reads results/phase1_results.zip and writes the tables to results/tables/.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import beta

from gains import ALPHAS, FEDERATED, MAIN_ROLES, TESTBEDS, Counts, check, interval, load, save, wilcoxon

SEED = 20261224


def ci(prefix, x, level):
    return dict(zip((f"{prefix}_low", f"{prefix}_high"), interval(x, level)))


def partitions(parts):
    """Table 4 of the paper."""
    rows, d = [], parts[parts["pool"] == "dedup"]
    for testbed, name in TESTBEDS.items():
        for a in ALPHAS:
            q = d[(d["testbed"] == testbed) & (d["alpha"] == a)]
            ex, sh = q[q["arm"] == "exclusive"], q[q["arm"] == "shared"]
            size, attack = ex.groupby(["seed", "client"])["rows"].sum(), ~q["recording_id"].str.contains("|m", regex=False)
            held = q[attack].groupby(["arm", "seed", "client"])["recording_id"].nunique().groupby("arm").mean()
            rows.append({"testbed": name, "alpha": a, "recordings_and_blocks": ex["recording_id"].nunique(),
                         "clients_per_recording_shared": sh.groupby(["seed", "recording_id"])["client"].nunique().mean(),
                         "classes_per_client": ex.groupby(["seed", "client"])["class"].nunique().mean(),
                         "smallest_client": size.min(), "largest_client": size.max(),
                         "attack_recordings_per_client_exclusive": held["exclusive"], "attack_recordings_per_client_shared": held["shared"]})
    save("table4_partitions", rows, 1)


def main_analysis(conf, recs, meta):
    """Table 5, the test over the ten pairs, and recall by class."""
    rng, gain, recall, other, p = np.random.default_rng(SEED), [], [], [], {}
    for testbed, name in TESTBEDS.items():
        for test_set in ("new", "seen", "cut"):
            q = Counts(conf, recs, meta, testbed, test_set)
            boot, attacks = q.resample(rng), int((q.strata != "Benign").sum())
            for label, alphas in (("0.3", [0.3]), ("5", [5.0]), ("both", ALPHAS)):
                g, loc, fed, w = q.weights(alphas), q.weights(alphas, "local"), q.weights(alphas, "fedavg"), q.change(alphas)
                few = {} if attacks < 10 else {**ci("ci95", boot @ w, 0.95), **ci("ci90", boot @ w, 0.90)}      # too few recordings for an interval
                gain.append({"testbed": name, "test_set": test_set, "attack_recordings": attacks, "alpha": label, "local_shared": q.point @ loc["shared"], "local_exclusive": q.point @ loc["exclusive"],
                             "fedavg_shared": q.point @ fed["shared"], "fedavg_exclusive": q.point @ fed["exclusive"],
                             "gain_shared": q.point @ g["shared"], "gain_exclusive": q.point @ g["exclusive"], "change": q.point @ w, **few})
            if test_set == "new":
                pairs = q.pairs()
                d = pairs["exclusive"] - pairs["shared"]
                p[name] = wilcoxon(d)
                other += [{"what": f"{name}: smallest change of the gain among the ten pairs", "value": d.min()}]
                rate = np.einsum("mii->mi", q.total) / np.maximum(q.total.sum(-1), 1)
                mean = q.models[["arm", "method"]].assign(**{c: rate[:, i] for i, c in enumerate(q.classes)}).groupby(["method", "arm"]).mean()
                for m, c in itertools.product(("local", "fedavg"), q.classes):
                    sh, ex = mean.loc[(m, "shared"), c], mean.loc[(m, "exclusive"), c]
                    recall.append({"testbed": name, "method": m, "class": c, "recall_shared": sh, "recall_exclusive": ex, "change": ex - sh})
    order = sorted(p, key=p.get)                                      # Holm's correction for two testbeds
    first = min(1.0, 2 * p[order[0]])
    other += [{"what": f"{order[0]}: Holm-adjusted p", "value": first}, {"what": f"{order[1]}: Holm-adjusted p", "value": min(1.0, max(first, p[order[1]]))}]
    q = Counts(conf, recs, meta, "iiot2025", "new", [0.3], pool="nodedup")
    boot, w = q.resample(rng), q.change([0.3])
    check_rows = [{"check": "duplicates kept, alpha 0.3", "testbed": "DataSense", "change": q.point @ w, **ci("ci95", boot @ w, 0.95)}]
    save("table5_gain", gain)
    save("recall_by_class", recall)
    return check_rows, other


def planned_checks(conf, recs, meta):
    """Mixing levels, learning rates tuned on the exclusive arm, the second model, and RQ3 (seen against new recordings)."""
    rng, rows = np.random.default_rng(SEED + 1), []
    grid = conf[(conf["role"] == "grid") & (conf["testbed"] == "iiot2025")]
    Counts(pd.concat([grid, conf[conf["role"] == "mixing"]]), recs, meta, "iiot2025", "new", arms=("exclusive", "mix25", "mix50", "shared")).resample(rng)
    changed = [m for m in ("local", "fedavg") if meta["tuned_exclusive"][m] != meta["tuned"][m]]
    data = pd.concat([grid[~grid["method"].isin(changed)], conf[conf["role"] == "tuning_check"]])
    for text, testbed, source, alphas in (("learning rates tuned on the exclusive arm", "iiot2025", data, ALPHAS),
                                          ("second model (CNN), alpha 0.3", "iiot2025", conf[conf["role"] == "second_model"], [0.3]),
                                          ("second model (CNN), alpha 0.3", "ciciot2023", conf[conf["role"] == "second_model"], [0.3])):
        q = Counts(source, recs, meta, testbed, "new", alphas)
        boot, w = q.resample(rng), q.change(alphas)
        rows.append({"check": text, "testbed": TESTBEDS[testbed], "change": q.point @ w, **ci("ci95", boot @ w, 0.95)})
    rng = np.random.default_rng(SEED + 2)
    arms = ("exclusive", "mix25", "mix50", "shared")
    q = Counts(pd.concat([grid, conf[conf["role"] == "mixing"]]), recs, meta, "iiot2025", "new", arms=arms)
    boot, g, mixing = q.resample(rng), q.weights(), []
    for arm, share in zip(arms, (0, 25, 50, 100)):
        gone = lambda v: 100 * (v @ g["exclusive"] - v @ g[arm]) / (v @ g["exclusive"] - v @ g["shared"])
        mixing.append({"rows_dealt_at_random_percent": share, "gain": q.point @ g[arm], "difference_removed_percent": gone(q.point), **ci("ci95", gone(boot), 0.95)})
    save("mixing_levels", mixing)
    own = pd.concat([grid[~((grid["arm"] == "exclusive") & (grid["method"] == "local"))], conf[(conf["role"] == "tuning_check") & (conf["arm"] == "exclusive")]])
    q = Counts(own, recs, meta, "iiot2025", "new")
    boot, w = q.resample(rng), q.change()
    rows.append({"check": "each arm with its own tuned rates", "testbed": "DataSense", "change": q.point @ w, **ci("ci95", boot @ w, 0.95)})
    main, other = conf[conf["role"].isin(MAIN_ROLES)], []
    for testbed, name in TESTBEDS.items():
        point, boot = {}, {}
        for test_set in ("new", "seen"):
            q = Counts(main, recs, meta, testbed, test_set)
            boot[test_set], point[test_set] = q.resample(rng) @ q.change(), q.point @ q.change()
        other.append({"what": f"{name}: change on seen minus change on new recordings (RQ3)", "value": point["seen"] - point["new"],
                      **ci("ci95", boot["seen"] - boot["new"], 0.95), **ci("ci90", boot["seen"] - boot["new"], 0.90)})
    return rows, other


def methods(runs):
    """Scores of all methods, RQ2 and the noise floor."""
    d = runs[(runs["test_set"] == "new") & (runs["pool"] == "dedup") & runs["role"].isin(MAIN_ROLES)]
    f = d.groupby(["testbed", "arm", "alpha", "seed", "method"], dropna=False)["macro_f1"].mean()
    rows, other = [], []
    for testbed, name in TESTBEDS.items():
        for m in ["local"] + FEDERATED:
            rows.append({"testbed": name, "method": m, **{arm: f.xs((testbed, arm, m), level=("testbed", "arm", "method")).mean() for arm in ("shared", "exclusive")}})
        central = d[(d["testbed"] == testbed) & (d["method"] == "centralised")]["macro_f1"].mean()
        rows.append({"testbed": name, "method": "centralised", "shared": central, "exclusive": central})
        fed = runs[(runs["testbed"] == testbed) & (runs["role"] == "grid") & (runs["method"] == "fedavg")].groupby("test_set")["macro_f1"].mean()
        other.append({"what": f"{name}: FedAvg on seen minus new recordings", "value": fed["seen"] - fed["new"]})
        for m in ("local", "fedavg"):
            grid = runs[(runs["testbed"] == testbed) & (runs["role"] == "grid") & (runs["method"] == m) & (runs["test_set"] == "new")]
            for arm in ("shared", "exclusive"):
                other.append({"what": f"{name}: false-positive rate on benign traffic in percent, {m}, {arm}", "value": 100 * grid[grid["arm"] == arm]["benign_fpr"].mean()})
    save("method_scores", rows)
    t = f.unstack("method")[FEDERATED].dropna()
    t = t[t.index.get_level_values("arm").isin(["exclusive", "shared"])]
    best = t.idxmax(axis=1)
    pair = best.unstack("arm")
    k, n = int((pair["exclusive"] != pair["shared"]).sum()), len(pair)
    seeds = [x != y for _, g in best.groupby(level=["testbed", "arm", "alpha"]) for x, y in itertools.combinations(g, 2)]
    ex, lead = t.xs("exclusive", level="arm"), t.apply(lambda r: r.nlargest(2).iloc[0] - r.nlargest(2).iloc[1], axis=1)
    other += [{"what": f"RQ2: best method differs between the arms, percent of {n} pairs", "value": 100 * k / n,
               "ci95_low": 100 * beta.ppf(0.025, k, n - k + 1), "ci95_high": 100 * beta.ppf(0.975, k + 1, n - k)},
              {"what": f"RQ2: best method differs between two seeds, percent of {len(seeds)} comparisons", "value": 100 * np.mean(seeds)},
              {"what": "RQ2: cost of choosing the method on the shared arm", "value": np.mean([ex.loc[i].max() - ex.loc[i, pair.loc[i, "shared"]] for i in pair.index])},
              {"what": "RQ2: lead of the best method over the second, median", "value": lead.median()}]
    h = f[f.index.get_level_values("testbed") == "iiot2025"].xs(0.3, level="alpha").unstack("method")
    g = (h["fedavg"] - h["local"]).unstack("arm")
    gap = g["shared"] - g["shared2"]
    return other + [{"what": "Noise floor: mean absolute difference between two shared partitions", "value": gap.abs().mean()},
                    {"what": "Noise floor: largest absolute difference", "value": gap.abs().max()}]


def main():
    runs, conf, parts, recs, meta = load()
    check(runs, conf, parts)
    partitions(parts)
    checks, other = main_analysis(conf[conf["role"].isin(MAIN_ROLES)], recs, meta)
    more, rq3 = planned_checks(conf, recs, meta)
    save("planned_checks", checks + more)
    for testbed, name in TESTBEDS.items():
        pool = meta["pools"][f"{testbed}_dedup"]
        other += [{"what": f"{name}: missing input values in the training pool, percent", "value": 100 * pool["missing_input_share"]},
                  {"what": f"{name}: new test rows with the same inputs as a training row, percent",
                   "value": 100 * pool["test_rows_whose_inputs_also_occur_in_training"]["new"] / pool["test_rows"]["new"]}]
    save("other_numbers", other + rq3 + methods(runs))


if __name__ == "__main__":
    main()
