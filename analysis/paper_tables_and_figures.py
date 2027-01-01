#!/usr/bin/env python3
"""Write the tables and Figures 2 and 3 of the paper from the result files.

    python analysis/paper_tables_and_figures.py

Third round: results/phase3_results.zip. Settings that only the second round has: results/tables/second_round_*.csv
(four decimals, so a last digit can differ by 1 from the paper). Output: results/paper/.
"""
import argparse
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TEMP = tempfile.TemporaryDirectory()
VERIFIED, FINAL, ZIP = HERE / "results" / "tables", Path(TEMP.name), HERE / "results" / "phase3_results.zip"
PAPER = HERE / "results" / "paper"
TITLE = "Hidden Attack Types Distort the Measured Benefit of Federated Intrusion Detection: A Matched-Partition Study on IoT Traffic"
TESTBEDS, MARGIN = ["DataSense", "CICIoT2023", "N-BaIoT"], 0.02
ARMS = {"shared": "Shared", "types": "Type-matched", "types_blocks": "Type-and-block", "exclusive": "Exclusive", "clusters": "Clusters"}
PLANNED_RUNS = {"main": 300, "merged_floods": 120, "methods": 270, "new_testbed_checks": 90, "clients": 180, "cluster_number": 120}
SETTINGS = [("main", "Main setting"), ("merged floods", "One flood class"), ("fedprox", "FedProx"), ("fedadam", "FedAdam"), ("fedper", "FedPer"),
            ("common scaling", "Common input scaling"), ("attack detection", "Attack detection"), ("5 clients", "5 clients"), ("20 clients", "20 clients")]
NOT_PLANNED = {("merged floods", "N-BaIoT"): "does not apply", ("20 clients", "N-BaIoT"): "no valid partition"}


class Store:
    """All values that exist, each with the file it comes from."""

    def __init__(self):
        self.parts, self.gains, self.recall, self.holdings, self.data, self.other, self.source = {}, {}, {}, {}, {}, {}, {}

    # ---- second round
    def read_verified(self):
        name = {"two classes": "attack detection"}
        for r in pd.read_csv(VERIFIED / "second_round_parts.csv").to_dict("records"):
            a = f"{name.get(r['stage'], r['stage'])}/{r['testbed']}"
            self._parts(a, str(r["alpha"]), r, "second_round_parts.csv")
        checks = {"DoS and DDoS merged": "merged after training", "local clients weighted by size": "size weighted"}
        for r in pd.read_csv(VERIFIED / "second_round_check_parts.csv").to_dict("records"):
            if r["check"] in checks:
                self._parts(f"{checks[r['check']]}/{r['testbed']}", str(r["alpha"]), r, "second_round_check_parts.csv")
        s = pd.read_csv(VERIFIED / "second_round_scores.csv")
        s["alpha"] = s["alpha"].map("{:g}".format)
        for (role, k, tb), d in s.groupby(["role", "k", "testbed"]):
            stage = {"types": "main", "clients": f"{k} clients", "classes": "attack detection"}.get(role)
            if stage is None:
                continue
            table = d.pivot_table(index=["alpha", "arm"], columns="method", values="macro_f1")
            for arm in table.index.get_level_values("arm").unique():
                one = {al: table.loc[(al, arm)] for al in ("0.3", "5")}
                for al, use in (("0.3", ["0.3"]), ("5", ["5"]), ("both", ["0.3", "5"])):
                    loc, fed = (np.mean([one[x][m] for x in use]) for m in ("local", "fedavg"))
                    self.gains[f"{stage}/{tb}", al, arm] = {"local": loc, "federated": fed, "gain": fed - loc}
                    self.source[f"{stage}/{tb}", al, arm] = "second_round_scores.csv"
        p = pd.read_csv(VERIFIED / "second_round_parts.csv")                    # the gains of this file are rounded once, not twice
        for r in p.to_dict("records"):
            for arm in ("shared", "types", "exclusive"):
                key = (f"{name.get(r['stage'], r['stage'])}/{r['testbed']}", str(r["alpha"]), arm)
                if key in self.gains:
                    self.gains[key]["gain"] = r[f"gain_{arm}"]
        for r in pd.read_csv(VERIFIED / "second_round_check_recall.csv").to_dict("records"):
            self.recall[r["testbed"], r["group"], r["method"], r["arm"]] = (r["recall"], r["rows"])
        for r in pd.read_csv(VERIFIED / "second_round_holdings.csv").to_dict("records"):
            if r["k"] == 10:
                self.holdings[r["testbed"], f"{r['alpha']:g}", r["arm"]] = {k: r[k] for k in ("recordings", "attack_types", "classes", "smallest_client", "largest_client")}

    def _parts(self, analysis, alpha, r, source):
        for c in ("type_part", "recording_part", "whole", "type_share"):
            if c in r and pd.notna(r[c]):
                v = {"value": r[c], **{f"ci{q}_{e}": r.get(f"{c}_ci{q}_{e}", np.nan) for q in (95, 90) for e in ("low", "high")}}
                v["verdict"] = verdict(v)
                self.parts[analysis, alpha, c] = v
                self.source[analysis, alpha, c] = source

    # ---- third round
    def read_final(self, folder, allow_test):
        config, answers = json.loads((folder / "experiment_config.json").read_text()), json.loads((folder / "hypotheses.json").read_text())
        test = bool(config.get("quick_test") or answers.get("quick_test"))
        if test and not allow_test:
            sys.exit("STOPPED: these files come from a quick test (QUICK_TEST = True). They are no results and must not enter the paper.")
        if TITLE not in json.dumps(config):
            sys.exit("STOPPED: the title in experiment_config.json is not the locked title. Are these files from the right notebook?")
        notes, old = [], dict(self.parts)
        raw = pd.read_csv(folder / "raw_results.csv", usecols=["run_id", "stage"]).drop_duplicates()
        for stage, n in PLANNED_RUNS.items():
            have = int((raw["stage"] == stage).sum())
            notes.append(f"runs in stage {stage}: {have} of {n}" + ("" if have == n else "  <-- incomplete"))
        t = pd.read_csv(folder / "confidence_intervals.csv", dtype={"alpha": str})
        again = set(t["analysis"].str.replace(", ", "/"))
        self.parts = {k: v for k, v in self.parts.items() if k[0] not in again}        # never mix two rounds in one analysis
        for r in t.to_dict("records"):
            key = (r["analysis"].replace(", ", "/"), r["alpha"], r["contrast"])
            self.parts[key], self.source[key] = r, "confidence_intervals.csv"
        g = pd.read_csv(folder / "gains.csv", dtype={"alpha": str})
        for r in g.to_dict("records"):
            key = (r["analysis"].replace(", ", "/"), r["alpha"], r["arm"])
            self.gains[key], self.source[key] = {k: r[k] for k in ("local", "federated", "gain")}, "gains.csv"
        both = [abs(self.parts[k]["value"] - old[k]["value"]) for k in old if k in self.parts and k[2] != "type_share" and k[0].split("/")[0] == "main" and k[0] in again]
        if both:
            self.other["x:replication"] = f"{max(both):.4f}"
            notes.append(f"largest difference between the third and the second round in the main setting: {max(both):.4f}" + ("" if max(both) < 0.005 else "  <-- look at this before using the results"))
        if (folder / "recall_by_group.csv").exists():
            for r in pd.read_csv(folder / "recall_by_group.csv").to_dict("records"):
                self.recall[r["testbed"], r["group"], r["method"], r["arm"]] = (r["recall"], r["rows"])
        c = pd.read_csv(folder / "client_partitions.csv")
        c = c[c["k"] == 10]
        for (tb, al, arm), d in c.groupby(["testbed", "alpha", "arm"]):
            self.holdings[tb, f"{al:g}", arm] = {"recordings": d["attack_recordings"].mean(), "attack_types": d["attack_types"].mean(), "classes": d["classes"].mean(), "smallest_client": d["rows"].min(), "largest_client": d["rows"].max()}
        d = pd.read_csv(folder / "dataset_statistics.csv")
        for r in d.to_dict("records"):
            self.data[r["testbed"], r["class"]] = r
        for tb, e in d.groupby("testbed"):
            self.data[tb, "all"] = {"training_rows": e["training_rows"].sum(), "new_test_rows": e["new_test_rows"].sum()}
        a = pd.read_csv(folder / "cluster_agreement.csv")
        for (tb, m), e in a.groupby(["testbed", "clusters"]):
            self.other[f"purity:{tb}:{m}"] = e["purity"].mean()
        for h, v in answers["answers"].items():
            for k, x in (v.items() if isinstance(v, dict) else [(None, v)]):
                if x != "not answered":
                    self.other[f"q:{h}" + (f":{k}" if k else "")] = x
        notes.append("title rule: " + str(answers["answers"].get("title")))
        if "contradicted" in str(answers["answers"].get("title")):
            notes.append("<-- THE RESULTS CONTRADICT THE LOCKED TITLE. Do not finish the paper before this is discussed.")
        v = json.loads((folder / "partition_validation.json").read_text())
        notes.append("partitions equal to the earlier rounds: " + ", ".join(f"{k}: {x.get('partitions_equal_to_earlier_rounds')}" for k, x in v["partitions"].items()))
        return notes, test

    # ---- keys used in the text
    def text(self, key):
        """LaTeX text of a key, or None if its source is missing."""
        kind, *rest = key.split(":")
        if key in self.other:
            return str(self.other[key])
        if kind == "g":
            v = self.gains.get(tuple(rest[:3]))
            return None if v is None else num(v[rest[3]])
        if kind == "d":
            v = self.data.get(tuple(rest[:2]))
            return None if v is None else thousands(v[rest[2]])
        v = self.parts.get(tuple(rest)) if kind in "eEcnvwpP" else None
        if v is None and rest[-1] == "type_share" and (rest[0], rest[1], "whole") in self.parts and kind in "pP":
            return "[no share: the whole change may be zero]"                                # rewrite this sentence by hand
        if v is None or (kind in "eEcP" and pd.isna(v["ci95_low"])) or (kind == "n" and pd.isna(v["ci90_low"])):
            return None
        pc = lambda x: f"{100 * x:.0f}\\%"
        return {"v": lambda: num(v["value"]), "c": lambda: f"{num(v['ci95_low'])} to {num(v['ci95_high'])}", "n": lambda: f"{num(v['ci90_low'])} to {num(v['ci90_high'])}",
                "e": lambda: f"{num(v['value'])} (95\\% CI {num(v['ci95_low'])} to {num(v['ci95_high'])})", "E": lambda: f"{num(v['value'])} ({num(v['ci95_low'])} to {num(v['ci95_high'])})",
                "w": lambda: v["verdict"], "p": lambda: pc(v["value"]), "P": lambda: f"{pc(v['value'])} ({pc(v['ci95_low'])} to {pc(v['ci95_high'])})"}[kind]()


def describe(key):
    """File, rows and columns that will fill a key."""
    kind, *rest = key.split(":")
    if kind == "x":
        return "confidence_intervals.csv", "main, DataSense and main, CICIoT2023", "value, against the second round"
    if kind == "q":
        return "hypotheses.json", "answers", " / ".join(rest)
    if kind == "g":
        return "gains.csv", f"analysis = {rest[0].replace('/', ', ')}; alpha = {rest[1]}; arm = {rest[2]}", rest[3]
    if kind == "d":
        return "dataset_statistics.csv", f"testbed = {rest[0]}; " + ("sum over classes" if rest[1] == "all" else f"class = {rest[1]}"), rest[2]
    columns = {"v": "value", "c": "ci95_low, ci95_high", "n": "ci90_low, ci90_high", "e": "value, ci95_low, ci95_high", "E": "value, ci95_low, ci95_high", "w": "verdict", "p": "value", "P": "value, ci95_low, ci95_high"}[kind]
    return "confidence_intervals.csv", f"analysis = {rest[0].replace('/', ', ')}; alpha = {rest[1]}; contrast = {rest[2]}", columns


def num(x, digits=3):
    s = f"{abs(x):.{digits}f}"
    return ("$-$" if x < 0 and float(s) != 0 else "") + s


def thousands(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def verdict(v):
    if pd.isna(v["ci90_low"]):
        return None
    sign = "above zero" if v["ci95_low"] > 0 else "below zero" if v["ci95_high"] < 0 else "zero not excluded"
    size = "negligible" if -MARGIN < v["ci90_low"] and v["ci90_high"] < MARGIN else "relevant" if v["ci90_low"] > MARGIN or v["ci90_high"] < -MARGIN else "size undecided"
    return f"{sign}, {size}"


# ---------------------------------------------------------------- tables
CELLS = []                                    # every pending table cell with its source


def cell(value, table, row, column, source):
    if value is None:
        CELLS.append((table, row, column, *source))
        return "\\pendcell"
    return value


def table(caption, label, spec, rows, note="", colsep="3pt", font="footnotesize"):
    return ("%% written by generate_latex_results.py\n\\begin{table}[!htbp]\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\footnotesize\n\\centering\n\n\\begin{tblr}{width=\\textwidth,colsep=" + colsep
            + ",colspec={" + spec + "},hlines,vlines,rowsep=1pt,rows={valign=m},cells={font=\\" + font + "},}\n" + "\n".join(" & ".join(r) + " \\\\" for r in rows) + "\n\\end{tblr}\n"
            + (f"\n\\vspace{{3pt}}\n\\footnotesize\n{note}\n" if note else "") + "\\end{table}\n")


def b(x):
    return f"\\textbf{{{x}}}"


def tab_data(S):
    """Table of recordings. The counts of DataSense and CICIoT2023 were checked in the audit of the first two rounds; those of N-BaIoT follow from its file list."""
    old = [("DDoS", "78", "65", "13", "25", "176", "145", "31", "12"), ("DoS", "126", "105", "21", "37", "38", "31", "7", "4"), ("Reconnaissance", "233", "193", "40", "9", "5", None), ("Spoofing", "60", "49", "11", "3", "3", None),
           ("Mirai", "16", None, "76", "62", "14", "3"), ("Brute force", "8", None, "1", None), ("Web", "5", None, "6", None)]
    n = {"Mirai": ["35", "25", "10", "5"], "Gafgyt": ["45", "35", "10", "5"]}
    rows = [["", "\\SetCell[c=4]{c}" + b("DataSense"), "", "", "", "\\SetCell[c=4]{c}" + b("CICIoT2023 (pieces)"), "", "", "", "\\SetCell[c=4]{c}" + b("N-BaIoT (files)"), "", "", ""],
            [b("Class")] + [b(x) for x in ("All", "Train", "New", "Types")] * 3]
    for name, *c in old:
        line, at = [name], 0
        for _ in range(2):
            if c[at + 1] is None:
                line += [c[at], "\\SetCell[c=3]{c}dropped", "", ""]
                at += 2
            else:
                line += c[at:at + 4]
                at += 4
        rows.append(line + n.get(name, ["--"] * 4))
    rows.append(["Gafgyt"] + ["--"] * 8 + n["Gafgyt"])
    d = S.data.get(("N-BaIoT", "Benign"))
    get = lambda k: cell(None if d is None else thousands(d[k]) + "\\textsuperscript{a}", "tab:data", "Benign, N-BaIoT", k, ("dataset_statistics.csv", "testbed = N-BaIoT; class = Benign", k))
    rows.append(["Benign", "1", "470\\textsuperscript{a}", "184\\textsuperscript{a}", "--", "4", "1{,}200\\textsuperscript{a}", "482\\textsuperscript{a}", "--", "9", get("training_units"), get("new_test_units"), "--"])
    emptied = 0
    for r in (r for r in rows[2:-1] if r[0] in n):                                          # the file list is a plan until the run confirms it
        e = S.data.get(("N-BaIoT", r[0]))
        if e is None:
            continue
        have = int(e["filed_recordings_in_training"])                                       # files that still have rows after duplicates were removed
        if int(e["attack_types"]) != int(n[r[0]][3]) or not 0 <= int(n[r[0]][1]) - have <= 2:
            sys.exit(f"STOPPED: recordings of {r[0]} in dataset_statistics.csv differ from the plan.")
        emptied += int(n[r[0]][1]) - have
        r[10] = str(have) + ("\\textsuperscript{b}" if have < int(n[r[0]][1]) else "")
    return table("Recordings per Class: All, Those with Training Rows, New Ones for Testing, and Attack Types in Training", "tab:data", "X[1.75,l] " + "X[0.55,c] X[0.8,c] X[0.65,c] X[0.75,c] " * 3, rows,
                 "\\textsuperscript{a} Blocks: 60\\,s in the first two testbeds, 500 rows in N-BaIoT. A dash means that the class does not exist in the testbed." + (" \\textsuperscript{b} One file had no rows left after duplicates were removed." if emptied == 1 else ""), "2pt")


def tab_partitions(S):
    rows = [[b(x) for x in ("Testbed", "$\\alpha$", "Arm", "Recordings\\textsuperscript{a}", "Attack Types\\textsuperscript{a}", "Classes", "Rows per Client\\textsuperscript{b}")]]
    for tb in TESTBEDS:
        for al in ("0.3", "5"):
            for i, arm in enumerate(ARMS):
                if arm == "types_blocks":
                    continue                                                                # its attack rows are those of the type-matched arm
                v = S.holdings.get((tb, al, arm))
                src = lambda c: ("client_partitions.csv", f"testbed = {tb}; alpha = {al}; k = 10; arm = {arm}; mean over clients and seeds", c)
                f = lambda c, form: cell(None if v is None else form(v[c]), "tab:partitions", f"{tb}, alpha {al}, {ARMS[arm]}", c, src({"recordings": "attack_recordings"}.get(c, c)))
                rows.append([tb if al == "0.3" and i == 0 else "", al if i == 0 else "", ARMS[arm], f("recordings", "{:.0f}".format), f("attack_types", "{:.0f}".format), f("classes", "{:.1f}".format),
                             "\\pendcell" if v is None else f"{thousands(v['smallest_client'])} to {thousands(v['largest_client'])}"])
                if v is None:
                    CELLS.append(("tab:partitions", f"{tb}, alpha {al}, {ARMS[arm]}", "rows per client", "client_partitions.csv", f"testbed = {tb}; alpha = {al}; k = 10; arm = {arm}", "rows (minimum and maximum)"))
    return table("What a Client Holds, Mean over Ten Clients and Five Seeds", "tab:partitions", "X[1.05,l] X[0.35,c] X[1.25,l] X[1.2,c] X[1.25,c] X[0.75,c] X[1.6,c]", rows,
                 "\\textsuperscript{a} Attack rows only. The training rows cover 74 attack types in DataSense, 19 in CICIoT2023 and 10 in N-BaIoT. \\textsuperscript{b} Smallest to largest client, all rows. The type-and-block arm has the attack rows of the type-matched and the benign rows of the exclusive arm.", "4pt")


def tab_gain(S):
    rows = [["", ""] + sum([["\\SetCell[c=3]{c}" + b(x), "", ""] for x in ("$\\alpha$ = 0.3", "$\\alpha$ = 5")], []) + [b("Both")], [b("Testbed"), b("Arm")] + [b(x) for x in ("Local", "FedAvg", "$G$")] * 2 + [b("$G$")]]
    for tb in TESTBEDS:
        for i, arm in enumerate(ARMS):
            line = [tb if i == 0 else "", ARMS[arm]]
            for al, fields in (("0.3", ("local", "federated", "gain")), ("5", ("local", "federated", "gain")), ("both", ("gain",))):
                v = S.gains.get((f"main/{tb}", al, arm))
                line += [cell(None if v is None else num(v[f]), "tab:gain", f"{tb}, {ARMS[arm]}, alpha {al}", f, ("gains.csv", f"analysis = main, {tb}; alpha = {al}; arm = {arm}", f)) for f in fields]
            rows.append(line)
    return table("Macro-F1 on New Recordings and Federated Gain $G$ in the Five Arms, Mean over Five Seeds", "tab:gain", "X[1.25,l] X[1.45,l] " + "X[0.85,c] " * 7, rows, "Local: mean of the clients that train alone. The last column averages over both values of $\\alpha$.", "2pt")


def interval(v):
    return None if v is None else f"{num(v['value'])} [{num(v['ci95_low'])}, {num(v['ci95_high'])}]"


def percent(v):
    return None if v is None else f"{100 * v['value']:.0f}\\% [{100 * v['ci95_low']:.0f}, {100 * v['ci95_high']:.0f}]" if pd.notna(v["ci95_low"]) else f"{100 * v['value']:.0f}\\%"


def parts_cells(S, analysis, al, contrasts, where):
    out, there = [], any((analysis, al, c) in S.parts for c in ("type_part", "cluster_minus_exclusive"))
    for c in contrasts:
        v = S.parts.get((analysis, al, c))
        if v is None and there and c in ("type_share", "cluster_recovery"):
            out.append("n/a")                                                                # a share of a change that may be zero has no meaning
            continue
        out.append(cell((percent if c in ("type_share", "cluster_recovery") else interval)(v), where, f"{analysis}, alpha {al}", c, ("confidence_intervals.csv", f"analysis = {analysis.replace('/', ', ')}; alpha = {al}; contrast = {c}", "value, ci95_low, ci95_high")))
    return out


def tab_parts(S):
    rows = [[b(x) for x in ("Testbed", "$\\alpha$", "Attack Types, $\\Delta G_{\\mathrm{type}}$", "Recordings, $\\Delta G_{\\mathrm{rec}}$", "Whole Change, $\\Delta G$", "Share of Attack Types")]]
    for tb in TESTBEDS:
        for al in ("0.3", "5", "both"):
            rows.append([tb if al == "0.3" else "", al.capitalize()] + parts_cells(S, f"main/{tb}", al, ("type_part", "recording_part", "whole", "type_share"), "tab:parts"))
    return table("The Change of the Federated Gain, Split into Its Two Parts (Macro-F1, 95\\% CI in Brackets)", "tab:parts", "X[0.85,l] X[0.4,c] X[1.5,c] X[1.75,c] X[1.5,c] X[1.25,c]", rows, colsep="2pt")


def tab_settings(S):
    rows = [[b(x) for x in ("Setting", "Testbed", "Attack Types, $\\Delta G_{\\mathrm{type}}$", "Recordings, $\\Delta G_{\\mathrm{rec}}$", "Whole Change, $\\Delta G$", "Share of Attack Types")]]
    for key, name in SETTINGS[1:]:
        for i, tb in enumerate(TESTBEDS):
            if (key, tb) in NOT_PLANNED:
                continue
            rows.append([name if i == 0 else "", tb] + parts_cells(S, f"{key}/{tb}", "both", ("type_part", "recording_part", "whole", "type_share"), "tab:settings"))
    return table("The Two Parts in Other Settings, Mean over Both Values of $\\alpha$ (Macro-F1, 95\\% CI in Brackets)", "tab:settings", "X[0.88,l] X[0.98,l] X[1.66,c] X[1.82,c] X[1.66,c] X[1.32,c]", rows,
                 "One flood class: models trained with DoS and DDoS as one class. N-BaIoT has no such pair of classes, and 20 clients are not possible there." + (" n/a: the interval of the whole change includes zero, so a share has no meaning." if any("n/a" in r for r in rows) else ""), "2pt")


def tab_seen(S):
    groups = [("type held", "Class and attack type"), ("type not held, class held", "Class, not the attack type"), ("class not held", "Not the class")]
    arms = ("shared", "types", "exclusive")
    rows = [["", "", "", "\\SetCell[c=3]{c}" + b("Local-only"), "", "", "\\SetCell[c=3]{c}" + b("FedAvg"), "", ""], [b("Testbed"), b("What the Client Holds"), b("Test Rows\\textsuperscript{a}")] + [b(x) for x in ("Shared", "Type", "Excl.")] * 2]
    for tb in TESTBEDS:
        there = (tb, "type held", "local", "shared") in S.recall
        total = sum(S.recall.get((tb, g, "local", "shared"), (0, 0))[1] for g, _ in groups)
        for i, (g, name) in enumerate(groups):
            src = lambda m, a, c: ("recall_by_group.csv", f"testbed = {tb}; group = {g}; method = {m}; arm = {a}", c)
            has = (tb, g, "local", "shared") in S.recall
            if there and not has:                                                           # the group is empty in this testbed
                rows.append([tb if i == 0 else "", name, "0\\%"] + ["--"] * 6)
                continue
            rows.append([tb if i == 0 else "", name, cell(f"{100 * S.recall[tb, g, 'local', 'shared'][1] / total:.0f}\\%" if has else None, "tab:seen", f"{tb}, {name}", "share of rows", src("local", "shared", "rows, divided by the sum over groups"))]
                        + [cell(f"{100 * S.recall[tb, g, m, a][0]:.1f}" if has else None, "tab:seen", f"{tb}, {name}, {m}, {a}", "recall", src(m, a, "recall")) for m in ("local", "fedavg") for a in arms])
    return table("Recall on New Attack Recordings (\\%), by What the Client Holds in the Exclusive Arm", "tab:seen", "X[1.15,l] X[1.75,l] X[0.8,c] " + "X[0.75,c] " * 6, rows,
                 "Mean over clients, both values of $\\alpha$ and five seeds. Check added after the second round and repeated in the third. \\textsuperscript{a} Share of all attack rows, summed over clients.")


def tab_clusters(S):
    rows = [[b(x) for x in ("Testbed", "Clusters", "Gain Against Shared", "Gain Against Exclusive, $\\delta_{\\mathrm{clu}}$", "Decision", "Purity\\textsuperscript{a}")]]
    for tb in TESTBEDS:
        for i, m in enumerate((20, 50, 100)):
            a = f"main/{tb}" if m == 50 else f"{m} clusters/{tb}"
            v, p = S.parts.get((a, "both", "cluster_minus_exclusive")), S.other.get(f"purity:{tb}:{m}")
            rows.append([tb if i == 0 else "", str(m)] + parts_cells(S, a, "both", ("cluster_change", "cluster_minus_exclusive"), "tab:clusters")
                        + [cell(None if v is None else v["verdict"].capitalize(), "tab:clusters", f"{a}, alpha both", "verdict", ("confidence_intervals.csv", f"analysis = {a.replace('/', ', ')}; alpha = both; contrast = cluster_minus_exclusive", "verdict")),
                           cell(None if p is None else f"{p:.2f}", "tab:clusters", f"{tb}, {m} clusters", "purity", ("cluster_agreement.csv", f"testbed = {tb}; clusters = {m}; mean over attack classes", "purity"))])
    return table("The Cluster Arm Compared with the Shared and the Exclusive Arm (Macro-F1, 95\\% CI in Brackets)", "tab:clusters", "X[0.85,l] X[0.65,c] X[1.45,c] X[1.8,c] X[1.7,c] X[0.6,c]", rows,
                 "\\textsuperscript{a} Share of rows that belong to the most frequent attack type of their cluster, mean over the attack classes. It is computed afterwards and not used by the rule.", "2pt")


# ---------------------------------------------------------------- figures
def figures(S, test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grey, blue, orange, red = "#191919", "#555555", "#257de0", "#f47230", "#B3261E"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": grey, "axes.labelcolor": ink, "text.color": ink, "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42})

    def save(fig, name):
        if test:
            fig.text(0.5, 0.5, "SOFTWARE TEST", color=red, alpha=0.35, fontsize=26, ha="center", va="center", rotation=15)
        for end in ("pdf", "png"):
            fig.savefig(PAPER / "figures" / f"{name}.{end}", dpi=600, metadata={"CreationDate": None} if end == "pdf" else None)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(5.6, 2.15), sharey=True)
    for ax, tb in zip(axes, TESTBEDS):
        missing = []
        for al, color, mark, label in (("0.3", blue, "o", "$\\alpha$ = 0.3 (strong label skew)"), ("5", orange, "s", "$\\alpha$ = 5 (mild label skew)")):
            y = [S.gains.get((f"main/{tb}", al, a), {}).get("gain", np.nan) for a in ARMS]
            have = [i for i, v in enumerate(y) if pd.notna(v)]
            missing = [i for i in range(len(ARMS)) if i not in have]           # a gap breaks the line
            ax.plot(range(4), y[:4], color=color, lw=1.6, marker=mark, ms=5, mec="white", mew=0.7, label=label)
            ax.plot([4.3], y[4:], color=color, marker=mark, ms=5, mec="white", mew=0.7)   # the repair is no step between the other arms
        if len(missing) == len(ARMS):
            ax.text(2, 0.2, "pending\n(third round)", color=red, ha="center", va="center", style="italic")
        else:
            for i in missing:
                ax.text(i, 0.2, "pending", color=red, ha="center", va="center", rotation=90, style="italic", fontsize=7)
        ax.axvline(3.65, color="#999999", lw=0.6, ls=":")
        ax.set_xticks([0, 1, 2, 3, 4.3], ["Shared", "Type", "Type, block", "Exclusive", "Clusters"], rotation=40, ha="right", rotation_mode="anchor")
        top = max([0.45] + [v["gain"] * 1.1 for k, v in S.gains.items() if k[0].startswith("main/")])
        ax.set(xlim=(-0.5, 4.8), ylim=(min([-0.02] + [v["gain"] * 1.1 for k, v in S.gains.items() if k[0].startswith("main/")]), top))
        ax.set_title(tb, loc="left", fontweight="bold")
        ax.grid(axis="y", color="#e3e3e3", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Federated gain (macro-F1)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, borderaxespad=0)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.245, top=0.83, wspace=0.08)
    save(fig, "Fig2_federated_gain")

    fig, axes = plt.subplots(1, 3, figsize=(5.6, 3.0), sharey=True)
    every = [x for (a, al, c), v in S.parts.items() if al == "both" and c in ("type_part", "recording_part") and a.split("/")[0] in dict(SETTINGS) for x in (v["ci95_low"], v["ci95_high"])]
    for ax, tb in zip(axes, TESTBEDS):
        ax.axvspan(-MARGIN, MARGIN, color="#ececec", lw=0, zorder=0)
        ax.axvline(0, color=grey, lw=0.6, zorder=1)
        for i, (key, name) in enumerate(SETTINGS):
            if (key, tb) in NOT_PLANNED:
                ax.text(0.028, i, NOT_PLANNED[key, tb], va="center", color=grey, fontsize=7)
                continue
            if (f"{key}/{tb}", "both", "type_part") not in S.parts:
                ax.text(0.028, i, "pending", va="center", color=red, style="italic", fontsize=7)
                continue
            for c, color, mark, shift, label in (("type_part", blue, "o", -0.17, "Attack-type part"), ("recording_part", orange, "s", 0.17, "Recording part")):
                v = S.parts[f"{key}/{tb}", "both", c]
                ax.plot([v["ci95_low"], v["ci95_high"]], [i + shift] * 2, color=color, lw=1.4, zorder=2)
                ax.plot(v["value"], i + shift, mark, color=color, ms=4, mec="white", mew=0.3, zorder=3, label=label if i == 0 else None)
        ax.set_yticks(range(len(SETTINGS)), [n for _, n in SETTINGS])
        ax.set(ylim=(len(SETTINGS) - 0.45, -0.55), xlim=(min(-0.03, 1.05 * min(every)), max(0.15, 1.05 * max(every))))
        ax.set_xticks([0, 0.05, 0.1, 0.15], ["0", "0.05", "0.10", "0.15"])
        ax.tick_params(axis="y", length=0)
        ax.set_title(tb, loc="left", fontweight="bold")
        ax.grid(axis="x", color="#e3e3e3", lw=0.6)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, borderaxespad=0, handletextpad=0.4)
    fig.supxlabel("Part of the change in federated gain (macro-F1)", fontsize=8, x=0.6, y=0.01, va="bottom")
    fig.subplots_adjust(left=0.215, right=0.985, bottom=0.13, top=0.87, wspace=0.1)
    save(fig, "Fig3_parts_by_setting")


FIG = "%% written by generate_latex_results.py\n\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\textwidth]{%s}\n\\caption{%s}\\label{%s}\n\\end{figure}\n"


def tex(x):
    return re.sub(r"([_%&#])", r"\\\1", x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="check the result files only")
    ap.add_argument("--results", type=Path, help="folder with the third-round results (default: results/final)")
    ap.add_argument("--software-test", action="store_true", help="accept quick-test files; the paper is then marked as a software test")
    args = ap.parse_args()
    folder = args.results or FINAL
    if not args.results and not (folder / "confidence_intervals.csv").exists() and ZIP.exists():
        with zipfile.ZipFile(ZIP) as z:
            for m in z.infolist():
                name = Path(m.filename)
                if m.is_dir() or ".." in name.parts or name.is_absolute():
                    continue
                goal = folder / Path(*(name.parts[1:] if name.parts[0] == "results" else name.parts))
                goal.parent.mkdir(parents=True, exist_ok=True)
                goal.write_bytes(z.read(m))
        print(f"Unpacked {ZIP.name} to {folder}")
    S, notes, test = Store(), [], False
    S.read_verified()
    if (folder / "confidence_intervals.csv").exists():
        notes, test = S.read_final(folder, args.software_test)
        print("Third-round results found in", folder)
        print("\n".join("  " + n for n in notes))
    else:
        print("No third-round results yet: their values stay marked as pending.")
    if args.check:
        return

    used = {}
    for path in sorted((PAPER / "sections").glob("*.tex")):
        for key in re.findall(r"\\res\{([^}]*)\}", path.read_text(encoding="utf-8")):
            used.setdefault(key, path.stem)
    gen = PAPER / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    (PAPER / "figures").mkdir(exist_ok=True)
    values, pending = {k: S.text(k) for k in used}, []
    lines = ["%% written by generate_latex_results.py: do not edit"]
    for k, v in values.items():
        if v is None:
            pending.append(k)
            lines.append(f"\\setpend{{{k}}}{{R{len(pending)}}}")
        else:
            lines.append(f"\\setres{{{k}}}{{{v}}}")
    (gen / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    CELLS.clear()
    for name, make in (("tab_data", tab_data), ("tab_partitions", tab_partitions), ("tab_gain", tab_gain), ("tab_parts", tab_parts), ("tab_seen", tab_seen), ("tab_settings", tab_settings), ("tab_clusters", tab_clusters)):
        (gen / f"{name}.tex").write_text(make(S), encoding="utf-8")
    figures(S, test)
    (gen / "fig_gain.tex").write_text(FIG % ("Fig2_federated_gain", "Federated gain on new recordings in the five arms, mean over five seeds. The cluster arm is the attempted repair", "fig:gain"), encoding="utf-8")
    (gen / "fig_parts.tex").write_text(FIG % ("Fig3_parts_by_setting", "The two parts of $\\Delta G$ in all settings, with 95\\% CI. The grey band marks the margin of $\\pm 0.02$", "fig:parts"), encoding="utf-8")

    for name in ("numbers.tex", "fig_gain.tex", "fig_parts.tex"):
        (gen / name).unlink()
    print("Tables and figures written to", PAPER)


if __name__ == "__main__":
    main()
