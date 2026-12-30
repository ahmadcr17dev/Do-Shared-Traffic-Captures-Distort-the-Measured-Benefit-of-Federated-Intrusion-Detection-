"""Two figures of the first round (not in the paper any more).

    python analysis/figures_first_round.py

Writes PDF (vector) and PNG files to results/figures/first_round/.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gains import ROOT, TESTBEDS, load

INK, GREY, BLUE, ORANGE = "#191919", "#555555", "#257de0", "#f47230"
TINT = {BLUE: "#9dc5f1", ORANGE: "#fac0a2"}
SHARE = {"exclusive": 0, "mix25": 25, "mix50": 50, "shared": 100}   # percent of the rows dealt at random
OUT = ROOT / "results" / "figures" / "first_round"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": GREY, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.it": "sans:italic", "mathtext.rm": "sans", "mathtext.cal": "sans"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    print("written:", OUT / name)


def gain_by_share(runs):
    d = runs[runs["role"].isin(["grid", "mixing"]) & (runs["test_set"] == "new") & runs["method"].isin(["local", "fedavg"])]
    g = d.groupby(["testbed", "alpha", "seed", "arm", "method"])["macro_f1"].mean().unstack("method")
    g = (g["fedavg"] - g["local"]).rename("gain").reset_index()
    g["share"] = g["arm"].map(SHARE)
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 1.9), sharey=True)
    for ax, (testbed, name) in zip(axes, TESTBEDS.items()):
        for alpha, colour, marker, label in ((0.3, BLUE, "o", r"$\alpha$ = 0.3 (strong label skew)"), (5.0, ORANGE, "s", r"$\alpha$ = 5 (mild label skew)")):
            t = g[(g["testbed"] == testbed) & (g["alpha"] == alpha)].pivot(index="share", columns="seed", values="gain").sort_index()
            style, mean = "-" if len(t) > 2 else (0, (4, 2)), t.mean(axis=1)
            ax.plot(t.index, t.values, color=TINT[colour], lw=0.7, ls=style)
            ax.plot(t.index, mean, color=colour, lw=2, ls=style, marker=marker, ms=6, mec="white", mew=0.8, zorder=3, label=label)
            for x, shift, side in ((0, -7, "right"), (100, 7, "left")):
                ax.annotate(f"{mean[x]:.3f}", (x, mean[x]), xytext=(shift, 0), textcoords="offset points", ha=side, va="center",
                            bbox=dict(fc="white", ec="none", pad=0.8), zorder=4)
        shares = sorted(g[g["testbed"] == testbed]["share"].unique())
        ax.set_xticks(shares, [{0: "0\nexclusive", 100: "100\nshared"}.get(x, f"{x}\n ") for x in shares])
        ax.set(xlim=(-37, 136), ylim=(-0.05, 0.48), yticks=[0, 0.1, 0.2, 0.3, 0.4])
        ax.set_title(name, loc="left", fontweight="bold")
        ax.grid(axis="y", color="#e3e3e3", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Federated gain (macro-F1)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, borderaxespad=0)
    fig.supxlabel("Rows dealt at random (%)", fontsize=8, y=0.012, va="bottom")
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.28, top=0.815, wspace=0.10)
    save(fig, "Fig2_federated_gain")


def recall_by_class(conf):
    d = conf[(conf["role"] == "grid") & (conf["test_set"] == "new") & conf["method"].isin(["local", "fedavg"])]
    d = d.assign(right=(d["true_class"] == d["pred_class"]) * d["n"])
    d = d.groupby(["testbed", "method", "arm", "alpha", "seed", "client", "true_class"])[["right", "n"]].sum()
    r = (d["right"] / d["n"]).groupby(["testbed", "method", "true_class", "arm"]).mean().unstack("arm")
    r = r["exclusive"] - r["shared"]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 1.65), sharex=True)
    for ax, (testbed, name) in zip(axes, TESTBEDS.items()):
        classes = r[testbed, "local"].sort_values().index.tolist()
        for method, colour, marker, shift, label in (("local", BLUE, "o", -0.2, "Local-only"), ("fedavg", ORANGE, "s", 0.2, "FedAvg")):
            x, y = [r[testbed, method, c] for c in classes], [i + shift for i in range(len(classes))]
            ax.hlines(y, 0, x, color=colour, lw=1.2, zorder=2)
            ax.plot(x, y, ls="none", marker=marker, ms=5.5, color=colour, mec="white", mew=0.6, label=label, zorder=3)
        ax.axvline(0, color=GREY, lw=0.6, zorder=1)
        ax.set_yticks(range(len(classes)), classes)
        ax.set(ylim=(len(classes) - 0.4, -0.6), xlim=(-0.29, 0.03))
        ax.set_xticks([-0.2, -0.1, 0], ["\u22120.2", "\u22120.1", "0"])
        ax.set_title(name, loc="left", fontweight="bold")
        ax.grid(axis="x", color="#e3e3e3", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, borderaxespad=0, handletextpad=0.3)
    fig.supxlabel("Change in recall, exclusive minus shared", fontsize=8, y=0.012, va="bottom")
    fig.subplots_adjust(left=0.172, right=0.985, bottom=0.225, top=0.785, wspace=0.32)
    save(fig, "Fig3_recall_change")


if __name__ == "__main__":
    runs, conf, *_ = load()
    gain_by_share(runs)
    recall_by_class(conf)
