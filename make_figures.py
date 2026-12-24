"""
make_figures.py -- turns the result files into the paper figures and prints every table.
Needs only numpy + matplotlib (no torch).  Reads (default folder: runs/):
    runs/seeds_summary.json   (from run_experiments.py seeds)
    runs/lowbit_results.json  (from stage2_lowbit.py)
    runs/sweep_summary.json   (from run_experiments.py sweep)     [optional]
Writes: fig_stage1.png, fig_stage2_random.png, fig_stage2_unseen.png, fig_lowbit.png, fig_sensitivity.png, results_report.txt
Usage:  python make_figures.py [--runs runs] [--out figures]
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREY, DARK, ORANGE = "#2a78d6", "#c3c2b7", "#555555", "#eb6834"
SHADES = {"0": "#b3cdf0", "10": "#6fa2e4", "20": BLUE}
KS = ["0", "2", "4", "8", "16", "32", "65"]


def style(a):
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=.3)
    a.tick_params(labelsize=9)


def fig_stage1(S, out):
    keys = [("random_oracle", "Random, oracle phase"), ("random_no_oracle", "Random, no oracle"),
            ("unseen_oracle", "Unseen, oracle phase"), ("unseen_no_oracle", "Unseen, no oracle"),
            ("noise_2m", "Position noise 2 m")]
    cir = [S["stage1"]["circular"][k][0] for k, _ in keys]
    mae = [S["stage1"]["mae"][k][0] for k, _ in keys]
    y = np.arange(len(keys))[::-1]
    h = 0.38
    fig, a = plt.subplots(figsize=(6.2, 3.6))
    a.barh(y + h / 2, cir, h, color=BLUE, label="Circular loss")
    a.barh(y - h / 2, mae, h, color=GREY, label="MAE loss")
    for yy, v in zip(y + h / 2, cir):
        a.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=9)
    for yy, v in zip(y - h / 2, mae):
        a.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=9)
    a.set_yticks(y)
    a.set_yticklabels([n for _, n in keys], fontsize=9)
    a.set_xlim(0, 80)
    a.set_xlabel("Gap to optimal rate (%)  (lower is better)")
    a.legend(frameon=False, loc="lower right")
    a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_stage2(S, ts, title, out):
    fig, a = plt.subplots(figsize=(6.2, 3.8))
    for g in ["0", "10", "20"]:
        v = [S["stage2"]["circular"][ts][g][k][0] for k in KS]
        a.plot(range(len(KS)), v, marker="o", ms=5, lw=2, color=SHADES[g], label=f"pilot gain {g} dB")
    v20 = [S["stage2"]["circular"][ts]["20"][k][0] for k in KS]
    i = min(range(1, len(KS)), key=lambda j: v20[j])
    a.annotate(f"best at 20 dB:\n{v20[i]:.1f}% (K={KS[i]})", (i, v20[i]), (i - 1.2, v20[i] + 12),
               fontsize=9, fontweight="bold", arrowprops=dict(arrowstyle="-", color=DARK, lw=.8))
    a.set_xticks(range(len(KS)))
    a.set_xticklabels(KS)
    a.set_xlabel("Number of probes K  (0 = position only, 65 = full estimation)")
    a.set_ylabel("Gap to optimal rate (%)")
    a.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
    a.legend(frameon=False, fontsize=9)
    style(a)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_lowbit(L, out):
    Ks = L["Ks"]
    cols = {"1bit": GREY, "2bit": "#8aa9d6", "3bit": BLUE, "cont": DARK}
    lab = {"1bit": "1 bit", "2bit": "2 bit", "3bit": "3 bit", "cont": "continuous"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, ts, ttl in zip(ax, ["test_random", "test_holdout"], ["Random positions", "Unseen region"]):
        for b in ["1bit", "2bit", "3bit", "cont"]:
            r = L["results"][ts]["dnn"][b]["20"]
            a.plot(range(len(Ks)), [r[str(k)]["gap_vs_continuous_pct"]["mean"] for k in Ks],
                   marker="o", color=cols[b], label=lab[b], lw=2)
        a.set_xticks(range(len(Ks)))
        a.set_xticklabels(Ks)
        a.set_xlabel("Probes K")
        a.set_title(ttl + " (pilot gain 20 dB)")
        style(a)
    ax[0].set_ylabel("Gap to continuous optimum (%)")
    ax[0].legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_sensitivity(W, out):
    names = [w["setting"] for w in W]
    floor = [w["circular"]["stage1_random_oracle"] for w in W]
    best = [w["circular"]["stage2_g20"]["best_gap"] for w in W]
    k65 = [w["circular"]["stage2_g20"]["K65"] for w in W]
    y = np.arange(len(names))[::-1]
    h = 0.27
    fig, a = plt.subplots(figsize=(7.6, 4.6))
    a.barh(y + h, floor, h, color=GREY, label="Position only (oracle phase)")
    a.barh(y, best, h, color=BLUE, label="Best K probes (20 dB)")
    a.barh(y - h, k65, h, color=ORANGE, label="65 probes (20 dB)")
    a.set_yticks(y)
    a.set_yticklabels(names, fontsize=8.5)
    a.set_xlabel("Gap to optimal rate (%)")
    a.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(a)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def report(S, L, W, path):
    f = lambda t: f"{t[0]:.1f}+-{t[1]:.1f}"
    o = []
    o.append("STAGE 1 (gap to optimal rate, %, mean+-std over training seeds)")
    o.append(f"{'test':28s}{'circular':>14s}{'MAE':>14s}")
    for k in S["stage1"]["circular"]:
        o.append(f"{k:28s}{f(S['stage1']['circular'][k]):>14s}{f(S['stage1']['mae'][k]):>14s}")
    o.append("")
    for ts in ("test_random", "test_holdout"):
        for g in ("0", "10", "20"):
            o.append(f"STAGE 2, {ts}, pilot gain {g} dB (circular network)")
            o.append("K      " + "".join(f"{k:>12s}" for k in KS))
            o.append("gap %  " + "".join(f"{f(S['stage2']['circular'][ts][g][k]):>12s}" for k in KS))
            o.append(f"       full 65-probe estimation baseline: {f(S['stage2']['circular'][ts][g]['baseline65'])}")
            o.append("")
    if L:
        o.append("LOW-BIT PHASE SHIFTERS, 20 dB, gap to continuous optimum (%)")
        for ts in ("test_random", "test_holdout"):
            for b in ("1bit", "2bit", "3bit", "cont"):
                r = L["results"][ts]["dnn"][b]["20"]
                best = min(L["Ks"][1:], key=lambda k: r[str(k)]["gap_vs_continuous_pct"]["mean"])
                o.append(f"{ts:13s}{b:6s} K0={r['0']['gap_vs_continuous_pct']['mean']:.1f}  "
                         f"best K={best} -> {r[str(best)]['gap_vs_continuous_pct']['mean']:.1f}  "
                         f"65 probes={r['65']['gap_vs_continuous_pct']['mean']:.1f}")
        o.append("")
    if W:
        o.append("SENSITIVITY (circular network, one seed)")
        o.append(f"{'setting':36s}{'floor':>8s}{'bestK@20':>10s}{'gap':>7s}{'K65':>7s}")
        for w in W:
            c = w["circular"]
            o.append(f"{w['setting']:36s}{c['stage1_random_oracle']:8.1f}{c['stage2_g20']['best_K']:10d}"
                     f"{c['stage2_g20']['best_gap']:7.1f}{c['stage2_g20']['K65']:7.1f}")
    txt = "\n".join(o)
    open(path, "w").write(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    load = lambda n: json.load(open(f"{a.runs}/{n}")) if os.path.exists(f"{a.runs}/{n}") else None
    S, L, W = load("seeds_summary.json"), load("lowbit_results.json"), load("sweep_summary.json")
    if S is None:
        raise SystemExit("runs/seeds_summary.json not found: run  python run_all.py  first")
    fig_stage1(S, f"{a.out}/fig_stage1.png")
    fig_stage2(S, "test_random", "Random test positions", f"{a.out}/fig_stage2_random.png")
    fig_stage2(S, "test_holdout", "Unseen region", f"{a.out}/fig_stage2_unseen.png")
    if L:
        fig_lowbit(L, f"{a.out}/fig_lowbit.png")
    if W:
        fig_sensitivity(W, f"{a.out}/fig_sensitivity.png")
    report(S, L, W, f"{a.out}/results_report.txt")
    print("\nfigures saved in", a.out)


if __name__ == "__main__":
    main()
