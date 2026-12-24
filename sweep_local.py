"""
sweep_local.py -- sensitivity sweep of the imperfection settings with the NO-NETWORK stand-in predictor
(clean-geometry predictor). Shows how the position-only ceiling and the Stage-2 benefit move when the
multipath / shadowing settings change. (Network-vs-MAE conclusions need torch: see run_experiments.py.)
Usage: python sweep_local.py --n 40000 --out sweep_local.json
"""
import argparse, json, os, subprocess, sys

SETTINGS = [
    ("default (K=0dB, 4dB sh, 3 sc)", {}),
    ("Rician K=-6 dB (more multipath)", {"RIS_K_DB": "-6"}),
    ("Rician K=6 dB", {"RIS_K_DB": "6"}),
    ("Rician K=10 dB (little multipath)", {"RIS_K_DB": "10"}),
    ("shadowing 0 dB", {"RIS_SHADOW_DB": "0"}),
    ("shadowing 8 dB", {"RIS_SHADOW_DB": "8"}),
    ("1 scatterer", {"RIS_N_SCATTER": "1"}),
    ("5 scatterers", {"RIS_N_SCATTER": "5"}),
    ("static room (fixed scatterers)", {"RIS_STATIC": "1"}),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--out", default="sweep_local.json")
    ap.add_argument("--workdir", default="sweep_tmp")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    py = sys.executable
    summary = []
    for i, (name, env) in enumerate(SETTINGS):
        e = dict(os.environ, **env)
        ds = f"{a.workdir}/ds{i}.npz"
        js = f"{a.workdir}/s2_{i}.json"
        subprocess.run([py, "make_dataset.py", "--n", str(a.n), "--out", ds], env=e, check=True, stdout=subprocess.DEVNULL)
        preds = "geometry,static_aware" if env.get("RIS_STATIC") == "1" else "geometry"
        subprocess.run([py, "stage2.py", "--data", ds, "--predictors", preds, "--Ks", "0,2,4,8,16,32,65",
                        "--gain_db", "10,20", "--seeds", "3", "--testsets", "test_random,test_holdout", "--out", js],
                       env=e, check=True, stdout=subprocess.DEVNULL)
        R = json.load(open(js))
        row = {"setting": name}
        for ts in ("test_random", "test_holdout"):
            for p in preds.split(","):
                ref = R["references"][ts]
                row[f"{ts}:{p}:oracle_alpha_gap"] = ref[p + "_oracle_alpha"]["gap_pct"]
                for g in ("10", "20"):
                    gaps = {int(k): v["gap_pct"]["mean"] for k, v in R["results"][ts][p][g].items()}
                    kb = min(gaps, key=gaps.get)
                    row[f"{ts}:{p}:g{g}"] = {"K0": gaps[0], "best_K": kb, "best_gap": gaps[kb], "K65": gaps[65]}
        summary.append(row)
        print("done:", name, flush=True)
    json.dump(summary, open(a.out, "w"), indent=2)

if __name__ == "__main__":
    main()
