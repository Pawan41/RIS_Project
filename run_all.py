"""
run_all.py -- ONE command that reproduces everything in the paper.

    python run_all.py                # full run (needs torch; ~1-2 h on a Colab GPU, longer on CPU)
    python run_all.py --quick        # 1 seed, 3 epochs, no sensitivity sweep: a few minutes, to check the pipeline
    python run_all.py --skip_sweep   # skip the 9-setting sensitivity study (the slowest part)
    python run_all.py --dry_run      # print the commands only

Steps
  1. dataset      make_dataset.py        -> dataset_imp.npz  (100 000 samples, shadowing + multipath)
  2. seeds        run_experiments.py seeds : trains circular + MAE networks (3 seeds), Stage 2 for each
  3. low-bit      stage2_lowbit.py       : 1-3 bit phase shifters, circular network seed 0
  4. sweep        run_experiments.py sweep : 9 imperfection settings (circular + MAE, 1 seed each)
  5. figures      make_figures.py        -> figures/*.png and figures/results_report.txt
"""
import argparse, os, subprocess, sys

PY = sys.executable


def sh(cmd, dry=False):
    print("\n$", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip_sweep", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.epochs, a.skip_sweep = 1, 3, True
    d = a.dry_run
    os.makedirs("runs", exist_ok=True)

    if not os.path.exists("dataset_imp.npz"):
        sh([PY, "make_dataset.py", "--n", "100000", "--out", "dataset_imp.npz"], d)

    sh([PY, "run_experiments.py", "seeds", "--seeds", str(a.seeds), "--epochs", str(a.epochs)] + (["--dry_run"] if d else []), d)

    sh([PY, "stage2_lowbit.py", "--data", "dataset_imp.npz", "--predictors", "dnn", "--model", "runs/circular_s0.pt",
        "--loss", "circular", "--bits", "1,2,3,none", "--gain_db", "10,20", "--Ks", "0,2,4,8,16,32,65",
        "--seeds", "3", "--out", "runs/lowbit_results.json"], d)

    if not a.skip_sweep:
        sh([PY, "run_experiments.py", "sweep", "--epochs", str(a.epochs)] + (["--dry_run"] if d else []), d)

    sh([PY, "make_figures.py", "--runs", "runs", "--out", "figures"], d)


if __name__ == "__main__":
    main()
