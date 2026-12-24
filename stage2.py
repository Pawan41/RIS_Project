"""
stage2.py -- Stage 2: pilot (probe) refinement of the Stage-1 position-based RIS phases.

IDEA
  Stage 1 gives relative phases rel_n (n = 0..N-1) from position. Two things are wrong with it:
    (1) the GLOBAL phase alpha is unknown (changes every ~1 cm), and
    (2) multipath makes the true optimum differ from the position-only prediction.
  With a budget of K probes we fix both in one scheme ("grouped DFT probing"):

    * split the N elements into G = K-1 groups (contiguous blocks of the panel, row-major order)
    * probe k applies   theta_{k,n} = exp(j (rel_n + beta_{g(n),k})),   beta_{g,k} = -2*pi*k*g/K
      so the received (complex) pilot observation is
          y_k = h_d + sum_g F[k,g] * S_g + noise,   F[k,m] = exp(-j 2 pi k m / K),
      where S_g = sum_{n in group g} h_n g_n exp(j rel_n)  (group g's total reflected signal)
    * F is a K x K DFT matrix (unit-modulus entries, orthogonal), so  [h_d, S_1..S_G] = F^H y / K
    * correction per group:  beta_g = angle(h_d_hat) - angle(S_g_hat)   (aligns group g with the direct path)
    * final configuration:   theta_n = exp(j (rel_n + beta_{g(n)}))

  K = 0 or 1 : no usable probes -> theta = exp(j rel)  (global phase left at 0, "no oracle")
  K = 2      : G = 1 group -> estimates exactly the global phase alpha (fixes problem 1)
  K = 3..64  : G = K-1 groups -> coarse-to-fine correction (also attacks problem 2)
  K = N+1=65 : every element is its own group -> equals full channel estimation (the baseline)

BASELINE (no position prior): full least squares with N+1 DFT probes, theta_n = exp(j(angle(h_d_hat)-angle(c_n_hat))).

PILOT NOISE MODEL (my assumption, stated in the thesis): each probe observation is the noiseless complex
  received amplitude plus CN(0, sigma^2) with  sigma^2 = N0 / (PT * 10^(gain_db/10)).
  gain_db = 0 means a pilot has the same SNR as a data symbol; a longer pilot gives processing gain.

Predictors (the Stage-1 part):
  dnn       trained network from train_dnn.py   (needs torch; run on Colab)  --model results.pt --loss circular
  geometry  clean-geometry optimal phases (no network; the "position-only ceiling" predictor)
  random    random phases (no Stage 1; shows what the prior is worth)
  label     the true optimal relative phases from the dataset (CHEATING; for sanity checks only)

Usage (Colab):
  python stage2.py --data dataset_imp.npz --predictors dnn,geometry,random --model results.pt --loss circular \
                   --gain_db 0,10,20 --seeds 5 --out stage2_results.json
  python plot_stage2.py stage2_results.json
"""
import argparse
import json
import time
import numpy as np
import ris_sim as sim

N = sim.N
DEFAULT_KS = [0, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, N + 1]


# ----------------------------------------------------------------------------- probing
def dft(K):
    """K x K DFT matrix, F[k,m] = exp(-j 2 pi k m / K). Column 0 is all ones; entries are unit modulus."""
    k = np.arange(K)[:, None]
    m = np.arange(K)[None, :]
    return np.exp(-2j * np.pi * k * m / K)


def pilot_noise(shape, sigma, rng):
    if sigma == 0:
        return 0.0
    return sigma / np.sqrt(2) * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def sigma_from_gain(gain_db):
    """Std of the complex pilot noise (same amplitude scale as h_d, h, g). None -> noise-free."""
    if gain_db is None:
        return 0.0
    return float(np.sqrt(sim.N0 / sim.PT / 10 ** (gain_db / 10)))


def grouped_refine(hd, h, g, rel, K, sigma, rng):
    """Stage 2 with K probes. Returns unit-modulus theta (M,N)."""
    M = len(hd)
    if K < 2:                                               # no usable probes: global phase stays 0
        return sim.theta_from_relative(rel, 0.0)
    G = K - 1
    groups = np.array_split(np.arange(N), G)
    base = (h * g[None, :]) * np.exp(1j * rel)              # (M,N) contribution of each element at beta = 0
    S = np.stack([base[:, idx].sum(axis=1) for idx in groups], axis=1)       # (M,G)
    F = dft(K)
    z = np.concatenate([hd[:, None], S], axis=1)            # (M,K)  = [h_d, S_1..S_G]
    y = z @ F.T + pilot_noise((M, K), sigma, rng)           # the K noisy complex observations
    zhat = (y @ F.conj()) / K                               # [h_d_hat, S_1_hat..S_G_hat]
    beta = np.angle(zhat[:, [0]]) - np.angle(zhat[:, 1:])   # (M,G)
    beta_el = np.empty((M, N))
    for gi, idx in enumerate(groups):
        beta_el[:, idx] = beta[:, [gi]]
    return np.exp(1j * (rel + beta_el))


def full_ls_baseline(hd, h, g, sigma, rng):
    """Channel-estimation baseline, NO position prior: N+1 DFT probes, theta_n aligned with the direct path."""
    M = len(hd)
    K = N + 1
    F = dft(K)                                              # col 0 -> h_d, cols 1..N -> elements (probe patterns)
    z = np.concatenate([hd[:, None], h * g[None, :]], axis=1)
    y = z @ F.T + pilot_noise((M, K), sigma, rng)
    zhat = (y @ F.conj()) / K
    return np.exp(1j * (np.angle(zhat[:, [0]]) - np.angle(zhat[:, 1:])))


# ----------------------------------------------------------------------------- metrics
def summarize(hd, h, g, theta, r_none, r_opt):
    r = sim.rate(hd, h, g, theta)
    return {"rate": float(r.mean()),
            "gap_pct": float(100 * (r_opt.mean() - r.mean()) / r_opt.mean()),
            "gain_recovered_pct": float(100 * (r.mean() - r_none.mean()) / (r_opt.mean() - r_none.mean()))}


# ----------------------------------------------------------------------------- predictors
def make_predictor(name, args, data):
    if name == "dnn":
        import torch
        import train_dnn as t
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = t.build_model(N if args.loss == "mae" else 2 * N).to(device)
        model.load_state_dict(torch.load(args.model, map_location=device))
        return lambda xy, los, idx, rng: t.predict_rel(model, xy.astype(np.float32), los, args.loss, device)
    if name == "geometry":                                  # clean geometry, no multipath, no network
        def f(xy, los, idx, rng):
            hd, h, g = sim.channels(xy.astype(np.float64), los)
            return sim.relative_phase(sim.optimal_theta(hd, h, g))
        return f
    if name == "static_aware":                              # only meaningful with RIS_STATIC=1: the static multipath is a
        if not sim.STATIC_SCATTER:                          # deterministic function of position, so a perfect learner could
            raise ValueError("static_aware needs RIS_STATIC=1")   # reach 0% gap. This is the LEARNABLE UPPER BOUND, not a real network.
        def f(xy, los, idx, rng):
            hd, h, g = sim.channels(xy.astype(np.float64), los, rng=np.random.default_rng(5))
            return sim.relative_phase(sim.optimal_theta(hd, h, g))
        return f
    if name == "random":
        return lambda xy, los, idx, rng: rng.uniform(0, 2 * np.pi, (len(xy), N))
    if name == "label":
        return lambda xy, los, idx, rng: data["Y"][idx].astype(np.float64)
    raise ValueError(name)


# ----------------------------------------------------------------------------- main experiment
def run(args):
    d = np.load(args.data)
    data = {k: d[k] for k in d.files}
    g = sim.channels(data["xy"][:1].astype(np.float64), data["los"][:1])[2]
    Ks = [int(k) for k in args.Ks.split(",")]
    gains = [None if x == "inf" else float(x) for x in args.gain_db.split(",")]
    testsets = args.testsets.split(",")
    out = {"config": vars(args), "N": N, "Ks": Ks, "results": {}, "baseline_no_prior": {}, "references": {}}

    for ts in testsets:
        idx_all = data[ts]
        idx = idx_all[data["los"][idx_all] == 0]                       # blocked-LOS samples (where the RIS matters)
        xy_true = data["xy"][idx].astype(np.float64)
        los = data["los"][idx].astype(np.int64)
        hd = data["hd"][idx].astype(np.complex128)
        h = data["h"][idx].astype(np.complex128)
        r_none = sim.rate(hd, h, g, None)
        r_opt = sim.rate(hd, h, g, sim.optimal_theta(hd, h, g))
        out["references"][ts] = {"n_samples": int(len(idx)), "noRIS": float(r_none.mean()), "optimal": float(r_opt.mean())}
        rng0 = np.random.default_rng(1234)
        xy_in = xy_true + rng0.normal(0, args.pos_noise, xy_true.shape) if args.pos_noise > 0 else xy_true

        for pname in args.predictors.split(","):
            rel = make_predictor(pname, args, data)(xy_in, los, idx, np.random.default_rng(99))
            alpha = sim.best_global_phase(hd, h, g, rel)
            out["references"][ts][f"{pname}_oracle_alpha"] = summarize(
                hd, h, g, sim.theta_from_relative(rel, alpha), r_none, r_opt)
            for gain in gains:
                sigma = sigma_from_gain(gain)
                gkey = "inf" if gain is None else f"{gain:g}"
                for K in Ks:
                    reps = []
                    for s in range(args.seeds if sigma > 0 else 1):
                        rng = np.random.default_rng(1000 * s + K)
                        reps.append(summarize(hd, h, g, grouped_refine(hd, h, g, rel, K, sigma, rng), r_none, r_opt))
                    arr = {m: np.array([r[m] for r in reps]) for m in reps[0]}
                    out["results"].setdefault(ts, {}).setdefault(pname, {}).setdefault(gkey, {})[str(K)] = {
                        m: {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
                        for m, v in arr.items()}
        for gain in gains:                                             # baseline does not depend on the predictor
            sigma = sigma_from_gain(gain)
            gkey = "inf" if gain is None else f"{gain:g}"
            reps = [summarize(hd, h, g, full_ls_baseline(hd, h, g, sigma, np.random.default_rng(7 + s)), r_none, r_opt)
                    for s in range(args.seeds if sigma > 0 else 1)]
            arr = {m: np.array([r[m] for r in reps]) for m in reps[0]}
            out["baseline_no_prior"].setdefault(ts, {})[gkey] = {
                "K": N + 1, **{m: {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
                               for m, v in arr.items()}}

    # compute time of the Stage-2 estimator (numpy, one CPU core) -- inference time of Stage 1 is separate
    rel = np.random.default_rng(0).uniform(0, 2 * np.pi, (len(hd), N))
    t0 = time.perf_counter()
    grouped_refine(hd, h, g, rel, 8, sigma_from_gain(0.0), np.random.default_rng(0))
    out["stage2_compute_us_per_sample_K8"] = 1e6 * (time.perf_counter() - t0) / len(hd)
    return out


def print_table(out, gain_key, ts):
    print(f"\n=== {ts} | pilot gain {gain_key} dB | gap to optimal rate, %  (mean +- std over pilot-noise seeds) ===")
    ref = out["references"][ts]
    print(f"samples {ref['n_samples']} | no-RIS rate {ref['noRIS']:.3f} | optimal rate {ref['optimal']:.3f}")
    Ks = out["Ks"]
    print("K".ljust(22) + "".join(f"{k:>11d}" for k in Ks))
    for p, byg in out["results"][ts].items():
        row = byg[gain_key]
        print(p.ljust(22) + "".join(f"{row[str(k)]['gap_pct']['mean']:>6.1f}+-{row[str(k)]['gap_pct']['std']:<3.1f}" for k in Ks))
        print(("  (oracle alpha only)").ljust(22) + f"{ref[p + '_oracle_alpha']['gap_pct']:>6.1f}%")
    b = out["baseline_no_prior"][ts][gain_key]
    print(f"baseline, no prior, K={b['K']}: {b['gap_pct']['mean']:.1f} +- {b['gap_pct']['std']:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_imp.npz")
    ap.add_argument("--predictors", default="geometry,random", help="comma list of: dnn, geometry, random, label, static_aware")
    ap.add_argument("--model", default="results.pt", help="state_dict saved by train_dnn.py (for --predictors dnn)")
    ap.add_argument("--loss", choices=["mae", "circular"], default="circular")
    ap.add_argument("--Ks", default=",".join(map(str, DEFAULT_KS)))
    ap.add_argument("--gain_db", default="0,10,20", help="pilot processing gain(s) in dB, or 'inf' for noise-free")
    ap.add_argument("--seeds", type=int, default=5, help="pilot-noise seeds per point")
    ap.add_argument("--testsets", default="test_random,test_holdout")
    ap.add_argument("--pos_noise", type=float, default=0.0, help="position noise (m) given to the predictor at test time")
    ap.add_argument("--out", default="stage2_results.json")
    args = ap.parse_args()
    out = run(args)
    for ts in args.testsets.split(","):
        for gkey in out["results"][ts][args.predictors.split(",")[0]]:
            print_table(out, gkey, ts)
    print(f"\nStage-2 estimator compute time (K=8): {out['stage2_compute_us_per_sample_K8']:.1f} us/sample")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
