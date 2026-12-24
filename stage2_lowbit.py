"""
stage2_lowbit.py -- Stage 2 with LOW-BIT RIS hardware (1-3 bit phase shifters).

Every phase the RIS actually applies is rounded to 2**bits levels: BOTH the K probe patterns AND the final configuration.
The probe readings are simulated from the quantized patterns (y_k = h_d + sum_n h_n g_n theta_{k,n} + noise), then the same
DFT estimator as stage2.py is applied. So the estimator is unaware of the quantization, as a real controller would be.

Gap is reported against (a) the SAME-BIT optimum (best you can do with that hardware) and (b) the continuous optimum.
bits=None reproduces stage2.py exactly (checked by --selftest).

  python stage2_lowbit.py --data dataset_imp.npz --predictors dnn --model circular.pt --loss circular \
         --bits 1,2,3,none --gain_db 10,20 --Ks 0,2,4,8,16,32,65 --seeds 3 --out lowbit_results.json
  python stage2_lowbit.py --selftest        (no torch, no dataset needed)
"""
import argparse
import json
import numpy as np
import ris_sim as sim
import stage2 as s2

N = sim.N


def probe_refine_bits(hd, h, g, rel, K, sigma, rng, bits, chunk=2000):
    """Stage 2 with K probes on b-bit hardware. Returns the final (quantized) theta, shape (M,N)."""
    M = len(hd)
    if K < 2:
        return sim.quantize(np.exp(1j * rel), bits)
    G = K - 1
    groups = np.array_split(np.arange(N), G)
    gidx = np.empty(N, dtype=int)
    for gi, idx in enumerate(groups):
        gidx[idx] = gi + 1                                           # group number 1..G, as in beta_{g,k} = -2 pi k g / K
    F = s2.dft(K)
    noise = s2.pilot_noise((M, K), sigma, rng)
    hg = h * g[None, :]
    y = np.empty((M, K), dtype=complex)
    for k in range(K):
        beta = -2 * np.pi * k * gidx / K                             # (N,) offset of probe k per element
        for a in range(0, M, chunk):
            th = sim.quantize(np.exp(1j * (rel[a:a + chunk] + beta[None, :])), bits)
            y[a:a + chunk, k] = hd[a:a + chunk] + np.sum(hg[a:a + chunk] * th, axis=1)
    y = y + noise
    zhat = (y @ F.conj()) / K
    bcorr = np.angle(zhat[:, [0]]) - np.angle(zhat[:, 1:])           # (M,G)
    beta_el = np.empty((M, N))
    for gi, idx in enumerate(groups):
        beta_el[:, idx] = bcorr[:, [gi]]
    return sim.quantize(np.exp(1j * (rel + beta_el)), bits)


def summarize_bits(hd, h, g, theta, r_none, r_opt_cont, r_opt_bit):
    r = sim.rate(hd, h, g, theta)
    return {"rate": float(r.mean()),
            "gap_same_bit_pct": float(100 * (r_opt_bit.mean() - r.mean()) / r_opt_bit.mean()),
            "gap_vs_continuous_pct": float(100 * (r_opt_cont.mean() - r.mean()) / r_opt_cont.mean())}


def agg(reps):
    out = {}
    for m in reps[0]:
        v = np.array([r[m] for r in reps])
        out[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    return out


def selftest():
    rng = np.random.default_rng(3)
    M = 40
    xy = np.column_stack([rng.uniform(5, 70, M), rng.uniform(5, 45, M)])
    los = np.zeros(M, dtype=np.int64)
    hd, h, g = sim.channels(xy, los)
    opt = sim.optimal_theta(hd, h, g)
    rel = sim.relative_phase(opt)
    for K in (2, 5, 65):                                             # (1) continuous version == stage2.grouped_refine
        a = s2.grouped_refine(hd, h, g, rel, K, 0.0, np.random.default_rng(1))
        b = probe_refine_bits(hd, h, g, rel, K, 0.0, np.random.default_rng(1), None)
        print(f"K={K:3d} continuous vs stage2.grouped_refine, max |diff| = {np.abs(a - b).max():.2e}")
        assert np.abs(a - b).max() < 1e-9
    for bits in (1, 2, 3):                                           # (2) noise-free, true relative phases, 65 probes
        th = probe_refine_bits(hd, h, g, rel, 65, 0.0, np.random.default_rng(1), bits)
        ro = sim.rate(hd, h, g, sim.quantize(opt, bits)).mean()
        print(f"{bits}-bit, 65 noise-free probes: rate {sim.rate(hd, h, g, th).mean():.3f} vs same-bit optimum {ro:.3f}")
    th = probe_refine_bits(hd, h, g, rel, 65, 0.0, np.random.default_rng(1), 3)
    assert np.all(np.isclose(np.angle(th) % (2 * np.pi / 8) % (2 * np.pi / 8), 0, atol=1e-9) |
                  np.isclose(np.angle(th) % (2 * np.pi / 8), 2 * np.pi / 8, atol=1e-9))   # final phases are on the 3-bit grid
    print("selftest ok")


def run(a):
    d = np.load(a.data)
    data = {k: d[k] for k in d.files}
    g = sim.channels(data["xy"][:1].astype(np.float64), data["los"][:1])[2]
    Ks = [int(k) for k in a.Ks.split(",")]
    bits_list = [None if b == "none" else int(b) for b in a.bits.split(",")]
    gains = [float(x) for x in a.gain_db.split(",")]
    out = {"config": vars(a), "Ks": Ks, "results": {}}
    for ts in a.testsets.split(","):
        idx_all = data[ts]
        idx = idx_all[data["los"][idx_all] == 0]
        xy = data["xy"][idx].astype(np.float64)
        los = data["los"][idx].astype(np.int64)
        hd = data["hd"][idx].astype(np.complex128)
        h = data["h"][idx].astype(np.complex128)
        r_none = sim.rate(hd, h, g, None)
        opt = sim.optimal_theta(hd, h, g)
        r_cont = sim.rate(hd, h, g, opt)
        for pname in a.predictors.split(","):
            rel = s2.make_predictor(pname, a, data)(xy, los, idx, np.random.default_rng(99))
            rel0 = np.zeros_like(rel)
            for bits in bits_list:
                bkey = "cont" if bits is None else f"{bits}bit"
                r_bit = sim.rate(hd, h, g, sim.quantize(opt, bits))
                node = out["results"].setdefault(ts, {}).setdefault(pname, {}).setdefault(bkey, {})
                node["optimum_rate"] = {"same_bit": float(r_bit.mean()), "continuous": float(r_cont.mean())}
                for gain in gains:
                    sigma = s2.sigma_from_gain(gain)
                    row = {}
                    for K in Ks:
                        reps = [summarize_bits(hd, h, g, probe_refine_bits(hd, h, g, rel, K, sigma,
                                np.random.default_rng(1000 * s + K), bits), r_none, r_cont, r_bit) for s in range(a.seeds)]
                        row[str(K)] = agg(reps)
                    reps = [summarize_bits(hd, h, g, probe_refine_bits(hd, h, g, rel0, N + 1, sigma,
                            np.random.default_rng(7 + s), bits), r_none, r_cont, r_bit) for s in range(a.seeds)]
                    row["baseline65"] = agg(reps)
                    node[f"{gain:g}"] = row
    return out


def print_tables(out, Ks):
    for ts, byp in out["results"].items():
        for p, byb in byp.items():
            for bkey, node in byb.items():
                for gk, row in node.items():
                    if gk == "optimum_rate":
                        continue
                    print(f"{ts} | {p} | {bkey} | {gk} dB  gap to same-bit optimum (%)   K:" + "".join(f"{k:>8d}" for k in Ks) + "   baseline65")
                    print(" " * 50 + "".join(f"{row[str(k)]['gap_same_bit_pct']['mean']:>8.1f}" for k in Ks)
                          + f"   {row['baseline65']['gap_same_bit_pct']['mean']:>8.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data", default="dataset_imp.npz")
    ap.add_argument("--predictors", default="geometry")
    ap.add_argument("--model", default="circular.pt")
    ap.add_argument("--loss", choices=["mae", "circular"], default="circular")
    ap.add_argument("--bits", default="1,2,3,none", help="comma list; 'none' = continuous phases")
    ap.add_argument("--Ks", default="0,2,4,8,16,32,65")
    ap.add_argument("--gain_db", default="10,20")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--testsets", default="test_random,test_holdout")
    ap.add_argument("--pos_noise", type=float, default=0.0)
    ap.add_argument("--out", default="lowbit_results.json")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    out = run(a)
    print_tables(out, [int(k) for k in a.Ks.split(",")])
    json.dump(out, open(a.out, "w"), indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
