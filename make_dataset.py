"""
make_dataset.py (v2) -- generate the position -> optimal-RIS-phase dataset.

v2: by default the channels include SHADOWING and MULTIPATH (see ris_sim.py), so the optimal
phases are NOT a pure function of position any more. The realised channels (hd, h) are saved
in the file so that train_dnn.py can evaluate rates on exactly the same channel realisations.
Use --clean to reproduce the v1 noise-free dataset.

Input  X = [rx_x, rx_y, los]          (Tx and RIS are fixed in the scene)
Label  Y = relative optimal phases    (N values in [0, 2*pi), element 0 = reference)

Splits
  train / val / test_random : random split of positions outside the hold-out region
  test_holdout              : positions inside a region never seen in training (x > 50, y < 20)

Usage:  python make_dataset.py --n 100000 --out dataset_imp.npz
        python make_dataset.py --n 100000 --clean --out dataset_clean.npz
"""
import argparse
import numpy as np
import ris_sim as sim


def in_holdout(xy):
    return (xy[:, 0] > 50.0) & (xy[:, 1] < 20.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--out", default="dataset.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true", help="no shadowing / multipath (v1 behaviour)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    xy = np.stack([rng.uniform(2, sim.ROOM[0] - 2, args.n),
                   rng.uniform(2, sim.ROOM[1] - 5, args.n)], axis=1)
    los = rng.integers(0, 2, args.n)

    Y = np.zeros((args.n, sim.N), dtype=np.float32)
    HD = np.zeros(args.n, dtype=np.complex64)
    H = np.zeros((args.n, sim.N), dtype=np.complex64)
    ch_rng = None if args.clean else np.random.default_rng(args.seed + 1)
    B = 5000                                       # batch to keep memory small
    for s in range(0, args.n, B):
        hd, h, g = sim.channels(xy[s:s + B], los[s:s + B], rng=ch_rng)
        Y[s:s + B] = sim.relative_phase(sim.optimal_theta(hd, h, g))
        HD[s:s + B], H[s:s + B] = hd, h

    hold = in_holdout(xy)
    idx = np.where(~hold)[0]
    rng.shuffle(idx)
    n_tr, n_va = int(0.8 * len(idx)), int(0.1 * len(idx))
    np.savez_compressed(args.out,
                        xy=xy.astype(np.float32), los=los.astype(np.int8), Y=Y, hd=HD, h=H,
                        imperfect=np.int8(0 if args.clean else 1),
                        train=idx[:n_tr], val=idx[n_tr:n_tr + n_va],
                        test_random=idx[n_tr + n_va:], test_holdout=np.where(hold)[0])
    print(f"mode: {'clean (v1)' if args.clean else 'shadowing + multipath'}")
    print(f"saved {args.out}: {args.n} samples | train {n_tr}, val {n_va}, "
          f"test_random {len(idx) - n_tr - n_va}, test_holdout {hold.sum()}")


if __name__ == "__main__":
    main()
