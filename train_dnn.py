"""
train_dnn.py (v2) -- Stage 1: predict RIS phases from (Rx position, LOS flag).

v2 changes (needed for the imperfect dataset made by make_dataset.py v2):
  * evaluation uses the SAME channel realisations that were stored in the dataset (hd, h),
    so shadowing/multipath are included in every rate;
  * extra metrics: rate WITHOUT the oracle global phase (alpha = 0) and, for b-bit tests,
    the gap to the b-bit-quantized optimal (the fair reference for low-bit hardware).

Two loss/output variants to compare (your Block-4 ablation):
  --loss mae       : letter-style baseline. Regress the wrapped phase (0..2*pi) with L1 loss.
  --loss circular  : predict (cos, sin) per element, loss = 1 - cos(phase error). Handles wrap-around.

Evaluation (the metric the letter never reported):
  rate gap to optimal on BLOCKED-LOS samples, for the random test split and the
  spatial hold-out region, optionally with position noise and b-bit phase quantization.
  The unknown global phase alpha is set by an oracle (best_global_phase). In a real system
  it is ONE number that Stage-2 pilots can estimate.

Usage:
  python make_dataset.py --n 100000 --out dataset.npz
  python train_dnn.py --data dataset.npz --loss circular --epochs 60
  python train_dnn.py --data dataset.npz --loss mae --epochs 60
  python train_dnn.py --data dataset.npz --loss circular --pos_noise 1.0   # noise-augmented training
"""
import argparse
import json
import numpy as np
import torch
import torch.nn as nn

import ris_sim as sim

N = sim.N
FREQS = (1, 2, 4, 8)


def features(xy, los):
    """xy: (B,2) metres (torch), los: (B,) -> (B, 3 + 16*... ) Fourier features of position."""
    x = xy[:, 0] / sim.ROOM[0]
    y = xy[:, 1] / sim.ROOM[1]
    f = [x, y, los.float()]
    for k in FREQS:
        f += [torch.sin(np.pi * k * x), torch.cos(np.pi * k * x),
              torch.sin(np.pi * k * y), torch.cos(np.pi * k * y)]
    return torch.stack(f, dim=1)


def build_model(out_dim, width=256, depth=6, dropout=0.1):
    in_dim = 3 + 4 * len(FREQS)
    layers, d = [], in_dim
    for _ in range(depth):                       # six hidden layers, as in the letter
        layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
        d = width
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


def to_phase(out, loss_type):
    """Network output -> relative phase in [0, 2*pi)."""
    if loss_type == "mae":
        return torch.remainder(out, 2 * np.pi)
    c, s = out[:, :N], out[:, N:]
    return torch.remainder(torch.atan2(s, c), 2 * np.pi)


def loss_fn(out, target, loss_type):
    if loss_type == "mae":
        return (out - target).abs().mean()
    c, s = out[:, :N], out[:, N:]
    norm = torch.sqrt(c ** 2 + s ** 2 + 1e-8)
    return (1 - (c / norm) * torch.cos(target) - (s / norm) * torch.sin(target)).mean()


@torch.no_grad()
def predict_rel(model, xy, los, loss_type, device):
    model.eval()
    out = []
    for s in range(0, len(xy), 4096):
        xb = torch.as_tensor(xy[s:s + 4096], dtype=torch.float32, device=device)
        lb = torch.as_tensor(los[s:s + 4096], device=device)
        out.append(to_phase(model(features(xb, lb)), loss_type).cpu().numpy())
    return np.concatenate(out)


def evaluate(model, data, idx, loss_type, device, pos_noise=0.0, bits=None, seed=0):
    """Mean rate (blocked-LOS samples) for: no RIS, proposed, optimal -> and the gap to optimal."""
    rng = np.random.default_rng(seed)
    idx = idx[data["los"][idx] == 0]                         # blocked samples: where RIS matters
    xy_true = data["xy"][idx].astype(np.float64)
    los = data["los"][idx].astype(np.int64)
    xy_in = xy_true + rng.normal(0, pos_noise, xy_true.shape) if pos_noise > 0 else xy_true
    rel = predict_rel(model, xy_in.astype(np.float32), los, loss_type, device)

    if "hd" in data:                                         # imperfect dataset: use the stored realisations
        hd = data["hd"][idx].astype(np.complex128)
        h = data["h"][idx].astype(np.complex128)
        g = sim.channels(xy_true[:1], los[:1])[2]            # Tx->RIS channel is fixed
    else:                                                    # v1 clean dataset
        hd, h, g = sim.channels(xy_true, los)
    r_none = sim.rate(hd, h, g, None)
    th_opt = sim.optimal_theta(hd, h, g)
    r_opt = sim.rate(hd, h, g, th_opt)
    alpha = sim.best_global_phase(hd, h, g, rel)             # oracle global phase
    r_pred = sim.rate(hd, h, g, sim.quantize(sim.theta_from_relative(rel, alpha), bits))
    r_pred0 = sim.rate(hd, h, g, sim.quantize(sim.theta_from_relative(rel, 0.0), bits))   # no oracle
    r_ref = sim.rate(hd, h, g, sim.quantize(th_opt, bits))   # same-bit optimal (== r_opt when bits is None)
    gain_opt = r_opt.mean() - r_none.mean()
    out = {"noRIS": float(r_none.mean()), "pred": float(r_pred.mean()), "optimal": float(r_opt.mean()),
           "gap_to_optimal_pct": float(100 * (r_opt.mean() - r_pred.mean()) / r_opt.mean()),
           "share_of_RIS_gain_recovered_pct": float(100 * (r_pred.mean() - r_none.mean()) / gain_opt),
           "pred_no_oracle": float(r_pred0.mean()),
           "gap_no_oracle_pct": float(100 * (r_opt.mean() - r_pred0.mean()) / r_opt.mean())}
    if bits is not None:
        out["gap_vs_same_bit_optimal_pct"] = float(100 * (r_ref.mean() - r_pred.mean()) / r_ref.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset.npz")
    ap.add_argument("--loss", choices=["mae", "circular"], default="circular")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos_noise", type=float, default=0.0, help="std (m) of position noise added in TRAINING")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    d = np.load(args.data)
    data = {k: d[k] for k in d.files}
    xy = torch.as_tensor(data["xy"], dtype=torch.float32)
    los = torch.as_tensor(data["los"].astype(np.int64))
    Y = torch.as_tensor(data["Y"], dtype=torch.float32)
    tr, va = data["train"], data["val"]

    out_dim = N if args.loss == "mae" else 2 * N
    model = build_model(out_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(tr)
        tot = 0.0
        for s in range(0, len(perm), args.batch):
            b = perm[s:s + args.batch]
            xb, lb, yb = xy[b].to(device), los[b].to(device), Y[b].to(device)
            if args.pos_noise > 0:
                xb = xb + args.pos_noise * torch.randn_like(xb)
            loss = loss_fn(model(features(xb, lb)), yb, args.loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        if ep % 5 == 0 or ep == 1:
            v = evaluate(model, data, va, args.loss, device)
            print(f"epoch {ep:3d} | train loss {tot / len(perm):.4f} | val gap to optimal {v['gap_to_optimal_pct']:.1f}%")

    # ---------------- final evaluation (blocked-LOS samples) ----------------
    results = {"loss": args.loss, "train_pos_noise": args.pos_noise}
    for name in ("test_random", "test_holdout"):
        results[name] = evaluate(model, data, data[name], args.loss, device)
    results["test_random_pos_noise"] = {str(s): evaluate(model, data, data["test_random"], args.loss, device, pos_noise=s)
                                       for s in (0.5, 1.0, 2.0)}
    results["test_random_quantized"] = {f"{b}bit": evaluate(model, data, data["test_random"], args.loss, device, bits=b)
                                       for b in (1, 2, 3)}
    print(json.dumps(results, indent=2))
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    torch.save(model.state_dict(), args.out.replace(".json", ".pt"))


if __name__ == "__main__":
    main()
