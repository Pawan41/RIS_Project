"""
ris_sim.py  --  Simple geometry-based RIS channel simulator (SISO, one RIS, one user)

Scene (metres): indoor room 75 x 50. Tx fixed. RIS on the wall y = 50,
8x8 elements in the x-z plane. Rx moves on the floor plane (z = 1.5).

Channels are a FIXED function of position (no random phases), so a neural
network can learn position -> RIS phases:
    g_n  : Tx  -> RIS element n   (amplitude from free-space loss, phase = -2*pi*d/lambda)
    h_n  : RIS element n -> Rx
    h_d  : Tx -> Rx direct path (extra loss when the direct path is blocked)
Received signal:  y = (h_d + sum_n h_n * theta_n * g_n) x + noise

v2: IMPERFECTIONS (used only when an rng is passed to channels()):
  * Shadowing : log-normal amplitude fluctuation (SHADOW_SIGMA_DB), one value per hop per sample.
                It changes the RATE but not the optimal phases.
  * Multipath : each link gets a Rician-like factor: a LOS part plus N_SCATTER paths that bounce
                off random scatterers in the room (power ratio set by RICIAN_K_DB). The scattered
                paths change the optimal phases in a way that position alone cannot predict.
Without an rng the channels are exactly the clean geometry model of v1.
"""
import os
import numpy as np

# ---------------- parameters (change here) ----------------
C = 3e8
FC = 28e9                      # 28 GHz (FR2)
LAM = C / FC
N_SIDE = 8                     # RIS is N_SIDE x N_SIDE
N = N_SIDE * N_SIDE            # number of RIS elements
D_EL = LAM / 2                 # element spacing

ROOM = (75.0, 50.0)            # x, y size
TX = np.array([5.0, 25.0, 3.0])
RIS_CENTER = np.array([40.0, 50.0, 3.0])
RX_HEIGHT = 1.5

PT_DBM = 20.0                  # transmit power
BW = 100e6
NOISE_DBM = -174 + 10 * np.log10(BW) + 7      # thermal noise + 7 dB noise figure
G_ANT_DB = 15.0                # Tx and Rx antenna gain each (applied to all paths)
G_ELEM_DB = 5.0                # RIS element gain (applied once per hop)
RICIAN_K_DB = float(os.environ.get('RIS_K_DB', 0.0))              # LOS-to-scatter power ratio in dB (lower = more multipath; 0 = equal power)
N_SCATTER = int(os.environ.get('RIS_N_SCATTER', 3))                  # number of scattered paths per link
SHADOW_SIGMA_DB = float(os.environ.get('RIS_SHADOW_DB', 4.0))          # log-normal shadowing standard deviation
STATIC_SCATTER = os.environ.get('RIS_STATIC', '0') == '1'   # v3: fixed scatterers (static room) instead of redrawn per sample
BLOCK_LOSS_DB = 50.0           # extra loss on the DIRECT path when LOS is blocked (mmWave NLOS)

PT = 10 ** ((PT_DBM - 30) / 10)
N0 = 10 ** ((NOISE_DBM - 30) / 10)
G_ANT = 10 ** (G_ANT_DB / 20)  # amplitude gain per antenna
G_EL = 10 ** (G_ELEM_DB / 20)  # amplitude gain per element hop

# RIS element positions, shape (N, 3)
_idx = (np.arange(N_SIDE) - (N_SIDE - 1) / 2) * D_EL
_X, _Z = np.meshgrid(_idx, _idx, indexing="ij")
RIS_POS = RIS_CENTER[None, :] + np.stack(
    [_X.ravel(), np.zeros(N), _Z.ravel()], axis=1)


def rx_to_3d(rx_xy):
    """(M,2) floor positions -> (M,3) positions."""
    rx_xy = np.atleast_2d(rx_xy)
    return np.concatenate([rx_xy, np.full((len(rx_xy), 1), RX_HEIGHT)], axis=1)


def _scatter_factor(rng, src, rx, el_pos=None):
    """
    Multipath factor for one link, as a complex multiplier on the LOS component.
      factor = sqrt(K/(K+1)) * 1  +  sqrt(1/(K+1)) * sum_p a_p * exp(-j*2*pi*(L_scatter_p - L_los)/lambda)
    where L_scatter_p is the length of the path bouncing off scatterer p, and a_p ~ CN(0,1)/sqrt(P).
    src: (3,) source position. rx: (M,3) receiver positions.
    el_pos: (N,3) RIS element positions (link RIS->Rx, factor has shape (M,N)),
            or None (link Tx->Rx, factor has shape (M,)).
    """
    M = len(rx)
    K = 10 ** (RICIAN_K_DB / 10)
    P = N_SCATTER
    if STATIC_SCATTER:      # v3: one fixed set of scatterers and gains per link type (static room): multipath depends on position only
        rs = np.random.default_rng(777 + (0 if el_pos is None else 1))
        sc1 = np.stack([rs.uniform(0, ROOM[0], P), rs.uniform(0, ROOM[1], P), rs.uniform(0.5, 3.0, P)], axis=1)
        a1 = (rs.normal(size=P) + 1j * rs.normal(size=P)) / np.sqrt(2 * P)
        sc = np.broadcast_to(sc1[None], (M, P, 3))
        a = np.broadcast_to(a1[None], (M, P))
    else:
        sc = np.stack([rng.uniform(0, ROOM[0], (M, P)), rng.uniform(0, ROOM[1], (M, P)),
                       rng.uniform(0.5, 3.0, (M, P))], axis=2)                # (M,P,3) scatterer positions
        a = (rng.normal(size=(M, P)) + 1j * rng.normal(size=(M, P))) / np.sqrt(2 * P)
    d_s_rx = np.linalg.norm(sc - rx[:, None, :], axis=2)                       # (M,P)
    if el_pos is None:
        d_src_s = np.linalg.norm(sc - src[None, None, :], axis=2)              # (M,P)
        d_los = np.linalg.norm(rx - src[None, :], axis=1)                      # (M,)
        ph = np.exp(-1j * 2 * np.pi * (d_src_s + d_s_rx - d_los[:, None]) / LAM)
        scat = np.sum(a * ph, axis=1)                                          # (M,)
    else:
        d_el_s = np.linalg.norm(el_pos[None, None, :, :] - sc[:, :, None, :], axis=3)   # (M,P,N)
        d_los = np.linalg.norm(el_pos[None, :, :] - rx[:, None, :], axis=2)             # (M,N)
        ph = np.exp(-1j * 2 * np.pi * (d_el_s + d_s_rx[:, :, None] - d_los[:, None, :]) / LAM)
        scat = np.sum(a[:, :, None] * ph, axis=1)                                       # (M,N)
    return np.sqrt(K / (K + 1)) + np.sqrt(1 / (K + 1)) * scat


def channels(rx_xy, los, rng=None):
    """
    rx_xy : (M,2) receiver positions
    los   : (M,) 1 = direct path clear, 0 = direct path blocked
    rng   : None  -> clean geometry channels (v1 behaviour)
            numpy Generator -> add multipath + shadowing (random, different for every sample)
    returns hd (M,), h (M,N), g (N,)   (g is the fixed Tx->RIS channel)
    """
    rx = rx_to_3d(rx_xy)
    los = np.asarray(los).reshape(-1)

    d_tx_el = np.linalg.norm(RIS_POS - TX[None, :], axis=1)                    # (N,)
    g = G_ANT * G_EL * (LAM / (4 * np.pi * d_tx_el)) * np.exp(-1j * 2 * np.pi * d_tx_el / LAM)

    d_el_rx = np.linalg.norm(RIS_POS[None, :, :] - rx[:, None, :], axis=2)     # (M,N)
    h = G_ANT * G_EL * (LAM / (4 * np.pi * d_el_rx)) * np.exp(-1j * 2 * np.pi * d_el_rx / LAM)

    d_dir = np.linalg.norm(rx - TX[None, :], axis=1)                           # (M,)
    hd = G_ANT ** 2 * (LAM / (4 * np.pi * d_dir)) * np.exp(-1j * 2 * np.pi * d_dir / LAM)
    hd = hd * np.where(los == 1, 1.0, 10 ** (-BLOCK_LOSS_DB / 20))

    if rng is not None:
        M = len(rx)
        h = h * _scatter_factor(rng, TX, rx, el_pos=RIS_POS)                   # multipath on RIS->Rx
        hd = hd * _scatter_factor(rng, TX, rx, el_pos=None)                    # multipath on direct path
        sh = lambda: 10 ** (SHADOW_SIGMA_DB * rng.normal(size=M) / 20)         # log-normal shadowing (amplitude)
        h = h * sh()[:, None]
        hd = hd * sh()
    return hd, h, g


def rate(hd, h, g, theta):
    """Achievable rate (bit/s/Hz). theta: (M,N) complex unit-modulus or None for no RIS."""
    if theta is None:
        tot = hd
    else:
        tot = hd + np.sum(h * theta * g[None, :], axis=1)
    return np.log2(1 + PT * np.abs(tot) ** 2 / N0)


def optimal_theta(hd, h, g):
    """Continuous-phase optimum for SISO: every reflected path aligned with the direct path."""
    return np.exp(1j * (np.angle(hd)[:, None] - np.angle(h * g[None, :])))


def relative_phase(theta):
    """Phase of each element relative to element 0, wrapped to [0, 2*pi). Shape (M,N).
    The common (global) phase is removed because it is not predictable from position
    (it changes every wavelength, ~1 cm). It is a single number that Stage-2 pilots can fix."""
    ph = np.angle(theta)
    return np.mod(ph - ph[:, [0]], 2 * np.pi)


def theta_from_relative(rel, alpha=0.0):
    """Rebuild unit-modulus theta from relative phases and a global phase alpha (scalar or (M,))."""
    alpha = np.asarray(alpha).reshape(-1, 1) if np.ndim(alpha) else alpha
    return np.exp(1j * (rel + alpha))


def best_global_phase(hd, h, g, rel):
    """Oracle global phase: align the RIS sum with the direct path (an upper bound on what
    1 pilot-based search of alpha could reach)."""
    s = np.sum(h * np.exp(1j * rel) * g[None, :], axis=1)
    return np.angle(hd) - np.angle(s)


def quantize(theta, bits):
    """Quantize phases to 2**bits levels (bits=None -> continuous)."""
    if bits is None:
        return theta
    L = 2 ** bits
    ph = np.mod(np.angle(theta), 2 * np.pi)
    q = np.round(ph / (2 * np.pi / L)) * (2 * np.pi / L)
    return np.exp(1j * q)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    M = 2000
    rx = np.stack([rng.uniform(2, ROOM[0] - 2, M), rng.uniform(2, ROOM[1] - 5, M)], axis=1)
    for los_val, name in [(1, "LOS clear"), (0, "LOS blocked")]:
        los = np.full(M, los_val)
        hd, h, g = channels(rx, los)
        th_opt = optimal_theta(hd, h, g)
        th_rand = np.exp(1j * rng.uniform(0, 2 * np.pi, (M, N)))
        rel = relative_phase(th_opt)
        a = best_global_phase(hd, h, g, rel)
        th_rel = theta_from_relative(rel, a)
        print(f"[{name}] mean rate  noRIS={rate(hd,h,g,None).mean():.2f}  "
              f"random={rate(hd,h,g,th_rand).mean():.2f}  "
              f"optimal={rate(hd,h,g,th_opt).mean():.2f}  "
              f"rel+oracle alpha={rate(hd,h,g,th_rel).mean():.2f}  "
              f"2-bit optimal={rate(hd,h,g,quantize(th_opt,2)).mean():.2f}")
