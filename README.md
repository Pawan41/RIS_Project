# Two-Stage Position-Assisted RIS Phase Configuration

A geometry-based 28 GHz indoor SISO Reconfigurable Intelligent Surface (RIS) simulation framework combining:

1. **Stage 1 (Position → Relative Phases):** A 6-layer MLP trained with Fourier position features to predict relative RIS phase shifts from `(rx_x, rx_y, los)`, comparing a wrap-aware **circular loss** (`1 - cos(error)`) against a baseline **MAE loss**.
2. **Stage 2 (Grouped DFT Pilot Refinement):** Orthogonal DFT probing with `K` pilots (`G = K - 1` contiguous groups) to estimate the unknown global phase (`K = 2`) and refine against multipath mismatch (`K = 3..64`), scaling to full least-squares estimation at `K = 65`.

The framework evaluates robustness under **multipath (Rician fading)**, **log-normal shadowing**, **spatial hold-out generalization** (`x > 50, y < 20`), **position noise**, and **1–3 bit quantized phase shifters**.

---

## Repository Structure

| File | Description |
| --- | --- |
| `ris_sim.py` | 28 GHz SISO RIS channel simulator (`75 × 50 m` room, `8 × 8` = 64-element RIS, shadowing, Rician multipath, optional static scatterers) |
| `make_dataset.py` | Generates `100,000`-sample dataset (`[rx_x, rx_y, los]` → relative optimal phases) with realized channels and random / hold-out splits |
| `train_dnn.py` | Stage 1 DNN training and evaluation (`circular` vs. `mae` loss, position noise, 1–3 bit quantization) |
| `stage2.py` | Stage 2 grouped DFT pilot refinement and full 65-probe LS baseline |
| `stage2_lowbit.py` | Stage 2 evaluation with 1–3 bit quantized phase shifters (quantizing both probes and final configuration) |
| `run_experiments.py` | Multi-seed aggregation (exports JSON + LaTeX tables) and 9-setting imperfection sweep driver |
| `sweep_local.py` | Defines the 9 channel-imperfection sensitivity settings and geometry-only sweep |
| `run_all.py` | End-to-end master pipeline script |
| `make_figures.py` | Generates figures and `results_report.txt` from finished JSON runs (no PyTorch required) |
| `README_RUN.md` | Original quick-start notes for running on Google Colab |
| `your_results/` | Saved outputs from a 3-seed run (raw JSONs, summary report, and PNG figures) |

---

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
# Preview commands without running
python run_all.py --dry_run

# Fast smoke test (1 seed, 3 epochs, skips sensitivity sweep)
python run_all.py --quick

# Full reproduction (recommended on a GPU, e.g., Google Colab)
python run_all.py

# Full run without the 9-setting sensitivity sweep
python run_all.py --skip_sweep
```

### Regenerate figures from saved results (no PyTorch required)

```bash
python make_figures.py --runs your_results --out figures
```

### Sanity checks (no PyTorch or dataset required)

```bash
python ris_sim.py
python stage2_lowbit.py --selftest
```

---

## Key Results (`your_results/`, 3 training seeds)

Evaluated on blocked-LOS samples (`4,341` random test samples: `no-RIS = 0.847`, `optimal = 1.912 bit/s/Hz`; `6,660` unseen-region samples: `no-RIS = 0.194`, `optimal = 0.828 bit/s/Hz`). Full text tables are available in [`your_results/results_report.txt`](your_results/results_report.txt).

### Stage 1: Gap to Optimal Rate (%, lower is better)

| Test Condition | Circular Loss | MAE Loss |
| :--- | :---: | :---: |
| Random, oracle global phase | **10.8 ± 0.0** | 22.8 ± 0.2 |
| Random, no oracle (`α = 0`) | **33.3 ± 0.0** | 41.8 ± 0.1 |
| Unseen region, oracle phase | **36.1 ± 2.7** | 43.9 ± 2.1 |
| Unseen region, no oracle | **58.6 ± 1.3** | 63.4 ± 1.0 |
| Position noise (2 m, random) | **16.1 ± 0.0** | 25.8 ± 0.1 |
| 2-bit (vs. same-bit optimal) | **10.5 ± 0.0** | 21.9 ± 0.2 |
| Share of RIS gain recovered | **80.6 ± 0.0%** | 59.1 ± 0.3% |

![Stage 1 comparison](your_results/fig_stage1.png)

### Stage 2: Grouped DFT Pilot Refinement (circular network, gap to optimal rate %)

| Test Set | Pilot Gain | `K = 0` | `K = 2` | `K = 4` | `K = 8` | `K = 16` | `K = 32` | `K = 65` (Full LS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random | 0 dB | 33.3 | **22.1** | 30.1 | 34.4 | 37.4 | 41.5 | 45.5 |
| Random | 10 dB | 33.3 | **13.3** | 15.0 | 17.0 | 18.8 | 24.0 | 30.4 |
| Random | 20 dB | 33.3 | 11.1 | 9.4 | 7.4 | **5.5** | 7.4 | 11.7 |
| Unseen | 0 dB | 58.6 | **53.0** | 57.7 | 61.7 | 64.4 | 67.9 | 70.8 |
| Unseen | 10 dB | 58.6 | 42.6 | **37.7** | 39.7 | 42.3 | 50.4 | 58.3 |
| Unseen | 20 dB | 58.6 | 37.2 | 24.2 | 18.7 | **14.7** | 20.5 | 30.0 |

| Random Positions | Unseen Region |
| :---: | :---: |
| ![Stage 2 random](your_results/fig_stage2_random.png) | ![Stage 2 unseen](your_results/fig_stage2_unseen.png) |

### Low-Bit Hardware & Sensitivity Sweep

| 1–3 Bit Phase Shifters (20 dB) | Channel-Imperfection Sensitivity (20 dB) |
| :---: | :---: |
| ![Low-bit results](your_results/fig_lowbit.png) | ![Sensitivity sweep](your_results/fig_sensitivity.png) |

---

## Notes

- Large generated files (`*.npz`, `*.pt`, `runs/`, `figures/`) are excluded via `.gitignore`.
- Running `python run_all.py` reproduces the full pipeline and writes fresh outputs to `runs/` and `figures/`.
