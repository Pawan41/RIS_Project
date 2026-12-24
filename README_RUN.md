# Run everything (Google Colab or any machine with PyTorch)

1. Upload this folder (or the zip) to Colab and open a terminal / cell:
       !unzip -q ris_full.zip && cd ris_full
       !pip -q install torch numpy matplotlib
2. Check the pipeline in a few minutes:   !python run_all.py --quick
3. Full run (what the paper reports):      !python run_all.py
   (skip the slowest part with  --skip_sweep ; print commands only with --dry_run)
4. Outputs
       figures/fig_stage1.png  fig_stage2_random.png  fig_stage2_unseen.png  fig_lowbit.png  fig_sensitivity.png
       figures/results_report.txt   (every table printed as text)
       runs/*.json                  (raw results)

Files: ris_sim.py (channel simulator) | make_dataset.py | train_dnn.py (Stage 1) | stage2.py (grouped DFT probes)
       stage2_lowbit.py (1-3 bit shifters) | sweep_local.py (9 settings) | run_experiments.py (seeds + sweep)
       run_all.py (master) | make_figures.py (plots + tables, no torch needed)

make_figures.py alone, on already finished runs:   python make_figures.py --runs runs --out figures
The folder your_results/ holds the results and figures already produced for the paper.
