# -*- coding: utf-8 -*-
"""evaluate_all_versions.py -- one evaluation of every full-data stage and baseline with the same protocol.

Data sets (data/synthetic/): v3, v4.3, v6.1 (proposed model, its three full-data stages), ablations for RQ3
(each generator without D2; v6.1 without its post-generation stage and with calibration only), MALLM-GAN (flat),
CTGAN and CTGAN + module (baselines). References: all real training students,
2,000 and 623 random real training students (623 = size of the MALLM-GAN set).
Protocol: src/evaluate.py (GRU early-warning model, 5 seeds, the same 3,847 real test students, +/- module,
paired bootstrap with 1,000 resamples). The data-scarce stage (v7) is evaluated by analysis/run_final_eval.py.

python analysis/evaluate_all_versions.py --data_dir data/oulad_processed --synth_dir data/synthetic --out results/evaluation
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import evaluate as V

SETS = {"v3": "v3", "v4_3": "v4_3", "v6_1": "v6_1", "v3_no_d2": "ablation/v3_no_d2", "v4_3_no_d2": "ablation/v4_3_no_d2",
        "v6_1_no_d2": "ablation/v6_1_no_d2", "v6_1_generator_only": "ablation/v6_1_generator_only",
        "v6_1_calibration_only": "ablation/v6_1_calibration_only",
        "mallm_flat": "baselines/mallm_flat", "ctgan": "baselines/ctgan", "ctgan_module": "baselines/ctgan_module"}
R2 = "TRTR-n (real n=2000)"
PAIRS = [("TSTR v4_3", "TSTR v3"), ("TSTR v3", "TSTR ctgan"), ("TSTR v3", "TSTR mallm_flat"), ("TSTR v3", R2),
         ("TSTR v4_3", "TSTR ctgan"), ("TSTR v4_3", "TSTR mallm_flat"), ("TSTR v4_3", R2),
         ("TSTR v6_1", "TSTR v4_3"), ("TSTR v6_1", "TSTR ctgan_module"), ("TSTR v6_1", "TSTR ctgan"),
         ("TSTR v6_1", "TSTR mallm_flat"), ("TSTR v6_1", R2), ("TSTR mallm_flat", "TRTR-n (real n=623)"),
         ("TSTR v3", "TSTR v3_no_d2"), ("TSTR v4_3", "TSTR v4_3_no_d2"),
         ("TSTR v6_1_generator_only", "TSTR v6_1_no_d2"), ("TSTR v6_1", "TSTR v6_1_no_d2"),
         ("TSTR v6_1", "TSTR v6_1_generator_only"), ("TSTR v6_1", "TSTR v6_1_calibration_only")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--synth_dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    synth = {k: os.path.join(a.synth_dir, v) for k, v in SETS.items()}
    V.run(a.data_dir, a.out, synth, seeds=tuple(range(a.seeds)), augment=(), mod_variants=True, boot_pairs=PAIRS,
          quality=True, trtr_n_sizes=[623, 2000], B=1000, trtr_all=True)
