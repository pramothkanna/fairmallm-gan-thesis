# -*- coding: utf-8 -*-
"""evaluate_all_versions.py -- one evaluation of every full-data stage and baseline with the same protocol.

Data sets (data/synthetic/): v1, v2, v3 (proposed model, its three full-data stages), ablations for RQ3
(each generator without D2; v3 without its post-generation stage and with calibration only), MALLM-GAN (flat),
CTGAN and CTGAN + module (baselines). References: all real training students,
2,000 and 623 random real training students (623 = size of the MALLM-GAN set).
Protocol: src/evaluate.py (GRU early-warning model, 5 seeds, the same 3,847 real test students, +/- module,
paired bootstrap with 1,000 resamples). The data-scarce stage (v4) is evaluated by analysis/run_final_eval.py.

python analysis/evaluate_all_versions.py --data_dir data/oulad_processed --synth_dir data/synthetic --out results/evaluation
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import evaluate as V

SETS = {"v1": "v1", "v2": "v2", "v3": "v3", "v1_no_d2": "ablation/v1_no_d2", "v2_no_d2": "ablation/v2_no_d2",
        "v3_no_d2": "ablation/v3_no_d2", "v3_generator_only": "ablation/v3_generator_only",
        "v3_calibration_only": "ablation/v3_calibration_only",
        "mallm_flat": "baselines/mallm_flat", "ctgan": "baselines/ctgan", "ctgan_module": "baselines/ctgan_module"}
R2 = "TRTR-n (real n=2000)"
PAIRS = [("TSTR v2", "TSTR v1"), ("TSTR v1", "TSTR ctgan"), ("TSTR v1", "TSTR mallm_flat"), ("TSTR v1", R2),
         ("TSTR v2", "TSTR ctgan"), ("TSTR v2", "TSTR mallm_flat"), ("TSTR v2", R2),
         ("TSTR v3", "TSTR v2"), ("TSTR v3", "TSTR ctgan_module"), ("TSTR v3", "TSTR ctgan"),
         ("TSTR v3", "TSTR mallm_flat"), ("TSTR v3", R2), ("TSTR mallm_flat", "TRTR-n (real n=623)"),
         ("TSTR v1", "TSTR v1_no_d2"), ("TSTR v2", "TSTR v2_no_d2"),
         ("TSTR v3_generator_only", "TSTR v3_no_d2"), ("TSTR v3", "TSTR v3_no_d2"),
         ("TSTR v3", "TSTR v3_generator_only"), ("TSTR v3", "TSTR v3_calibration_only")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--synth_dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    synth = {k: os.path.join(a.synth_dir, v) for k, v in SETS.items()}
    V.run(a.data_dir, a.out, synth, seeds=tuple(range(a.seeds)), augment=(), mod_variants=True, boot_pairs=PAIRS,
          quality=True, trtr_n_sizes=[623, 2000], B=1000, trtr_all=True)
