# How to reproduce

All commands run from the repository root. Python 3.10 or later; `pip install -r requirements.txt`.
GPU steps run on Kaggle (free tier, 2 × NVIDIA T4); everything else runs on a CPU.

## 1. Data

```
# the small OULAD tables are in data/oulad_raw/; add studentVle.csv from https://analyse.kmi.open.ac.uk/open_dataset
python src/preprocess_oulad.py --data_dir data/oulad_raw --out_dir data/oulad_processed   # optional: the result is already in the repository
python tests/test_real_pool.py data/oulad_processed                                       # frozen split and real pools
```

## 2. Design checks (CPU, real students only, about 35 and 80 minutes)

```
python analysis/design_check_window.py      --raw data/oulad_raw --studentvle data/oulad_raw/studentVle.csv --processed data/oulad_processed --out results/design_checks/observation_window
python analysis/design_check_aggregation.py --raw data/oulad_raw --studentvle data/oulad_raw/studentVle.csv --processed data/oulad_processed --out results/design_checks/time_aggregation
```

## 3. Generation (GPU, Kaggle)

```
python kaggle/make_notebooks.py     # writes generate_full.ipynb, generate_n500.ipynb, generate_n1000.ipynb
```

Import a notebook on Kaggle (File → Import Notebook), attach `data/oulad_processed` as a dataset, choose
GPU T4 × 2 and Internet on, and run all cells (4 to 8 hours). Version switches in `Config` (src/fair_mallm_gan.py):

| Version | Config |
| --- | --- |
| v3 | `activity_plan=False, module_aware=False, activity_first=False` |
| v4.3 | `activity_plan=True, plan_mode="constrained", module_aware=False, activity_first=False` |
| v6.1 | defaults (`module_aware=True, activity_first=True`), `n_real=0`, four runs with `seed` 42, 43, 44, 45 |
| v7 | defaults, `n_real=500` or `n_real=1000`, `n_synthetic=4000` |
| without D2 (RQ3) | `mode="no_fair"` |
| MALLM-GAN baseline | `mode="mallm_flat", module_aware=False` |

The exact configurations of the runs behind the released data are in `configs/`.

## 4. Post-generation stage (CPU, minutes)

```
python analysis/tune_postprocess.py --data_dir data/oulad_processed --pool r42=<run dir> r43=<run dir> r44=<run dir> r45=<run dir> --n 2000 --out results/tune
python src/postprocess.py --data_dir data/oulad_processed --pool r42=<run dir> r43=<run dir> r44=<run dir> r45=<run dir> \
       --n 2000 --fair_keep 0.7 --spd_weight 1 --lam 0.01 --seed 0 --out_dir data/synthetic/v6_1
```

## 5. Baselines (CPU)

```
python src/baseline_ctgan.py --data_dir data/oulad_processed --out_dir data/synthetic/baselines/ctgan
python src/baseline_ctgan.py --data_dir data/oulad_processed --out_dir data/synthetic/baselines/ctgan_module --with_module
python src/baseline_ctgan.py --data_dir data/oulad_processed --out_dir data/synthetic/baselines/ctgan_n500 --n_real 500
```

## 6. Evaluation (CPU)

```
python analysis/evaluate_all_versions.py --data_dir data/oulad_processed --synth_dir data/synthetic --out results/evaluation   # about 45 minutes
python analysis/run_final_eval.py --data_dir data/oulad_processed --v7_dir <folder with kaggle/run_n500, kaggle/run_n1000>        # data-scarce setting
```

Both evaluations score every data set on the same 3,847 real test students with 5 GRU seeds and report paired
bootstrap 95 % confidence intervals.
