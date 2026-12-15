# FairMALLM-GAN: Fair and Temporally-Aware LLM-Guided Synthetic Student Data

Code, data and results of my Master thesis (University of Koblenz, Faculty 4 – Computer Science).

FairMALLM-GAN generates synthetic students as **12-week activity sequences** from the Open University Learning
Analytics Dataset (OULAD). A frozen LLM (Qwen2.5-7B-Instruct) writes the students; two logistic-regression
discriminators (D1: realism, D2: gender fairness) judge each batch and their findings are written back into the
prompt. A CPU post-generation stage calibrates the values (quantile mapping) and selects a fair subset (influence
functions). The data are judged by how well and how fairly a GRU early-warning model trained on them predicts
withdrawal or failure of **real** students after 30 % of a module.

## Research questions (RQ1–RQ3 answered here)

| RQ | Question | Answer in short |
| --- | --- | --- |
| RQ1 | Can the LLM-GAN mitigate historical bias compared with OULAD? | The label gap between women and men is removed (label SPD 0.000 against +0.016 among the real training students) and gender leakage in the features stays at the level of real data inside modules. Early-warning models trained on the synthetic data are as fair as models trained on the same amount of real data, and with 1,000 real students fairer than the real pool. |
| RQ2 | Does the synthetic data preserve the temporal dynamics needed for early prediction? | Yes. Realism discriminator at chance (D1 0.51), week-to-week autocorrelation 0.587 (real 0.591); the 2,000 synthetic students of v3 train a better model than 2,000 real students (AUC 0.768 vs 0.760, CI excludes 0). |
| RQ3 | What does enforcing fairness cost in accuracy, compared with baselines without fairness? | In the final model nothing: the fairness-guided selection raises AUC (+0.011) and the module-aware fairness discriminator does not lower it. The proposed data beat CTGAN (+0.044 AUC) and MALLM-GAN (+0.058) at equal fairness. |
| RQ4 | Generalisation to a second domain (BIBB/BAuA ETB 2018) | next step, not part of this repository state |

## Versions

| Version | Adds | GRU AUC on real test students |
| --- | --- | --- |
| v1 | first complete FairMALLM-GAN: frozen LLM, D1/D2 feedback loop, label parity, filters | 0.686 |
| v2 | activity plans from real students, enforced by constrained decoding | 0.721 |
| v3 | module-aware generation, temporal calibration, fairness-guided selection | 0.768 |
| **v4 (final)** | the same pipeline from only 500 or 1,000 real students (data-efficiency claim of the proposal) | 0.766 (500) / 0.751 (1,000) |

All versions are switches of one code base (`src/fair_mallm_gan.py`, `Config`); see `docs/RUN_GUIDE.md`.

## Main results (GRU, 5 seeds, the same 3,847 real test students)

Full training data (`results/evaluation/`):

| Training data | n | AUC | F1 | SPD within modules | TPR gap within modules |
| --- | --- | --- | --- | --- | --- |
| Real, all training students | 18,166 | 0.832 | 0.704 | +0.046 | +0.066 |
| Real, same size | 2,000 | 0.760 | 0.600 | +0.049 | +0.071 |
| **v3** | 2,000 | **0.768** | **0.639** | +0.058 | +0.076 |
| v2 | 1,999 | 0.721 | 0.586 | +0.069 | +0.087 |
| v1 | 1,999 | 0.686 | 0.563 | +0.072 | +0.062 |
| CTGAN | 2,000 | 0.724 | 0.595 | +0.073 | +0.100 |
| CTGAN + module | 2,000 | 0.691 | 0.554 | +0.068 | +0.088 |
| MALLM-GAN (flat) | 623 | 0.710 | 0.563 | +0.057 | +0.069 |

Data-scarce setting, final version v4 (`results/final_data_scarce/`):

| Training data | AUC (500 real) | AUC (1,000 real) |
| --- | --- | --- |
| the real pool itself | 0.726 | 0.733 |
| **v4, 2,000 synthetic students from the pool** | **0.766** | **0.751** |
| CTGAN on the pool | 0.462 | 0.361 |
| CTGAN + module on the pool | 0.653 | 0.654 |
| pool + v4 | 0.767 | 0.770 |

From 500 real students the method gives a better early-warning model than the 500 students themselves
(+0.040 AUC, 95 % CI [+0.029, +0.051]) and about as good as one trained on 2,000 real students.

## Repository layout

| Folder | Content |
| --- | --- |
| `src/` | preprocessing (`preprocess_oulad.py`), frozen split (`fixed_split.py`, `common.py`), real pools (`real_pool.py`), generator (`fair_mallm_gan.py`), post-generation stage (`postprocess.py`), CTGAN baseline, evaluation (`eval_core.py`, `evaluate.py`, `evaluate_scarce.py`) |
| `analysis/` | design checks (`design_check_window.py`, `design_check_aggregation.py`), tuning (`tune_postprocess.py`), evaluation of all versions (`evaluate_all_versions.py`), final experiment (`run_final_eval.py`) |
| `kaggle/` | builder of the self-contained Kaggle notebooks (GPU runs) |
| `configs/` | exact configurations of the runs behind the released data |
| `data/` | small OULAD tables, processed tensors, released synthetic data (see `data/README.md`) |
| `results/` | `generation_runs/` (rounds, generated and rejected students, final checks, exact prompts of every run), `design_checks/`, `evaluation/`, `final_data_scarce/` (CSV and JSON); see `results/README.md` |
| `tests/` | constrained decoding, post-generation stage, real pools and frozen split |
| `eda/`, `notebooks/` | initial data analysis of OULAD |

## Data

OULAD (Kuzilek, Hlosta and Zdrahal, 2017, https://doi.org/10.1038/sdata.2017.171) is public under CC BY 4.0. The
small tables and the processed tensors are included; `studentVle.csv` (454 MB) must be downloaded from
https://analyse.kmi.open.ac.uk/open_dataset. The BIBB/BAuA Campus File for RQ4 is licensed and not included.

AI assistance (Claude) was used for code review and part of the implementation; all design decisions and
results are checked and owned by the author.
