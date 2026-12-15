# Results

| Folder | Content |
| --- | --- |
| `generation_runs/` | record of every LLM generation run (v1, v2, the four v3 runs, v4 for 500 and 1,000 real students, the runs without D2, MALLM-GAN): `rounds.csv` (one row per scored round of the adversarial loop: requested, accepted and pooled students, D1, D2, score, in band, quiz and assessment week shares, plan recall, minutes), `stage_counts.csv` (requested, accepted and rejected students by reason, per run and stage), `final_checks.csv` (D1, D2, label and gender rates, all-zero shares, convergence, best round, run hours of each released run); `prompts/` holds the exact system prompts, rebuilt example user prompts, module cards and the feedback blocks used. Extracted from the Kaggle run files. |
| `design_checks/` | observation window (10 % to 60 %) and time aggregation (daily to one total), real students only, validation set; see `design_checks/README.md` |
| `evaluation/` | one evaluation of every full-data data set with the same protocol (`analysis/evaluate_all_versions.py`): v1, v2, v3, ablations, MALLM-GAN, CTGAN, CTGAN + module, real references |
| `final_data_scarce/` | final experiment, v4 from 500 or 1,000 real students (`analysis/run_final_eval.py`), and v4 against v3 (`bootstrap_vs_v3.json`) |

Files: `utility_fairness.csv` (GRU on the 3,847 real test students, mean over 5 seeds: accuracy, balanced accuracy, F1,
AUC, SPD overall and within modules, TPR gap and FPR gap within modules, ABROCA), `data_quality.csv` (D1, D2, label SPD,
realism and privacy metrics per data set), `bootstrap.json` (paired bootstrap, 1,000 resamples, 95 % CI) and
`results.json` (everything, including SPD per module).

Condition names: `TRTR` = GRU trained on real training students, `TRTR-n` = a random real subset of size n,
`TSTR <set>` = trained on a synthetic set, `+mod` = the module is a GRU input, `REAL pool` = the real pool of the
data-scarce setting, `AUG` = pool plus synthetic students.
