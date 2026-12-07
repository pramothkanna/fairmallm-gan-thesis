# Data

## oulad_raw/

The small tables of the Open University Learning Analytics Dataset (OULAD; Kuzilek, Hlosta and Zdrahal, 2017,
Scientific Data 4:170171, https://doi.org/10.1038/sdata.2017.171), released under CC BY 4.0:
`courses.csv`, `assessments.csv`, `studentAssessment.csv`, `studentInfo.csv`, `studentRegistration.csv`, `vle.csv`,
`OULAD.names`.

`studentVle.csv` (454 MB, daily clicks) is larger than GitHub allows and is **not included**. Download the full
dataset from https://analyse.kmi.open.ac.uk/open_dataset and put `studentVle.csv` into this folder. It is only needed
to rebuild `oulad_processed/` (`src/preprocess_oulad.py`) and for the two design checks
(`analysis/design_check_window.py`, `analysis/design_check_aggregation.py`).

## oulad_processed/

Output of `src/preprocess_oulad.py` (30 % observation window, weekly bins, 5 features, label withdrawn or fail),
in the order of `student_keys.npy` (32,593 registrations; the active cohort and the frozen split are applied by
`src/common.py` and `src/fixed_split.py`).

| File | Content |
| --- | --- |
| `X_seq.npy` | (32593, 12, 5) weekly values: homepage, subpage, oucontent clicks, quiz interactions, weekly assessment score |
| `mask.npy` | (32593, 12) 1 for weeks inside the student's 30 % window |
| `y.npy` | 1 = withdrawn or fail (at risk), 0 = pass or distinction |
| `S_gender.npy` | 1 = female, 0 = male |
| `student_keys.npy` | module, presentation and student id of each row |
| `student_static.csv` | static attributes per row (module, presentation, demographics, final result) |
| `weekly_panel_wide.csv` | the weekly panel as a readable table |
| `meta.json`, `scaler_stats.json` | feature order, switches, shapes; scaling statistics |

`serialized_panels.csv` and `weekly_panel_long.csv` are written by the preprocessing script as well but are not
stored here (size); they are not needed by any other script.

## synthetic/

Released synthetic students (training students only were used to make them). Each folder holds
`synth_X_seq.npy`, `synth_mask.npy`, `synth_y.npy`, `synth_S_gender.npy` and, where the generator knows the module,
`synth_module.npy` (index into `AAA..GGG`).

| Folder | Data set |
| --- | --- |
| `v1/`, `v2/`, `v3/` | proposed model at the three full-data stages (v1, v2: 1,999 students; v3: 2,000) |
| `v4_n500/`, `v4_n1000/` | final version, generator and post-generation stage saw only 500 / 1,000 real students |
| `baselines/ctgan`, `baselines/ctgan_module`, `baselines/mallm_flat` | baselines trained on all training students (MALLM-GAN: 623 accepted students) |
| `baselines/ctgan_n500` ... `ctgan_module_n1000` | CTGAN baselines trained on the same 500 / 1,000 real students as v4 |
| `ablation/` | `v1_no_d2`, `v2_no_d2`, `v3_no_d2` (generators without D2, label parity and the fairness rule), `v3_generator_only` (raw output of the v3 run with seed 42), `v3_calibration_only`, `v4_n500_raw`, `v4_n500_calib`, `v4_n1000_raw`, `v4_n1000_calib` |
