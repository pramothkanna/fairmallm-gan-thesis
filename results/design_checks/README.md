# Design checks: observation window and time aggregation

Both checks use real OULAD students only (no generation), the GRU of `src/eval_core.py` (5 seeds, frozen split) and
score on the validation students; the test students are not used. Rules for reading the results were written down
before the runs (`decision.json`).

## observation_window/ (`analysis/design_check_window.py`)

| Window | Weeks | Validation students | AUC [95 % CI] | SPD within | TPR gap within | Eventual at-risk students already unregistered |
| --- | --- | --- | --- | --- | --- | --- |
| 10 % | 4 | 4,191 | 0.736 [0.724, 0.753] | +0.019 | −0.009 | 27 % |
| 20 % | 7–8 | 4,022 | 0.791 [0.780, 0.808] | +0.061 | +0.061 | 34 % |
| **30 %** | 11–12 | 3,899 | **0.828 [0.819, 0.846]** | +0.063 | +0.071 | **39 %** |
| 40 % | 14–16 | 3,786 | 0.855 [0.847, 0.872] | +0.062 | +0.049 | 43 % |
| 50 % | 17–20 | 3,689 | 0.889 [0.880, 0.902] | +0.058 | +0.033 | 47 % |
| 60 % | 21–24 | 3,592 | 0.910 [0.903, 0.923] | +0.048 | +0.021 | 51 % |

Accuracy rises with every further 10 % (significant on the same students), so 30 % is not the most accurate window.
It is the earliest window whose whole 95 % CI lies above AUC 0.80, and at 30 % 61 % of the students who will withdraw
or fail are still enrolled (49 % at 60 %). The 30 % cutoff is therefore kept as the trade-off between accuracy and
the share of at-risk students who can still be reached.

## time_aggregation/ (`analysis/design_check_aggregation.py`)

| Aggregation | Steps | AUC (mean ± sd) | SPD within | TPR gap within | FPR gap within |
| --- | --- | --- | --- | --- | --- |
| daily | 84 | 0.828 ± 0.003 | +0.065 | +0.065 | +0.032 |
| **weekly** | 12 | **0.828 ± 0.001** | +0.063 | +0.071 | +0.025 |
| two-weekly | 6 | 0.826 ± 0.001 | +0.062 | +0.068 | +0.024 |
| monthly | 3 | 0.827 ± 0.002 | +0.075 | +0.075 | +0.043 |
| one total | 1 | 0.788 ± 0.002 | +0.045 | +0.021 | +0.031 |

Paired bootstrap, weekly minus: daily +0.000 [−0.005, +0.005], monthly +0.001 [−0.005, +0.008], one total
+0.040 [+0.030, +0.049]. Every bin length that keeps the time order predicts equally well; weekly bins are kept because
they are 7 times shorter than daily sequences for the LLM and keep 4 times the resolution of monthly bins, which the
week-level realism checks and a weekly early-warning system need.
