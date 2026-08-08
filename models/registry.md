# Model registry

## Temperature + rain, +1/+3/+7 day horizons

| Field | Value |
|---|---|
| Run name | `gru32_win21_neighbors_2026-08-06_v9` |
| Checkpoint | `models/checkpoints/gru32_win21_neighbors_2026-08-06_v9.pt` (DVC-tracked) |
| Test temperature error (MAE, C) | 1 day: 1.32, 3 days: 2.26, 7 days: 2.63 |
| Date promoted | 2026-08-07 |
| Reason | First real model from this project's full data; clearly better than the earlier prototype for 1-3 day forecasts. Main known weakness: accuracy fades to roughly seasonal-average level by 7 days out. |

## Temperature (mean + min + max) + rain, +1/+3/+7 day horizons

| Field | Value |
|---|---|
| Run name | `gru32_win21_neighbors_minmax_2026-08-08_v11` |
| Checkpoint | `models/checkpoints/gru32_win21_neighbors_minmax_2026-08-08_v11.pt` (DVC-tracked) |
| Builds on | `v9` - same data pipeline and hyperparameters, adds two new prediction heads (daily max, daily min temperature) on top of v9's existing mean-temperature and rain heads |
| Test skill vs. seasonal climatology | max: 1 day 0.62, 3 days 0.19, 7 days 0.03; min: 1 day 0.72, 3 days 0.25, 7 days ~0.00 (v9's own mean-temperature: 1 day 0.74, 3 days 0.26, 7 days 0.03, for comparison) |
| Test anomaly correlation (1 day) | max 0.45, min 0.49 - both noticeably weaker than v9's mean-temperature (0.85), meaning the new heads are less confident about which parts of Bulgaria are unusually hot or cold on a given day |
| Date promoted | 2026-08-08 |
| Reason | Only model with min/max temperature prediction. Genuinely useful at 1-3 days out; by 7 days the min-temperature head has no meaningful skill left (max is only marginally better than climatology too), matching and slightly extending v9's own known 7-day weakness. Mean-temperature accuracy is essentially close to v9 (within normal run-to-run variance); rain AUC is mildly but consistently lower than v9 at every horizon (about 1-1.5% relative), a small accepted cost of splitting the loss across four learned tasks instead of two, not a rounding-error. Selected as final model for the demo run.
