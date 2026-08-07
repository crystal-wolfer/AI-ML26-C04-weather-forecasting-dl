# Model registry

## Temperature + rain, +1/+3/+7 day horizons

| Field | Value |
|---|---|
| Run name | `gru32_win21_neighbors_2026-08-06_v9` |
| Checkpoint | `models/checkpoints/gru32_win21_neighbors_2026-08-06_v9.pt` (DVC-tracked) |
| Test temperature error (MAE, C) | 1 day: 1.32, 3 days: 2.26, 7 days: 2.63 |
| Date promoted | 2026-08-07 |
| Reason | First real model from this project's full data; clearly better than the earlier prototype for 1-3 day forecasts. Main known weakness: accuracy fades to roughly seasonal-average level by 7 days out. |
