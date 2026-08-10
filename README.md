# Weather Forecasting for Bulgaria - Deep Learning Final Project

A deep learning model that forecasts temperature (mean, max, min) and rain probability, 1/3/7 days ahead, for any point in Bulgaria. Part of SoftUni AI/ML course.


## 1. Problem statement

Standard weather forecasts come from a small number of fixed station locations. This project asks: can a single, cheaply-trained deep learning model, fit on a coarse spatial grid, produce a useful multi-day forecast for *any* point in Bulgaria, not just the grid points it trained on? "Useful" is judged honestly against two baselines,persistence (tomorrow looks like today) and climatology (tomorrow looks like the historical seasonal average), not against raw accuracy numbers alone, since apparent skill against persistence is known to be misleading at longer horizons.

## 2. Approach: three phases

The project was deliberately built in three stages, each gating the next:

1. **Proof of concept** (`notebooks/1. poc/PoC-grid-based-forecaster.ipynb`) - a small, cheaply-trained GRU on a coarse Bulgaria grid, benchmarked against the best models from an earlier SoftUni ML course project (Ridge / RandomForest / HistGradientBoosting on ~76 hand-engineered features). The PoC's conclusion found enough reasoning over the ML baseline to justify committing to the full DL build.
2. **Full model** (`notebooks/2. full-grid-forecaster.ipynb`) - the real, full-history (2016-2026), full-grid (78 cells) model, with a proper train/validation/test split, an ablation study, a full statistical evaluation suite, and two recorded follow-up experiments.
3. **Point-forecast demo** (`notebooks/3. point-forecast-demo.ipynb`) - takes the final trained checkpoint and turns it into a usable "pick any place in Bulgaria" tool: live data fetch from the Open-Meteo API, snap-to-nearest-grid-cell inference, and a plotted forecast.

## 3. Data

- **Source:** Open-Meteo's Historical Forecast API (ERA5 reanalysis blended with ECMWF operational data for the most recent days), queried for a bounding box over Bulgaria.
- **Coverage:** 2016-01-01 through 2026-06-30, pulled in quarterly CSV files, plus a live fetch of the most recent `WINDOW` days at inference time in the demo notebook (so the demo is never limited by how recently the archived CSVs were last pulled).
- **Grid:** 78 cells at 0.5-degree resolution covering Bulgaria.
- **Files:**
  - `data/raw/grid_<start>_<end>.csv` - the quarterly grid pulls (41 files, ~32 MB total).
  - `data/bg_cities_coordinates.csv` - 284 Bulgarian towns/cities with coordinates, used by the demo notebook's place-name picker.

## 4. Repository layout

```
AI-ML26-C04-weather-forecasting-dl/
├── README.md                  
├── data/
│   ├── bg_cities_coordinates.csv
│   └── raw/                   
├── notebooks/
│   ├── 1. poc/
│   │   └── PoC-grid-based-forecaster.ipynb
│   ├── 2. full-grid-forecaster.ipynb
│   └── 3. point-forecast-demo.ipynb
├── models/
│   ├── registry.md            
│   ├── poc/best_model.pt
│   └── checkpoints/          
├── dvclive/                   
├── dvc.yaml                   
└── .dvc/                      
```

## 5. Model summary

The final architecture (`GridForecaster` / its extended form `GridForecasterMinMax`) is a GRU sequence encoder with multiple prediction heads:

| Setting | Value |
|---|---|
| Encoder | 2-layer GRU, hidden size 32, dropout 0.1 |
| Input window | 21 days of history |
| Forecast horizons | +1, +3, +7 days |
| Inputs | 15 continuous daily features per cell (own-cell weather + `doy_sin`/`doy_cos`), a WMO-family weather-code embedding, 5 Moore-neighbor spatial-average features, 3 static per-cell features (lat, lon, coastal/sea-artifact flag) |
| Outputs | temperature mean (Gaussian NLL: predicted mean + log-variance), rain probability (BCE), temperature max and min (Gaussian NLL, added in v11) |
| Loss balancing | learned homoscedastic multi-task uncertainty weighting (Kendall & Gal, 2018) - replaced an earlier fixed rain-loss weight that was starving the rain head of gradient signal |
| Optimizer | AdamW, lr 1e-4, weight decay 1e-3, grad clip norm 1.0, `ReduceLROnPlateau` (factor 0.1, patience 3), early stopping (patience 8) |
| Split | train 2016-2022, validation 2023, test 2024-2025 (2026 partial year held out as a qualitative-only check, never used for model selection) |
| Seed | 42 |

**Final promoted model: `v11`** (`gru32_win21_neighbors_minmax_2026-08-08_v11.pt`), which adds
the max/min temperature heads on top of `v9`'s established architecture and data pipeline (`v9` is also kept in `models/registry.md` as the mean/rain-only reference). See `models/registry.md` for the exact promotion record.

Headline test-set numbers full detail - CRPS, Murphy decomposition, PIT calibration, Brier decomposition, anomaly correlation can be found in `2. full-grid-forecaster`:

| Horizon | Temp. mean MAE (C) | Skill vs. climatology (mean) | Skill vs. climatology (max / min) |
|---|---|---|---|
| +1 day | 1.32 | 0.74 | 0.62 / 0.72 |
| +3 days | 2.26 | 0.26 | 0.19 / 0.25 |
| +7 days | 2.63 | 0.03 | 0.03 / ~0.00 |

## 6. Honest caveats

- **Skill collapses by +7 days.** MAE/RMSE alone make the model look like it keeps improving relative to a persistence baseline at longer horizons - that's an artifact of persistence itself getting weaker with lead time, not the model getting better (Wilks, *Statistical Methods in the Atmospheric Sciences*, Ch. 7.1.4). Judged against climatology instead, skill drops from ~74% at +1 day to ~3% at +7 days: by a week out, the model is barely better than "expect the seasonal average." Treat +7d numbers as the edge of this model's useful range, not a like-for-like third data point next to +1d/+3d.
- **"Any point" means snap-to-nearest-grid-cell**, not continuous-coordinate inference. The model only knows its 78 trained 0.5-degree cells; a requested point is matched to the nearest one (typically within ~35-40 km) and forecast exactly as that cell. The demo notebook reports the snap distance with every forecast.
- **Two architecture variants were tried and rejected/accepted on evidence, not intuition:**
  attention pooling (`v10`) was tested as the cheapest lever for the +7d weakness and made it worse (predictions shrank further toward climatology without improving anomaly correlation); it was rejected and `v9` kept as the base. Adding max/min heads (`v11`) cost a small,
  consistent rain-AUC regression (~1-1.5% relative, across every horizon) in exchange for two new, genuinely useful outputs - accepted, and it is the model the demo notebook uses.
- All temperature figures the demo notebook prints are **daily means**, not instantaneous readings, and a `+1d` forecast lands on *today* (the input window ends at the most recent complete day) - both are called out explicitly in the demo notebook after real user confusion during testing.

## 7. How to run / reproduce locally

This project was built and trained on **Google Colab with the repo synced via Google Drive** - that is the only environment the training notebooks have actually been executed in end to end.
A fully local run is possible but requires the substitution described in Option B below and has only been partially verified locally (data pipeline and live-API calls, not the actual model forward pass).

### Download raw data and city coordinates table: https://drive.google.com/drive/folders/1evqpiNOv73tdqXeTlVnEBVC-ZnVPCGAb?usp=sharing

### Option A - Google Colab (recommended, matches how this project was built)

1. Sync or upload this repo into your own Google Drive.
2. Open the target notebook in Colab.
3. Run the first setup cell - it calls `drive.mount('/content/drive')` and then
   `os.chdir(...)` into the repo root. **Edit the hardcoded Drive path in that `os.chdir` call** to match wherever you placed the repo in your own Drive.
4. `notebooks/2. full-grid-forecaster.ipynb` also has a `!pip install -q dvclive` cell near the top - no other notebook needs a pip install.
5. Run all cells top to bottom. Every notebook is written to execute sequentially; later sections depend on earlier ones having run.
6. A GPU runtime (`Runtime > Change runtime type > T4 GPU`) is optional. The recorded `v9`/`v11` runs in `models/registry.md` were themselves trained on CPU, so GPU is a speed-up, not a requirement.

### Option B - Local Python environment

1. Clone the repo and `cd` into it.
2. Create a virtual environment (Python 3.10+ recommended, matching Colab's runtime) and install the packages every notebook actually imports:

   ```bash
   pip install torch pandas numpy scikit-learn statsmodels matplotlib seaborn scipy requests dvclive pyyaml
   ```

3. Every notebook's first code cell is Colab-specific (`from google.colab import drive;
   drive.mount(...)` then `os.chdir('/content/drive/...')`) and will fail locally. Replace it
   with:

   ```python
   import os
   os.chdir('/path/to/your/local/clone/of/AI-ML26-C04-weather-forecasting-dl')
   ```

4. Get the data - `data` is required by both `1. poc` and `2. full-grid-forecaster`, make sure the downloaded raw data and city table are pasted in this folder as downloaded. Run the notebook cells top to bottom, same order as Option A.

`3. point-forecast-demo.ipynb` is the lightest option to try locally first - it doesn't train anything, just loads the `v11` checkpoint and calls the live API - but note that even its model-loading step has not yet been executed outside Colab in this project.

## 8. Testing and evaluation methodology

There is no separate unit-test suite; "testing" here means the statistical methodology used to validate the model:

- A strict chronological split (train 2016-2022 / validation 2023 / test 2024-2025), with a partial 2026 slice held out purely as a qualitative sanity check, never used for model selection.
- Every result is compared against two baselines, persistence and seasonal climatology, not reported as raw accuracy in isolation.
- Full evaluation suite (`2. full-grid-forecaster.ipynb`): CRPS and MSE skill scores, PIT histograms for calibration, Brier score decomposition (reliability/resolution) for the rain head, Heidke/Peirce skill scores, and anomaly correlation.
- Two follow-up experiments (attention pooling, min/max heads) were each trained, evaluated against the same test set and metrics as the base model, and accepted or rejected on that evidence.
- Phase 1 (PoC) result is itself a comparison against a prior, independently-built ML project  on the same forecasting problem (Section 14/20 in the PoC and full-model notebooks).

## 9. References

- Wilks, D. S. - *Statistical Methods in the Atmospheric Sciences* (used for skill-score definitions, climatology baselines, CRPS, Brier score decomposition, and PIT calibration methodology).
- Kendall, A. & Gal, Y. (2018) - *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics* (the learned homoscedastic task-weighting scheme used to balance the temperature and rain losses).
- The prior SoftUni ML course project on the same forecasting problem, used as the baseline the PoC and full model are benchmarked against (Ridge / RandomForest / HistGradientBoosting on ~76 hand-engineered features).