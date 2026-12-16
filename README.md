# A Comparative Study of Machine Learning Models for Hourly Prediction of Air Temperature and Relative Humidity

Code and data for the paper *"A Comparative Study of Machine Learning Models for Hourly Prediction of Air Temperature and Relative Humidity"* (Jiaqi Dong, Macau Polytechnic University), published at the **2026 8th Asia Conference on Machine Learning and Computing (ACMLC)**, DOI: [10.1109/ACMLC70381.2026.11700508](https://doi.org/10.1109/ACMLC70381.2026.11700508).

This repository benchmarks seven machine learning models — SVR, MLP, Random Forest (RF), Decision Tree (DT), XGBoost, LSTM and CNN-LSTM — for the joint hourly prediction of air temperature and relative humidity in Chongqing, China, a mountain-valley city with complex microclimates.

---

## Repository contents

```
.
├── XGBoost.ipynb                            # eXtreme Gradient Boosting (best overall)
├── PredictSVR.ipynb                         # Support Vector Regression
├── PredictMLP.ipynb                         # Multi-Layer Perceptron
├── PredictRF.ipynb                          # Random Forest
├── PredictDT.ipynb                          # Decision Tree
├── LSTM.ipynb                               # Long Short-Term Memory network
├── CNN-LSTM.ipynb                           # CNN-LSTM hybrid
└── Chongqing 2024-09-09 to 2026-1-13.csv    # hourly meteorological observations
```

Each notebook is self-contained: it loads the CSV, builds features, tunes and trains one model, and reports test metrics for both targets. Every notebook expects the data file to sit in the same directory as the `.ipynb`.

## Dataset

Hourly meteorological observations for **Chongqing, 2024-09-09 → 2026-01-13**, obtained from the public [Visual Crossing](https://www.visualcrossing.com) weather API (11,808 hourly records, one complete seasonal cycle).

Key fields used in the study:

| Column | Role |
| --- | --- |
| `datetime` | hourly timestamp |
| `temp` | air temperature (°C) — **target** |
| `humidity` | relative humidity (%) — **target** |
| `precip` | precipitation |
| `windspeed` | wind speed |
| `sealevelpressure` | sea-level pressure |
| `cloudcover` | cloud cover |
| `solarradiation` | solar radiation |

The CSV is the full Visual Crossing export and contains additional fields (`feelslike`, `dew`, `visibility`, `uvindex`, `conditions`, …) that are not used as model inputs.

## Method summary

1. **Preprocessing** — parse `datetime`, sort chronologically, fill missing values with forward-then-backward filling, and drop rows left incomplete by feature construction.
2. **Feature engineering** — for each target, lag features at 2/3/6/12/24 hours and rolling mean/standard deviation over 3/6/12/24-hour windows; the five auxiliary variables above are kept as exogenous covariates.
3. **Multi-output strategies** — `MultiOutputRegressor` for SVR and XGBoost; native dual-target regression for DT, RF and MLP; a two-neuron output layer for LSTM and CNN-LSTM.
4. **Tuning** — `GridSearchCV` with `TimeSeriesSplit(k = 5)`; the averaged RMSE of the two targets is used for model selection.
5. **Evaluation** — chronological 80/20 split; MAE, RMSE, R² and MAPE are reported per target and averaged across both targets.

The deep models are implemented in **PyTorch** (`torch.nn.LSTM`, `torch.nn.Conv1d`). The paper's implementation section describes them as TensorFlow/Keras, but the notebooks in this repository are the PyTorch versions that were actually run, so install `torch` rather than `tensorflow` to execute them.

## Results reported in the paper

### Temperature prediction (Table I)

| Model | Test MAE (°C) | Test RMSE (°C) | Test R² | Test MAPE |
| --- | --- | --- | --- | --- |
| **XGBoost** | **0.302** | **0.393** | **0.995** | **2.884 %** |
| SVR | 0.307 | 0.415 | 0.994 | 3.002 % |
| MLP | 0.390 | 0.512 | 0.991 | 3.615 % |
| RF | 0.630 | 0.877 | 0.974 | 5.852 % |
| LSTM | 1.520 | 1.909 | 0.877 | 17.060 % |
| DT | 1.700 | 2.222 | 0.834 | 15.396 % |
| CNN-LSTM | 3.230 | 3.752 | 0.526 | 32.403 % |

### Humidity prediction (Table II)

| Model | Test MAE (%) | Test RMSE (%) | Test R² | Test MAPE |
| --- | --- | --- | --- | --- |
| **XGBoost** | **1.271** | **2.116** | **0.984** | **1.675 %** |
| MLP | 1.533 | 2.303 | 0.981 | 1.930 % |
| SVR | 1.564 | 2.378 | 0.979 | 1.971 % |
| RF | 1.733 | 2.721 | 0.973 | 2.237 % |
| LSTM | 2.580 | 3.063 | 0.966 | 3.000 % |
| CNN-LSTM | 3.327 | 4.180 | 0.936 | 4.027 % |
| DT | 4.473 | 5.826 | 0.875 | 5.480 % |

### Average across both targets (Table III)

Lower MAE/RMSE/MAPE and higher R² are better.

| Model | Test MAE | Test RMSE | Test R² | Test MAPE |
| --- | --- | --- | --- | --- |
| **XGBoost** | **0.787** | **1.254** | **0.989** | **2.280 %** |
| SVR | 0.936 | 1.397 | 0.987 | 2.487 % |
| MLP | 0.962 | 1.407 | 0.986 | 2.773 % |
| RF | 1.182 | 1.799 | 0.973 | 4.044 % |
| LSTM | 2.050 | 2.486 | 0.921 | 10.030 % |
| DT | 3.086 | 4.024 | 0.854 | 10.438 % |
| CNN-LSTM | 3.278 | 3.966 | 0.731 | 18.215 % |

XGBoost ranks first on every averaged metric; SVR and MLP are close behind; CNN-LSTM is the weakest model under the current data scale and configuration.

## Getting started

```bash
git clone https://github.com/Jasmine-377/AComparativeStudyofMachineLearningModelsforHourlyPredictionofAirTemperatureandRelativeHumidity.git
cd AComparativeStudyofMachineLearningModelsforHourlyPredictionofAirTemperatureandRelativeHumidity

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter torch
```

Open a notebook with Jupyter and run all cells:

```bash
jupyter lab
```

No separate `requirements.txt` is provided; the packages above cover every notebook in the repository. A CPU-only build of PyTorch is sufficient.

> If `GridSearchCV` fails with a `PermissionError` / `[WinError 5]` on Windows (common in locked-down environments where joblib cannot spawn worker processes), set `n_jobs = 1` in the `GridSearchCV` call of the relevant notebook. The notebooks use `n_jobs = -1` to parallelise across all cores.

## Implementation notes

The notebooks are preserved as they were run for the paper. A few details are useful to know before re-running or extending them:

1. **Import typo in `LSTM.ipynb`.** The first import line reads `mean_absol ute_error` (a stray space). Replace it with `mean_absolute_error` before running; the file is left untouched to keep the archived code identical to what produced the published numbers.
2. **Rolling features include the current hour.** The notebooks compute `df[col].rolling(window=window, min_periods=1).mean()` / `.std()` without shifting the series first, so the window ending at *t* contains the value at *t*. Combined with lag features this makes the inputs partly contemporaneous with the target; results should be read with this in mind when comparing against a true operational forecast, where the value at *t* is not yet available. Shifting the rolling series by one hour gives a stricter forecasting setup.
3. **Deep-model validation split.** In `LSTM.ipynb` and `CNN-LSTM.ipynb`, the final model is trained with `train_model(final_model, train_loader, test_loader, …)`, i.e. the test loader is passed as the validation loader and drives `ReduceLROnPlateau` / early stopping. The cross-validation folds use their own validation fold; only the final fit sees the test block.
4. **Deep-model input shapes.** `LSTM.ipynb` sets `time_steps = 1`, so the recurrent layer receives a single step and effectively acts as a feed-forward network over the flat feature vector. `CNN-LSTM.ipynb` sets `time_steps = len(lag_cols) // 2` and reshapes the flat lag/rolling columns into `(samples, time_steps, 2)`; the exogenous variables are repeated identically at every step. These choices reflect the submitted configuration and may partly explain the gap between the deep models and the tree/kernel models.
5. **Hyperparameter grids.** The search spaces in the notebooks are the ones that were actually used. They are narrower than the ranges listed in the paper's methodology section for some models — for example SVR does not search `epsilon`, and RF tunes `n_estimators`, `max_depth`, `min_samples_split` and `min_samples_leaf` rather than `max_features` / `bootstrap`. The XGBoost grid matches the paper.
6. **Outlier screening.** The paper describes removing physically implausible values before modelling; the notebooks apply forward/backward filling followed by `dropna()` and do not include an explicit outlier filter.
7. **Clean-up leftovers.** `PredictDT.ipynb`, `PredictMLP.ipynb` and `PredictRF.ipynb` contain unused imports and section headers copied from other model notebooks (e.g. an SVR section inside the MLP notebook). They do not affect the results.
8. **Deep-model reproducibility.** LSTM and CNN-LSTM results depend on library version, device and random seed, and the paper reports a single run; expect small drift across machines.

## Citation

```bibtex
@inproceedings{dong2026comparative,
  title     = {A Comparative Study of Machine Learning Models for Hourly Prediction of Air Temperature and Relative Humidity},
  author    = {Dong, Jiaqi},
  booktitle = {2026 8th Asia Conference on Machine Learning and Computing (ACMLC)},
  year      = {2026},
  doi       = {10.1109/ACMLC70381.2026.11700508}
}
```

## Data source and license

The observations are derived from the publicly available [Visual Crossing Weather API](https://www.visualcrossing.com); please respect their terms of use when redistributing the CSV. Code in this repository is released for academic and educational use — contact the author before commercial reuse.

## Contact

Jiaqi Dong — Macau Polytechnic University — p2320691@mpu.edu.mo
