# Heart Disease Prediction Benchmark

A reproducible machine-learning benchmark comparing four classifiers on the Kaggle Playground Series S6E2 heart disease dataset. The implementation includes a shared five-fold validation scheme, leakage checks, calibration analysis, negative controls, and comparison with the reported results in Ennab et al. (2026).

> This project is a research benchmark, not a validated diagnostic tool. It must not be used for clinical decisions.

## Project Overview

The benchmark evaluates:

- L2 logistic regression
- HistGradientBoosting
- CatBoost
- LightGBM

The notebook uses 630,000 labeled training rows and 270,000 test rows, with 13 demographic and clinical predictors. The target is binary: `Presence` (heart disease) and `Absence` (no heart disease).

## Key Results

The canonical run reproduces the published paper's benchmark values within the configured comparison tolerances.

| Model | Pooled OOF AUROC | Average Precision | Brier Score |
|---|---:|---:|---:|
| CatBoost | 0.955441 | 0.948829 | 0.081112 |
| LightGBM | 0.955318 | 0.948676 | 0.081260 |
| HistGradientBoosting | 0.955066 | 0.948311 | 0.081479 |
| Logistic regression (L2) | 0.952874 | 0.945912 | 0.083518 |

Additional included analyses:

- Five-fold and pooled out-of-fold metrics
- Calibration intercepts and slopes
- Train-versus-validation optimism
- Identifier-only and permuted-label negative controls
- Single-predictor AUROC estimates
- Train-versus-test distribution and data-integrity checks

## Project Structure

```text
Heart-Disease/
├── datasets/
│   ├── train.csv
│   └── test.csv
├── outputs/
│   └── canonical/
│       ├── cache/
│       ├── calibration_bins.csv
│       ├── comparison_with_paper.csv
│       ├── data_quality.json
│       ├── fig1_single_predictor_auroc.png
│       ├── fold_assignments.csv
│       ├── fold_metrics.csv
│       ├── negative_controls.json
│       ├── oof_predictions.csv.gz
│       ├── pooled_metrics.csv
│       ├── s1_fig_calibration.png
│       ├── single_predictor_auroc.csv
│       ├── software_versions_and_settings.json
│       └── test_predictions.csv.gz
├── heart_disease_benchmark.ipynb
├── Reproducible_Benchmarking_of_Four_ML_Classifiers_on_a_Synthetic_Heart-Disease_Da.pdf
└── README.md
```

## Dataset

The original data is from Kaggle's Playground Series S6E2 competition:

- https://www.kaggle.com/competitions/playground-series-s6e2

Place `train.csv` and `test.csv` in `datasets/` before running the notebook.

The training data contains:

- 630,000 rows
- 282,454 positive cases
- 347,546 negative cases
- 44.83397% positive prevalence
- 5 continuous predictors
- 8 categorical predictors

## Requirements

- Python 3.10 or newer
- Jupyter Notebook or Google Colab
- NumPy
- Pandas
- SciPy
- Matplotlib
- scikit-learn
- CatBoost
- LightGBM

Install the core dependencies:

```bash
pip install numpy pandas scipy matplotlib scikit-learn catboost lightgbm
```

For the closest reproducible environment, use the versions recorded in `outputs/canonical/software_versions_and_settings.json`.

## Running the Notebook

### Local Jupyter

Set `HD_PROJECT` to the project directory and run Jupyter:

```powershell
$env:HD_PROJECT = (Resolve-Path ".").Path
jupyter notebook heart_disease_benchmark.ipynb
```

### Google Colab

1. Upload or mount this project directory in Google Drive.
2. Set `HD_PROJECT` to its Drive path, for example:

   ```python
   os.environ["HD_PROJECT"] = "/content/drive/MyDrive/Heart-Disease"
   ```

3. Run the notebook from the first cell through the final cell.

The notebook uses `outputs/canonical` for a complete, canonical run. The full run is computationally intensive: the recorded CatBoost runtime was approximately 394.5 minutes.

### Smoke Tests

Fast or stand-in runs write to `outputs/smoke_test` and are not comparable with the paper.

```powershell
$env:HD_PROJECT = (Resolve-Path ".").Path
$env:HD_FAST = "1"
$env:HD_SUBSAMPLE = "10000"
jupyter notebook heart_disease_benchmark.ipynb
```

## Methodology

- One set of five stratified, shuffled folds is reused across every model.
- Continuous variables are standardized only for logistic regression.
- Categorical variables use one-hot encoding for logistic regression and native categorical handling where supported.
- CatBoost and LightGBM use a 10% stratified inner holdout for early stopping and are refitted before outer-fold validation.
- Metrics are computed from pooled out-of-fold predictions and from individual folds.
- Calibration is evaluated after five-fold cross-validated probability estimation.
- Identifier-only, permuted-label, and single-predictor analyses test for leakage and uninformative baselines.

## Output Files

- `pooled_metrics.csv`: Pooled OOF performance and aggregate fold statistics
- `fold_metrics.csv`: Per-fold training and validation metrics
- `fold_assignments.csv`: Shared fold assignment for every training row
- `oof_predictions.csv.gz`: Pooled out-of-fold probabilities
- `test_predictions.csv.gz`: Test-set probabilities
- `data_quality.json`: Missing-data, duplicate, overlap, and distribution checks
- `negative_controls.json`: Identifier-only and permuted-label results
- `single_predictor_auroc.csv`: Univariate predictor rankings
- `comparison_with_paper.csv`: Reproduction checks against published values
- `calibration_bins.csv`: Calibration-bin data
- `software_versions_and_settings.json`: Runtime versions and model settings

## Reference

Ennab, R.M. (2026). PLOS ONE 21(9): e0354304.  
https://doi.org/10.1371/journal.pone.0354304
