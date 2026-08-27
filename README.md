# Margin-Based and Kernel Machine Classifiers for Railway Vibration Data

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An SVM-focused classification benchmark for railway infrastructure vibration segments, covering feature engineering, kernel-machine variants, nested cross-validation, and interpretability.

## What it does

For each segment length in the dataset, the pipeline:

1. **Extracts features** — time-domain shape descriptors, entropy and fractal-dimension measures, Hjorth parameters, plus frequency-domain features from FFT, Welch band powers, and STFT spectral flux
2. **Selects features** — SVM-RFE with a 0.90 correlation threshold to drop redundant predictors
3. **Scales robustly** — `RobustScaler` (median/IQR) rather than z-scoring, since vibration features are heavy-tailed
4. **Handles imbalance** — trains with and without SMOTE so the effect of oversampling is measured, not assumed
5. **Tunes** — Optuna TPE Bayesian search
6. **Validates** — nested cross-validation, 5-fold outer with inner tuning, so the reported score is not the one that was optimised
7. **Compares** — Friedman test across models with a Nemenyi post-hoc
8. **Interprets** — SHAP values, support-vector counts, margin analysis, calibration curves, learning curves

## Classifiers

Standard kernel machines from scikit-learn (`SVC`, `NuSVC`, `LinearSVC`) alongside three implemented from scratch in this repository:

| Class | Description |
|---|---|
| `KernelLogisticRegression` | Logistic regression in kernel feature space |
| `LSSVM` | Least-squares SVM — equality constraints, solved as a linear system |
| `RelevanceVectorMachine` | Sparse Bayesian alternative to the SVM |

## Layout

```
railway-svm-benchmark/
├── src/
│   ├── __init__.py
│   └── enhanced_svm_pipeline.py
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone <repository-url>
cd railway-svm-benchmark

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

```bash
python src/enhanced_svm_pipeline.py --data-dir /path/to/segments

# choose which segment lengths to run
python src/enhanced_svm_pipeline.py \
    --data-dir /path/to/segments \
    --segments 1s 3s \
    --sampling-rate 5000 \
    --output-dir results
```

| Option | Default | Meaning |
|---|---|---|
| `--data-dir` | *required* | Directory of per-segment-length subdirectories |
| `--output-dir` | `outputs` | Where figures, tables, and models are written |
| `--segments` | `0.2s 0.4s 0.8s 1s 3s` | Which subdirectories to process |
| `--sampling-rate` | `5000` | Sampling rate of the recordings, in Hz |

## Expected data layout

One subdirectory per segment length, each holding the vibration segments for that length:

```
segments/
├── 0.2s/
├── 0.4s/
├── 0.8s/
├── 1s/
└── 3s/
```

A segment length listed in `--segments` but missing from disk is reported and skipped rather than aborting the run.

**The vibration data is not distributed with this repository.**

## Output

Each run writes to a timestamped directory under `--output-dir`, containing per-segment subdirectories with figures, tables, and serialised models, plus a cross-segment SHAP comparison.

## Design notes

**Nested cross-validation.** Hyperparameters are tuned in an inner loop and scored in an outer one, so the reported figure is not the same number that was optimised. This matters most for kernel machines, where `C` and `gamma` can be tuned into an optimistic single-split result.

**Oversampling is measured, not assumed.** Every configuration is run with and without SMOTE, so its effect on this dataset is a result rather than a premise.

**Robust scaling by default.** Vibration features are heavy-tailed; `RobustScaler` (median/IQR) resists the outliers that would drag a standard z-score.

**Lightweight dependencies.** The pipeline is pure scikit-learn plus Optuna and SHAP, with no deep-learning framework. It installs and starts in seconds.

**Paths are arguments.** `--data-dir`, `--output-dir`, `--segments`, and `--sampling-rate` are all set on the command line, and a missing segment directory is reported and skipped rather than aborting the run.

## Optional dependencies

`scikit-posthocs` provides the Nemenyi post-hoc test. Some of its releases fail to import against current `statsmodels`; the pipeline detects this and falls back automatically, so the run still completes and only the Nemenyi table is affected.

## License

MIT — see [LICENSE](LICENSE).
