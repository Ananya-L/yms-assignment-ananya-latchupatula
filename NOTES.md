# YMS Nifty-50 move prediction

## Model

The submission uses the H33 equal-weight blend of two probability models:

- H10 geometry: regularized logistic regression (C=0.03) on previous-session range, upside/downside geometry, close location and Parkinson volatility.
- H19 spline: logistic regression (C=0.03) with quadratic spline expansion on previous-session range, daily implied volatility, smoothed VIX z-score, market-relative range and implied/realized-volatility features.

Both estimators are fitted on the 2984 training rows with complete `pclose`, `phi`, `plo` and `vix` inputs. At prediction time, all features are calculated from the target date's pre-open information only. The two probabilities are averaged equally.

## Frozen decision threshold

The probability threshold is **0.627507**. It was frozen using the first chronological calibration window only; it is not recalibrated on the holdout or test dates.

On the evaluator-matched chronological holdouts, applying this same frozen threshold to all four H33 holdout windows gave:

- 80 predictions, 59 true positives and 21 false positives
- Precision: **73.75%**
- Recall: **16.08%**
- Assignment score: **0.6235**
- Predictions in all four holdout windows; fold precisions: 67.6%, 100% (one prediction), 76.9%, 78.1%

This was 1,198 core-complete holdout rows, not the hidden test set. Results are validation estimates, not a guarantee of grading performance.

## Data discipline

Training used `data/train_labels.csv` and `data/historical_info/` only. The research and packaging scripts did not read `evaluator/data/`, hidden test labels, or hidden test outcomes. The model uses no same-day session information, and the inference script does not read any future-date information files.
