# Synthetic-only model card

## Intended use
This artifact demonstrates that the feature-preprocessing and histogram-gradient-boosting inference path can be fitted, serialized, reloaded and used to predict on compatible synthetic records. It is a pipeline engineering check only.

## Prohibited interpretation
This model was **not** trained on ASUSE unit-level microdata. Its metrics are **not** empirical ASUSE results and must not be used in the manuscript's real-data Results section. Do not present it as the project's final real-ASUSE model.

## Data and split
The generator creates 4,010 synthetic records. The synthetic fixture includes eight exact duplicate rows and one conflicting identifier group. After exact-duplicate removal and quarantining the conflicting identifier group, 4,000 records remain. A deterministic group split uses 60% training, 20% validation and 20% synthetic holdout test by PSU. The model search uses training and validation only. The synthetic test PSUs are never scored or predicted.

## Model
A scikit-learn Pipeline with median imputation and missingness indicators for numeric variables, most-frequent imputation and one-hot encoding for categorical variables, followed by HistGradientBoostingRegressor. Hyperparameters are recorded in `synthetic_hgb_demo/synthetic_hgb_demo_metrics.json`.

## Validation results
- HGB weighted RMSE: 1.01235
- Weighted-mean baseline weighted RMSE: 1.02641
- Ridge weighted RMSE on the same synthetic split: 1.00610
- HGB improvement over weighted-mean baseline: 1.37%
- Model reload and 10-row inference check: PASS

The synthetic HGB beats the weighted-mean baseline but does not beat Ridge on this split. This is deliberately reported rather than hidden.

## Inference
Run from a Python environment with pandas, scikit-learn and joblib installed:

```bash
python predict_synthetic_demo.py \
  --input synthetic_hgb_demo/synthetic_demo_input_10rows.csv \
  --output synthetic_hgb_demo/synthetic_demo_predictions_10rows.csv
```

Input must contain the model feature columns. The script checks the model provenance string before inference and labels its outputs as synthetic-only.
