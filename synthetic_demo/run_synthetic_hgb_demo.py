"""Synthetic-only HGB demonstration. Never use these metrics as ASUSE evidence."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "ASUSE_Synthetic_Validation_Dataset.csv.gz"
OUT = ROOT / "synthetic_hgb_demo"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261129

raw = pd.read_csv(DATA, compression="gzip")
# Declared fixture policy: remove exact repeats, quarantine every conflicting key.
exact_duplicate_rows = raw.loc[raw.duplicated(keep="first")].copy()
no_exact = raw.drop_duplicates(keep="first").copy()
conflicting = []
for key, g in no_exact.groupby("synthetic_record_id", dropna=False):
    if len(g) > 1 and len(g.drop(columns=["synthetic_record_id"]).drop_duplicates()) > 1:
        conflicting.append(key)
conflict_rows = no_exact.loc[no_exact.synthetic_record_id.isin(conflicting)].copy()
clean = no_exact.loc[~no_exact.synthetic_record_id.isin(conflicting)].copy()
assert raw.shape == (4010, 17)
assert int(raw.duplicated().sum()) == 8
assert len(conflicting) == 1 and len(clean) == 4000
# Materialise every synthetic data state: raw, de-duplicated/quarantined clean,
# exact-repeat rows removed, and conflicting-key rows quarantined.
clean.to_csv(ROOT / "ASUSE_Synthetic_Validation_Dataset_CLEANED.csv.gz", index=False, compression="gzip")
exact_duplicate_rows.to_csv(ROOT / "SYNTHETIC_REMOVED_EXACT_DUPLICATES.csv", index=False)
conflict_rows.to_csv(ROOT / "SYNTHETIC_QUARANTINED_CONFLICTS.csv", index=False)

num = ["asinh_assets_owned", "years_operation_214", "hours_per_day_218", "female_worker_share", "part_time_share", "asinh_loans", "uses_computer", "uses_internet", "ict_use_count"]
cat = ["broad_activity", "rural_urban", "region"]
features = num + cat
target = "target_asinh_synthetic"
weight = "weight"
groups = "psu_id"

# Group split: 60/20/20 by PSU, and test PSUs are not used in fitting or selection.
s1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
dev_idx, test_idx = next(s1.split(clean, groups=clean[groups]))
dev, held_test = clean.iloc[dev_idx].copy(), clean.iloc[test_idx].copy()
s2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=43)
train_idx, val_idx = next(s2.split(dev, groups=dev[groups]))
train, val = dev.iloc[train_idx].copy(), dev.iloc[val_idx].copy()
assert not (set(train[groups]) & set(val[groups]))
assert not (set(train[groups]) & set(held_test[groups]))
assert not (set(val[groups]) & set(held_test[groups]))

# Record only the split assignment for auditability; no holdout-test targets or
# predictions are calculated, exported, or used below.
split_rows = pd.concat([
    train[["synthetic_record_id", groups]].assign(split="train"),
    val[["synthetic_record_id", groups]].assign(split="validation"),
    held_test[["synthetic_record_id", groups]].assign(split="synthetic_test_not_used"),
], ignore_index=True)
split_rows.to_csv(OUT / "synthetic_psu_split.csv", index=False)

prep = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median", add_indicator=True), num),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), cat),
], remainder="drop", sparse_threshold=0.0)
# A deliberately small synthetic-only configuration search. The held-out synthetic test
# PSUs are never touched; this is just to confirm that model selection and fitting work.
candidates = []
for leaves in [3, 5, 7, 10, 15]:
    for min_leaf in [50, 100, 150, 200]:
        for iterations in [100, 200, 400]:
            candidate = HistGradientBoostingRegressor(
                learning_rate=0.03, max_iter=iterations, max_leaf_nodes=leaves,
                min_samples_leaf=min_leaf, l2_regularization=10.0,
                early_stopping=False, random_state=SEED,
            )
            candidate_pipe = Pipeline([("preprocess", prep), ("model", candidate)])
            candidate_pipe.fit(train[features], train[target], model__sample_weight=train[weight].to_numpy())
            cand_pred = candidate_pipe.predict(val[features])
            cand_score = float(np.sqrt(np.average((val[target].to_numpy()-cand_pred)**2, weights=val[weight].to_numpy())))
            candidates.append({"weighted_RMSE": cand_score, "max_leaf_nodes": leaves,
                               "min_samples_leaf": min_leaf, "max_iter": iterations, "pipeline": candidate_pipe})

best = min(candidates, key=lambda x: x["weighted_RMSE"])
pipeline = best["pipeline"]
model = pipeline.named_steps["model"]
search_table = pd.DataFrame([{k:v for k,v in item.items() if k != "pipeline"} for item in candidates]).sort_values("weighted_RMSE")
search_table.to_csv(OUT / "synthetic_hgb_search.csv", index=False)

# Validation only: the synthetic holdout test remains completely untouched.
pred = pipeline.predict(val[features])
y = val[target].to_numpy(dtype=float)
w = val[weight].to_numpy(dtype=float)
weighted_mean = np.average(train[target], weights=train[weight])
base_pred = np.full(len(val), weighted_mean)

def weighted_metrics(y, pred, w):
    avg = np.average(y, weights=w)
    return {
        "weighted_RMSE": float(np.sqrt(np.average((y-pred)**2, weights=w))),
        "weighted_MAE": float(np.average(np.abs(y-pred), weights=w)),
        "weighted_R2": float(1 - np.sum(w*(y-pred)**2)/np.sum(w*(y-avg)**2)),
    }

metrics = {
    "provenance": "SYNTHETIC ONLY — not ASUSE data and not a research result",
    "random_seed": SEED,
    "source_shape": list(raw.shape),
    "clean_shape": list(clean.shape),
    "exact_duplicate_rows_removed": int(raw.duplicated().sum()),
    "conflicting_identifier_groups_quarantined": len(conflicting),
    "train_rows": len(train), "validation_rows": len(val), "heldout_test_rows_not_used": len(held_test),
    "train_psus": int(train[groups].nunique()), "validation_psus": int(val[groups].nunique()), "heldout_test_psus_not_used": int(held_test[groups].nunique()),
    "psu_overlap": 0,
    "baseline_validation": weighted_metrics(y, base_pred, w),
    "HGB_validation": weighted_metrics(y, pred, w),
    "HGB_selected_configuration": {"learning_rate": 0.03, "max_leaf_nodes": best["max_leaf_nodes"], "min_samples_leaf": best["min_samples_leaf"], "l2_regularization": 10.0, "max_iter": best["max_iter"], "early_stopping": False},
    "HGB_candidate_count": len(candidates),
    "unweighted_validation_MAE": float(mean_absolute_error(y, pred)),
    "unweighted_validation_RMSE": float(np.sqrt(mean_squared_error(y, pred))),
    "unweighted_validation_R2": float(r2_score(y, pred)),
    "software": {"scikit_learn": sklearn.__version__},
    "test_used": False,
}
metrics["validation_beats_weighted_mean_baseline"] = metrics["HGB_validation"]["weighted_RMSE"] < metrics["baseline_validation"]["weighted_RMSE"]
# Linear reference on exactly the same synthetic train/validation PSU split.
ridge_pre = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), num),
    ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
])
ridge_pipe = Pipeline([("preprocess", ridge_pre), ("model", Ridge(alpha=10.0))])
ridge_pipe.fit(train[features], train[target], model__sample_weight=train[weight].to_numpy())
ridge_pred = ridge_pipe.predict(val[features])
metrics["Ridge_validation_same_split"] = weighted_metrics(y, ridge_pred, w)
metrics["Ridge_is_synthetic_comparator_not_ASUSE_result"] = True
metrics["best_HGB_weighted_RMSE_improvement_vs_baseline_pct"] = 100*(1-metrics["HGB_validation"]["weighted_RMSE"]/metrics["baseline_validation"]["weighted_RMSE"])

pred_out = val[["synthetic_record_id", "psu_id", target, weight]].copy()
pred_out["prediction_asinh_synthetic"] = pred
pred_out["residual_asinh_synthetic"] = pred_out[target] - pred_out["prediction_asinh_synthetic"]
pred_out.to_csv(OUT / "synthetic_validation_predictions.csv", index=False)
# Small, target-free sample for a standalone inference demonstration. These rows
# come only from validation PSUs, not the synthetic holdout test partition.
val[features].head(10).to_csv(OUT / "synthetic_demo_input_10rows.csv", index=False)

# Persist model explicitly labelled as synthetic; never name it a production model.
joblib.dump({"pipeline": pipeline, "features": features, "target": target, "weight": weight,
             "provenance": metrics["provenance"], "training_psus": sorted(train[groups].unique().tolist()),
             "seed": SEED}, OUT / "synthetic_only_hgb_demo.joblib")
(OUT / "synthetic_hgb_demo_metrics.json").write_text(json.dumps(metrics, indent=2))

# Publication-style synthetic QA visuals.
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.hist(clean[target], bins=45)
ax.set(title="Synthetic target distribution (QA fixture only)", xlabel="asinh(synthetic monthly GVA per worker)", ylabel="Count")
fig.tight_layout(); fig.savefig(OUT / "synthetic_target_distribution.png", dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.8, 5.2))
ax.scatter(y, pred, s=12, alpha=.35)
lo, hi = float(min(y.min(), pred.min())), float(max(y.max(), pred.max()))
ax.plot([lo, hi], [lo, hi], linestyle="--")
ax.set(title="Synthetic HGB: validation predictions only", xlabel="Observed synthetic target", ylabel="Predicted synthetic target")
fig.tight_layout(); fig.savefig(OUT / "synthetic_observed_vs_predicted.png", dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 4.4))
resid = y - pred
ax.hist(resid, bins=45)
ax.set(title="Synthetic HGB validation residuals", xlabel="Observed - predicted (synthetic target scale)", ylabel="Count")
fig.tight_layout(); fig.savefig(OUT / "synthetic_residual_distribution.png", dpi=180); plt.close(fig)

# A separate inference demonstration with a few synthetic rows.
loaded = joblib.load(OUT / "synthetic_only_hgb_demo.joblib")
reloaded_pred = loaded["pipeline"].predict(val[features].head(10))
assert np.allclose(reloaded_pred, pred[:10])
metrics["saved_model_reload_inference_check"] = "PASS"
metrics["saved_model_sha256"] = hashlib.sha256((OUT / "synthetic_only_hgb_demo.joblib").read_bytes()).hexdigest()
(OUT / "synthetic_hgb_demo_metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
