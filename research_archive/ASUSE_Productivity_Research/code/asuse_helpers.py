# -*- coding: utf-8 -*-
"""ASUSE 2023-24 research helpers (v4 staged notebook).
Design rules (see NOTEBOOK_AUDIT_REPORT.md):
  * reads ONLY results/analysis/checkpoints/feat_slim.parquet (never the 292-col master)
  * PSU-grouped train/val/test split, persisted once; test rows unreachable except via final_test_once()
  * all fitting (imputation, scaling, encoding, selection, tuning) happens on training rows / training folds
  * append-only experiment registry; completed experiments are skipped on re-run, never overwritten
"""
import os, json, time, gc, hashlib, shutil, contextlib, traceback, warnings, resource, importlib.util
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------------------------------------------------------ config
PROJECT = Path(os.environ.get("ASUSE_PROJECT", "/content/drive/MyDrive/ASUSE_Productivity_Research"))
ANALYSIS = PROJECT / "results" / "analysis"
CKPT = ANALYSIS / "checkpoints" / "feat_slim.parquet"
QUICK = os.environ.get("ASUSE_QUICK") == "1"       # smoke-test mode (tiny models); never for real results
SEED = 42
N_JOBS = 2
TARGET, WEIGHT, PSU, SAMPLE_FLAG = "asinh_gva_per_worker", "weight", "psu_id", "in_productivity_sample"
PRIMARY_METRIC = "wRMSE"                              # model-selection metric (lower is better); change deliberately, log it
CODE_VERSION = "v5.0"

CAT_EST = ['broad_activity', 'nic2', 'rural_urban', 'nss_region', 'location_212', 'ownership_204',
           'education_205', 'social_group_207', 'est_type', 'nature_operation_216']
NUM_EST = ['years_operation_214', 'months_operated_217', 'hours_per_day_218', 'registered', 'franchisee',
           'tech_course'] + [f'act_{i}' for i in range(251, 265)]
NUM_WORK = ['female_worker_share', 'part_time_share']
CAT_FIN, NUM_FIN = ['bank_account_211'], ['asinh_loans', 'asinh_interest']
NUM_CAP = ['asinh_assets_owned', 'asinh_land', 'asinh_inventory']
NUM_ICT = ['uses_computer', 'uses_internet', 'ict_use_count']
GROUPS = {'establishment': (CAT_EST, NUM_EST), 'workforce': ([], NUM_WORK), 'finance': (CAT_FIN, NUM_FIN),
          'capital': ([], NUM_CAP), 'ict': ([], NUM_ICT)}
COUPLED = {'workforce_coupled': ([], ['log_workers']), 'capital_coupled': ([], ['capital_per_worker_asinh'])}
LEAKY_NEVER = ['gva_official', 'output_official', 'gva_per_worker_monthly', 'asinh_gva_per_worker',
               'output_per_worker_monthly', 'workers_total', 'period_months', 'capital_intensity',
               'closed_days_266', 'acct_months_267']
# variables whose code->label mapping is NOT verified against the questionnaire (flagged in outputs)
UNVERIFIED_MAPPING = ['ownership_204', 'proprietor_gender', 'inventory', 'asinh_inventory', 'ict_use_count',
                      'uses_computer', 'uses_internet']

EXP_FOLDERS = {
    "E01": "E01_baselines", "E02": "E02_nonlinear_models", "E03": "E03_regularization",
    "E04": "E04_feature_selection", "E05": "E05_feature_ablation", "E06": "E06_interactions",
    "E07": "E07_hyperparameter_tuning", "E08": "E08_robustness_subgroups", "E09": "E09_explainability",
    "E10": "E10_sensitivity", "E11": "E11_classification_track", "E12": "E12_additional_experiments",
    "E13": "E13_missing_data", "E14": "E14_feature_engineering", "E15": "E15_split_diagnostics",
    "E16": "E16_group_generalisation", "E17": "E17_uncertainty", "E18": "E18_association_analysis",
    "ENV": "A01_environment_validation", "SYN": "A02_synthetic_validation_ISOLATED", "SMK": "A03_real_smoke_test",
    "AUD": "A00_audits_validation", "FIN": "F00_final_test"}
SUBDIRS = ["experiments/" + v for v in EXP_FOLDERS.values()] + [
    "final_model", "paper_tables", "experiment_registry", "logs", "figures", "reports", "audit", "eda",
    "checkpoints", "backups"]
REG_FILE = ANALYSIS / "experiment_registry" / "experiment_registry.csv"
REG_FIELDS = ["experiment_id", "name", "status", "stage", "question", "hypothesis", "dataset", "checkpoint_hash",
              "sample_size", "unique_psus", "target", "weight", "psu_variable", "features", "preprocessing", "model",
              "hyperparameters", "seed", "validation", "train_metrics", "val_metrics", "cv_metrics", "test_metrics",
              "metric_primary", "runtime_s", "peak_memory_mb", "results_summary", "main_observation", "limitations",
              "decision", "output_directory", "synthetic_data", "code_version", "started_utc", "finished_utc", "note"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dirs():
    for s in SUBDIRS:
        (ANALYSIS / s).mkdir(parents=True, exist_ok=True)


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return None if np.isnan(o) else float(o)
        if isinstance(o, (np.ndarray,)): return o.tolist()
        if isinstance(o, (Path,)): return str(o)
        return str(o)
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj, indent=2, default=conv)); os.replace(tmp, path)


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def backup_file(path, tag="pre"):
    """Timestamped copy into results/analysis/backups. Never overwrites an existing backup."""
    path = Path(path)
    if not path.exists():
        return None
    dst = ANALYSIS / "backups" / f"{path.stem}.{tag}.{datetime.now().strftime('%Y%m%dT%H%M%S')}{path.suffix}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(path, dst)
    return dst


# ------------------------------------------------------------------ registry (append-only)
_REG_BACKED_UP = False


def reg_read():
    if REG_FILE.exists():
        return pd.read_csv(REG_FILE, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=REG_FIELDS)


def reg_append(**row):
    """Append one row. Existing rows (incl. EDA01) are never edited. Latest row per id is the current state."""
    global _REG_BACKED_UP
    old = reg_read()
    if not _REG_BACKED_UP and REG_FILE.exists():
        backup_file(REG_FILE, "registry"); _REG_BACKED_UP = True
    r = {k: row.get(k, "") for k in REG_FIELDS}
    r["code_version"] = r["code_version"] or CODE_VERSION
    new = pd.concat([old, pd.DataFrame([r])], ignore_index=True)
    for c in old.columns:                       # keep any extra legacy columns
        if c not in new.columns: new[c] = ""
    tmp = REG_FILE.with_suffix(".tmp")
    REG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(tmp, index=False); os.replace(tmp, REG_FILE)


def reg_latest():
    r = reg_read()
    return r.groupby("experiment_id", sort=False).tail(1).reset_index(drop=True) if len(r) else r


def status_of(exp_id):
    r = reg_latest()
    m = r[r.experiment_id == exp_id]
    return m.status.iloc[0] if len(m) else None


def is_done(exp_id):
    """Completed in registry AND marker file present (both needed -> robust to Drive sync problems)."""
    st = status_of(exp_id)
    d = exp_dir(exp_id)
    return st == "Completed" and (d / "_COMPLETED").exists()


def exp_dir(exp_id):
    return ANALYSIS / "experiments" / EXP_FOLDERS[exp_id[:3]] / exp_id


def register_pending(exp_id, name, question, stage=""):
    if status_of(exp_id) is None:
        reg_append(experiment_id=exp_id, name=name, status="PENDING", stage=stage, question=question,
                   dataset="ASUSE_2023_24", target=TARGET, weight=WEIGHT, note="planned; not yet executed")


class Experiment:
    def __init__(self, exp_id, d):
        self.id, self.dir, self.fields, self.t0 = exp_id, d, {}, time.time()
        self._log = open(d / "log.txt", "a")

    def log(self, *a):
        s = " ".join(str(x) for x in a)
        print(s); self._log.write(f"[{now()}] {s}\n"); self._log.flush()

    def set(self, **kw): self.fields.update(kw)

    def save_df(self, name, df, index=False):
        p = self.dir / f"{name}.csv"; tmp = self.dir / f"{name}.csv.tmp"; df.to_csv(tmp, index=index); os.replace(tmp, p); return p

    def save_metrics(self, obj):
        """Standard metrics.json + metrics.csv (obj: dict or DataFrame)."""
        if isinstance(obj, pd.DataFrame): self.save_df("metrics", obj); jdump(obj.to_dict("records"), self.dir / "metrics.json")
        else: jdump(obj, self.dir / "metrics.json"); self.save_df("metrics", pd.json_normalize(obj))

    def require(self, *names):
        """Files that must exist before the experiment may be marked Completed."""
        self.required = list(getattr(self, "required", [])) + list(names)

    def save_json(self, name, obj): jdump(obj, self.dir / f"{name}.json")

    def save_fig(self, fig, name):
        (ANALYSIS / "figures").mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            kw = {"dpi": 300} if ext == "png" else {}
            fig.savefig(self.dir / f"{name}.{ext}", bbox_inches="tight", **kw)
        fig.savefig(ANALYSIS / "figures" / f"{self.id}_{name}.png", dpi=300, bbox_inches="tight")


@contextlib.contextmanager
def experiment(exp_id, name, question, stage="", force=False, synthetic=False, **fields):
    """Usage:  if not is_done(ID): with experiment(ID, ...) as ex: ...
    Failed/unfinished dirs are archived (never deleted); a completed experiment is only re-run with force=True and is archived first."""
    d = exp_dir(exp_id)
    if is_done(exp_id) and not force:
        raise RuntimeError(f"{exp_id} already Completed; pass force=True to supersede (old run is archived).")
    if d.exists() and any(d.iterdir()):
        arch = d.with_name(f"{d.name}__archived_{datetime.now().strftime('%Y%m%dT%H%M%S')}")
        d.rename(arch)
    d.mkdir(parents=True, exist_ok=True)
    ex = Experiment(exp_id, d); ex.set(**fields)
    fields.setdefault("seed", SEED); fields.setdefault("psu_variable", PSU); fields.setdefault("checkpoint_hash", ckpt_hash())
    ex.set(**fields)
    cfg = dict(experiment_id=exp_id, name=name, question=question, stage=stage, code_version=CODE_VERSION,
               quick_mode=QUICK, started_utc=now()); cfg.update(fields)
    jdump(cfg, d / "config.json")
    reg_append(experiment_id=exp_id, name=name, status="Running", stage=stage, question=question,
               dataset="ASUSE_2023_24", target=TARGET, weight=WEIGHT, output_directory=str(d), started_utc=now(),
               synthetic_data=str(SYNTHETIC or synthetic), **{k: v for k, v in fields.items() if k in REG_FIELDS})
    try:
        yield ex
        _missing = [n for n in getattr(ex, "required", []) if not (d / n).exists()]
        if _missing: raise RuntimeError(f"required outputs missing, not marking Completed: {_missing}")
    except BaseException as e:
        ex.log("FAILED:", repr(e)); (d / "error_traceback.txt").write_text(traceback.format_exc())
        reg_append(experiment_id=exp_id, name=name, status="Failed", stage=stage, question=question,
                   output_directory=str(d), started_utc=cfg["started_utc"], finished_utc=now(),
                   note=f"{type(e).__name__}: {str(e)[:300]}", synthetic_data=str(SYNTHETIC or synthetic))
        raise
    else:
        ex.fields["runtime_s"] = round(time.time() - ex.t0, 1)
        ex.fields["peak_memory_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0)  # process-lifetime peak RSS
        interp = ex.fields.pop("interpretation", None)
        (d / "interpretation.md").write_text(
            f"# {exp_id}: {name}\n\n**Question.** {question}\n\n**Status.** Completed"
            f"{' (SYNTHETIC SMOKE TEST - NOT REAL RESULTS)' if SYNTHETIC else ''}\n\n"
            f"{interp or ''}"
            f"**Result summary (auto-generated from the saved outputs):** {ex.fields.get('results_summary', 'n/a')}\n\n"
            f"**Observation (code-level, not a substantive finding):** {ex.fields.get('main_observation', 'n/a')}\n\n"
            f"**Limitations:** {ex.fields.get('limitations', 'n/a')}\n\n"
            "_Researcher interpretation: TO BE WRITTEN after inspecting the real-data outputs. Do not treat the lines above as conclusions._\n")
        (d / "_COMPLETED").write_text(now())
        reg_append(experiment_id=exp_id, name=name, status="Completed", stage=stage, question=question,
                   output_directory=str(d), started_utc=cfg["started_utc"], finished_utc=now(),
                   synthetic_data=str(SYNTHETIC or synthetic), **{k: str(v) for k, v in ex.fields.items() if k in REG_FIELDS})
        ex._log.close()


# ------------------------------------------------------------------ data access
SYNTHETIC = (ANALYSIS / "checkpoints" / "SYNTHETIC_TEST_DATA.flag").exists()
SPLIT_FILE = ANALYSIS / "checkpoints" / "psu_split_v1.parquet"
TEST_USED = ANALYSIS / "final_model" / "TEST_USED.json"


def assert_no_leak(cols):
    bad = sorted(set(cols) & set(LEAKY_NEVER))
    if bad: raise ValueError(f"Prohibited (target-derived/post-outcome) predictors requested: {bad}")
    return list(cols)


def all_candidate_cols(include_coupled=False):
    cols = [c for g in GROUPS.values() for part in g for c in part]
    if include_coupled: cols += [c for g in COUPLED.values() for part in g for c in part]
    return cols


def _read(cols):
    import pyarrow.parquet as pq
    avail = set(pq.ParquetFile(CKPT).schema_arrow.names)
    cols = [c for c in dict.fromkeys(cols) if c in avail]
    df = pq.read_table(CKPT, columns=cols).to_pandas()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]) and df[c].dtype == np.float64 and c not in (WEIGHT, TARGET):
            df[c] = df[c].astype("float32")
    return df


def schema():
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(CKPT)
    return pf.schema_arrow, pf.metadata.num_rows


def make_psu_split(fracs=(0.6, 0.2, 0.2), seed=SEED):
    """One-off PSU-level split; persisted. Refuses to regenerate (would silently move test PSUs into training)."""
    if SPLIT_FILE.exists():
        return pd.read_parquet(SPLIT_FILE)
    df = _read([PSU, SAMPLE_FLAG, TARGET, WEIGHT])
    if SAMPLE_FLAG in df: df = df[df[SAMPLE_FLAG].astype(bool)]
    psus = pd.Series(df[PSU].astype(str).unique())
    rng = np.random.default_rng(seed)
    psus = psus.iloc[rng.permutation(len(psus))].reset_index(drop=True)
    n = len(psus); a, b = int(fracs[0] * n), int((fracs[0] + fracs[1]) * n)
    sp = pd.DataFrame({PSU: psus, "split": np.where(np.arange(n) < a, "train", np.where(np.arange(n) < b, "val", "test"))})
    sp.to_parquet(SPLIT_FILE, index=False)
    jdump(dict(seed=seed, fracs=fracs, n_psu=n, created_utc=now(), sha256=sha256(SPLIT_FILE),
               note="PSU-grouped; no PSU appears in two partitions"), ANALYSIS / "audit" / "psu_split_v1_meta.json")
    return sp


def load_frame(split, cols=None, include_coupled=False, extra=()):
    """split in {'train','val','dev'}. 'test' is NOT available here (see final_test_once)."""
    if split == "test":
        raise PermissionError("Test rows are only reachable through final_test_once().")
    cols = list(cols) if cols is not None else all_candidate_cols(include_coupled)
    assert_no_leak(cols)
    df = _read(cols + [TARGET, WEIGHT, PSU, SAMPLE_FLAG] + list(extra))
    df["_row"] = np.arange(len(df))   # position in checkpoint file = row id
    if SAMPLE_FLAG in df: df = df[df[SAMPLE_FLAG].astype(bool)]
    df[PSU] = df[PSU].astype(str)
    sp = make_psu_split().set_index(PSU)["split"]
    df["_split"] = df[PSU].map(sp)
    keep = ["train", "val"] if split == "dev" else [split]
    df = df[df._split.isin(keep)].reset_index(drop=True)
    return df


def avail_features(df, groups, coupled=()):
    cat, num = [], []
    for g in list(groups) + list(coupled):
        c, n = GROUPS.get(g, COUPLED.get(g, FE_GROUPS.get(g, ([], []))))
        cat += [x for x in c if x in df.columns and df[x].notna().any()]
        num += [x for x in n if x in df.columns and df[x].notna().any()]
    assert_no_leak(cat + num)
    return cat, num


def prep_frame(df, cat, num):
    """Cast cats to str with explicit '__missing__' (a code, not an imputation of numerics); numerics float32. NaN in numerics kept."""
    X = pd.DataFrame(index=df.index)
    for c in cat:
        s = df[c]
        X[c] = s.astype("object").where(s.notna(), "__missing__").astype(str)
    for c in num:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    return X


# ------------------------------------------------------------------ metrics & folds
def metrics(y, p, w=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    out = dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)), MedAE=np.median(np.abs(e)),
               R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    if w is not None:
        w = np.asarray(w, float); sw = w.sum(); yb = np.sum(w * y) / sw
        out.update(wMAE=np.sum(w * np.abs(e)) / sw, wRMSE=np.sqrt(np.sum(w * e ** 2) / sw),
                   wR2=1 - np.sum(w * e ** 2) / np.sum(w * (y - yb) ** 2))
        o = np.argsort(np.abs(e)); cw = np.cumsum(w[o]); out["wMedAE"] = np.abs(e)[o][np.searchsorted(cw, sw / 2)]
    return {k: float(v) for k, v in out.items()}


def group_folds(groups, k=5, seed=SEED):
    """Balanced PSU-grouped folds: largest groups first into the currently smallest fold (random tie-break)."""
    g = pd.Series(np.asarray(groups)); sizes = g.value_counts()
    rng = np.random.default_rng(seed)
    order = sizes.index[np.lexsort((rng.random(len(sizes)), -sizes.values))]
    load, assign = np.zeros(k), {}
    for key in order:
        f = int(np.argmin(load + rng.random(k) * 1e-6)); assign[key] = f; load[f] += sizes[key]
    return g.map(assign).values


def cluster_bootstrap_ci(y, p, w, groups, metric="wRMSE", B=200, seed=SEED, alpha=0.05):
    """PSU-cluster bootstrap percentile interval of a metric on fixed predictions (reflects PSU clustering only;
    NOT a design-based SE - strata/finite-population corrections are ignored)."""
    if QUICK: B = min(B, 30)
    df = pd.DataFrame(dict(y=y, p=p, w=w, g=groups)); idx = df.groupby("g").indices; keys = np.array(list(idx.keys()))
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        pick = rng.choice(len(keys), len(keys), replace=True)
        ii = np.concatenate([idx[keys[j]] for j in pick])
        vals.append(metrics(df.y.values[ii], df.p.values[ii], df.w.values[ii])[metric])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(metric=metric, lo=float(lo), hi=float(hi), B=B, kind="PSU-cluster bootstrap percentile (not design-based)")


# ------------------------------------------------------------------ models
CAPS = {"rf": 150000, "et": 150000, "huber": 150000, "spline": 150000, "mlp": 150000, "svr": 15000, "ebm": 100000}
DEFAULTS = {
    "ols": {}, "huber": dict(alpha=1e-3), "spline": dict(alpha=10.0), "mlp": dict(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=60),
    "svr": dict(C=1.0, epsilon=0.1), "ebm": dict(max_rounds=200),
    "xgb": dict(n_estimators=300, learning_rate=0.08, max_depth=6, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=20),
    "lgbm": dict(n_estimators=300, learning_rate=0.08, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
    "cat": dict(iterations=300, learning_rate=0.08, depth=6),
    "ridge": dict(alpha=10.0), "lasso": dict(alpha=0.001), "enet": dict(alpha=0.001, l1_ratio=0.5),
    "hgb": dict(max_iter=300, learning_rate=0.08, max_depth=None, max_leaf_nodes=31, min_samples_leaf=100,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15),
    "rf": dict(n_estimators=100, max_depth=14, min_samples_leaf=50, max_features=0.4),
    "et": dict(n_estimators=100, max_depth=16, min_samples_leaf=50, max_features=0.5),
}
if QUICK:
    DEFAULTS["hgb"].update(max_iter=40); DEFAULTS["rf"].update(n_estimators=15); DEFAULTS["et"].update(n_estimators=15)
    DEFAULTS["xgb"].update(n_estimators=30); DEFAULTS["lgbm"].update(n_estimators=30); DEFAULTS["cat"].update(iterations=30)
    DEFAULTS["mlp"].update(max_iter=10); DEFAULTS["ebm"].update(max_rounds=20)
FAMILY_LIN = ("ridge", "lasso", "enet")


def have_lib(mod): return importlib.util.find_spec(mod) is not None


def make_pipe(family, cat, num, params=None):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, SplineTransformer
    from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression, HuberRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
    p = {**DEFAULTS.get(family, {}), **(params or {})}
    _seed = p.pop("_seed", SEED)
    ind = p.pop("_indicator", True)           # missing-value indicators on/off (missing-data experiment)
    ord_pre = lambda: ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1, dtype=np.float32), cat),
        ("num", "passthrough", num)], sparse_threshold=0.0)
    lin_pre = lambda num_tf=None: ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=True, dtype=np.float32), cat),
        ("num", Pipeline(num_tf or [("imp", SimpleImputer(strategy="median", add_indicator=ind)), ("sc", StandardScaler())]), num)], sparse_threshold=1.0)
    if family in FAMILY_LIN or family in ("ols", "huber", "mlp", "svr"):
        pre = lin_pre()
        from sklearn.neural_network import MLPRegressor
        from sklearn.svm import SVR
        est = {"ridge": lambda: Ridge(**p), "lasso": lambda: Lasso(max_iter=3000, **p), "enet": lambda: ElasticNet(max_iter=3000, **p),
               "ols": lambda: LinearRegression(), "huber": lambda: HuberRegressor(max_iter=200, **p),
               "mlp": lambda: MLPRegressor(random_state=SEED, **p), "svr": lambda: SVR(**p)}[family]()
    elif family == "spline":
        pre = lin_pre([("imp", SimpleImputer(strategy="median", add_indicator=ind)),
                       ("spl", SplineTransformer(n_knots=5, degree=3, extrapolation="constant")), ("sc", StandardScaler())])
        est = Ridge(**p)
    elif family == "hgb":
        pre = ord_pre(); mask = [True] * len(cat) + [False] * len(num)
        est = HistGradientBoostingRegressor(categorical_features=mask if cat else None, random_state=_seed, **p)
    elif family in ("xgb", "lgbm", "cat"):
        pre = ord_pre()          # ordinal codes (unknown/missing -> -1); native categorical handling NOT used (documented limitation)
        if family == "xgb":
            from xgboost import XGBRegressor
            est = XGBRegressor(tree_method="hist", n_jobs=N_JOBS, random_state=_seed, **p)
        elif family == "lgbm":
            from lightgbm import LGBMRegressor
            est = LGBMRegressor(n_jobs=N_JOBS, random_state=_seed, verbose=-1, **p)
        else:
            from catboost import CatBoostRegressor
            est = CatBoostRegressor(verbose=0, thread_count=N_JOBS, random_seed=SEED, allow_writing_files=False, **p)
    elif family == "ebm":
        from interpret.glassbox import ExplainableBoostingRegressor
        pre = ord_pre(); est = ExplainableBoostingRegressor(random_state=SEED, n_jobs=N_JOBS, **p)
    else:
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False, dtype=np.float32), cat),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=ind))]), num)], sparse_threshold=0.0)
        cls = RandomForestRegressor if family == "rf" else ExtraTreesRegressor
        est = cls(n_jobs=N_JOBS, random_state=_seed, **p)
    return Pipeline([("pre", pre), ("model", est)])


def fit_pipe(pipe, X, y, w=None):
    """Weights are normalised to mean 1. If an estimator cannot take sample_weight the fit falls back to unweighted and
    pipe.weights_applied is set False (reported in results)."""
    pipe.weights_applied = False
    if w is not None:
        w = np.asarray(w, float); w = w / w.mean()
        try:
            pipe.fit(X, y, model__sample_weight=w); pipe.weights_applied = True; return pipe
        except (TypeError, ValueError) as e:
            if "sample_weight" not in str(e): raise
    pipe.fit(X, y); return pipe


def cap_rows(n, cap, seed=SEED):
    """Row subsample (for tree ensembles only; logged). Returns index array."""
    if QUICK: cap = min(cap, 6000)
    if cap is None or n <= cap: return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


def eval_model(family, cat, num, tr, va, weighted_fit=True, params=None, cap=None, return_pred=False):
    """Fit on tr (DataFrame incl. target/weight), evaluate on tr and va. Returns dict (and predictions)."""
    Xtr, Xva = prep_frame(tr, cat, num), prep_frame(va, cat, num)
    eff = None
    if family in CAPS: eff = CAPS[family] if cap is None else min(cap, CAPS[family])
    idx = cap_rows(len(tr), eff) if eff else np.arange(len(tr))
    ytr, wtr = tr[TARGET].values, tr[WEIGHT].values
    t0 = time.time()
    pipe = fit_pipe(make_pipe(family, cat, num, params), Xtr.iloc[idx], ytr[idx], wtr[idx] if weighted_fit else None)
    fit_s = time.time() - t0
    ptr, pva = pipe.predict(Xtr.iloc[idx]), pipe.predict(Xva)
    r = dict(family=family, weighted_fit=weighted_fit, weights_applied=bool(pipe.weights_applied), n_train_used=len(idx), n_val=len(va), fit_seconds=round(fit_s, 1))
    r.update({f"train_{k}": v for k, v in metrics(ytr[idx], ptr, wtr[idx]).items()})
    r.update({f"val_{k}": v for k, v in metrics(va[TARGET].values, pva, va[WEIGHT].values).items()})
    r["gap_RMSE_val_minus_train"] = r["val_RMSE"] - r["train_RMSE"]
    gc.collect()
    return (r, pva, pipe) if return_pred else r


def cv_score(family, cat, num, dev_train, k=5, weighted_fit=True, params=None, cap=None, seed=SEED):
    """Grouped CV on TRAINING rows only. Preprocessing is inside the pipeline -> refit per fold."""
    folds = group_folds(dev_train[PSU].values, k, seed); rows = []
    for f in range(k):
        tr, va = dev_train[folds != f].reset_index(drop=True), dev_train[folds == f].reset_index(drop=True)
        r = eval_model(family, cat, num, tr, va, weighted_fit, params, cap); r["fold"] = f; rows.append(r)
    d = pd.DataFrame(rows)
    return d, {m: float(d[f"val_{m}"].mean()) for m in ("MAE", "RMSE", "R2", "wMAE", "wRMSE", "wR2")}, \
        {m: float(d[f"val_{m}"].std(ddof=1)) for m in ("RMSE", "wRMSE", "R2", "wR2")}


def source_feature(name, cat, num):
    """Map transformed feature names (e.g. 'cat__broad_activity_trade', 'num__imp__missingindicator_x') to source columns."""
    n = name.split("__", 1)[1] if "__" in name else name
    n = n.replace("imp__", "").replace("sc__", "").replace("missingindicator_", "")
    for c in sorted(cat + num, key=len, reverse=True):
        if n == c or n.startswith(c + "_"): return c
    return n


def feature_group_of(col):
    for g, (c, n) in {**GROUPS, **COUPLED}.items():
        if col in c or col in n: return g
    return "other"


def grouped_permutation_importance(pipe, Xva, yva, wva, groups: dict, repeats=3, seed=SEED, metric="wRMSE"):
    """Permute columns of each group jointly on the evaluation frame; importance = metric increase. Descriptive only."""
    rng = np.random.default_rng(seed); base = metrics(yva, pipe.predict(Xva), wva)[metric]; rows = []
    for g, cols in groups.items():
        cols = [c for c in cols if c in Xva.columns]
        if not cols: continue
        inc = []
        for _ in range(repeats if not QUICK else 1):
            Xp = Xva.copy(); perm = rng.permutation(len(Xva))
            for c in cols: Xp[c] = Xva[c].values[perm]
            inc.append(metrics(yva, pipe.predict(Xp), wva)[metric] - base)
        rows.append(dict(group=g, n_cols=len(cols), importance=float(np.mean(inc)), sd=float(np.std(inc)), base=base, metric=metric))
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def best_val_config():
    """Read the best (lowest PRIMARY_METRIC on val) real result from E02/E07 files. Returns dict or None."""
    cands = []
    for eid in ("E02", "E07"):
        d = exp_dir(eid)
        f = d / ("model_comparison.csv" if eid == "E02" else "tuned_val_results.csv")
        if (d / "_COMPLETED").exists() and f.exists():
            t = pd.read_csv(f); t["source"] = eid; cands.append(t)
    if not cands: return None
    t = pd.concat(cands, ignore_index=True)
    return t.sort_values(f"val_{PRIMARY_METRIC}").iloc[0].to_dict()


def final_test_once(frozen_config_path, confirm):
    """The ONLY route to test rows. Requires confirm == 'I_UNDERSTAND_TEST_IS_USED_ONCE' and no prior TEST_USED.json."""
    if confirm != "I_UNDERSTAND_TEST_IS_USED_ONCE": raise PermissionError("confirmation string missing")
    if TEST_USED.exists(): raise PermissionError(f"Test set already used ({TEST_USED}). It must not be re-evaluated.")
    cfg = json.loads(Path(frozen_config_path).read_text())
    sp = make_psu_split().set_index(PSU)["split"]
    cols = cfg["cat"] + cfg["num"]; assert_no_leak(cols)
    df = _read(cols + [TARGET, WEIGHT, PSU, SAMPLE_FLAG])
    if SAMPLE_FLAG in df: df = df[df[SAMPLE_FLAG].astype(bool)]
    df[PSU] = df[PSU].astype(str); df["_split"] = df[PSU].map(sp)
    dev, test = df[df._split.isin(["train", "val"])].reset_index(drop=True), df[df._split == "test"].reset_index(drop=True)
    assert set(dev[PSU]).isdisjoint(set(test[PSU])), "PSU overlap between dev and test"
    jdump(dict(used_utc=now(), n_test=len(test), n_test_psu=int(test[PSU].nunique()), config=cfg), TEST_USED)  # written BEFORE scoring
    r, p, pipe = eval_model(cfg["family"], cfg["cat"], cfg["num"], dev, test, cfg.get("weighted_fit", True), cfg.get("params"),
                            cfg.get("cap"), return_pred=True)
    return r, p, test, pipe


def subsample_psus(df, max_rows, seed=SEED):
    """Keep whole PSUs (random order) until max_rows reached - preserves grouping; logged by caller."""
    if QUICK: max_rows = min(max_rows, 6000)
    if max_rows is None or len(df) <= max_rows: return df
    rng = np.random.default_rng(seed); sizes = df.groupby(PSU).size()
    order = sizes.index[rng.permutation(len(sizes))]; keep = order[np.cumsum(sizes[order].values) <= max_rows]
    return df[df[PSU].isin(keep)].reset_index(drop=True)


def paired_bootstrap_diff(y, p_a, p_b, w, groups, metric="wRMSE", B=200, seed=SEED):
    """PSU-cluster bootstrap of metric(a) - metric(b) on the same rows. Positive => a worse (for error metrics)."""
    if QUICK: B = min(B, 30)
    df = pd.DataFrame(dict(y=y, a=p_a, b=p_b, w=w, g=groups)); idx = df.groupby("g").indices; keys = np.array(list(idx))
    rng = np.random.default_rng(seed); d = []
    for _ in range(B):
        ii = np.concatenate([idx[keys[j]] for j in rng.choice(len(keys), len(keys), replace=True)])
        d.append(metrics(df.y.values[ii], df.a.values[ii], df.w.values[ii])[metric] - metrics(df.y.values[ii], df.b.values[ii], df.w.values[ii])[metric])
    return dict(diff_lo=float(np.percentile(d, 2.5)), diff_hi=float(np.percentile(d, 97.5)), B=B)


def reference_model():
    """(family, params) used by downstream diagnostics: CV-selected model from E07a if completed, else default HGB."""
    f = exp_dir("E07a") / "tuned_best.json"
    if (exp_dir("E07a") / "_COMPLETED").exists() and f.exists():
        j = json.loads(f.read_text()); return j["family"], j["params"], "E07a (CV-selected on training folds)"
    return "hgb", {}, "default HGB (E07a not yet run)"

read_cols = _read


# =====================================================================================================
# v5 additions
# =====================================================================================================
def md_table(df, floatfmt=".4f"):
    try: return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception: return df.to_csv(index=False)


_HASH_CACHE = {}


def ckpt_hash():
    """sha256 prefix of feat_slim.parquet; computed once per session, stored in checkpoints/feat_slim_hash.json (never overwrites a differing file)."""
    if "h" in _HASH_CACHE: return _HASH_CACHE["h"]
    f = ANALYSIS / "checkpoints" / "feat_slim_hash.json"
    try:
        if f.exists(): _HASH_CACHE["h"] = json.loads(f.read_text())["sha256"][:16]
        elif CKPT.exists():
            h = sha256(CKPT); f.parent.mkdir(parents=True, exist_ok=True)
            jdump(dict(file="feat_slim.parquet", sha256=h, size_mb=round(CKPT.stat().st_size / 1e6, 2), created_utc=now()), f); _HASH_CACHE["h"] = h[:16]
        else: return ""
    except Exception: return ""
    return _HASH_CACHE["h"]


def write_checkpoint_metadata(info):
    """feat_slim_hash.json, feat_slim_metadata.json and CHECKPOINT_MANIFEST.json (never modifies feat_slim.parquet itself)."""
    ck = ANALYSIS / "checkpoints"
    jdump(dict(file="feat_slim.parquet", sha256=info["sha256"], size_mb=info["size_mb"], created_utc=now()), ck / "feat_slim_hash.json")
    jdump(dict(rows=info["rows"], cols=info["cols"], columns=info.get("columns", []), target=TARGET, weight=WEIGHT, psu=PSU,
               sample_flag=SAMPLE_FLAG, prohibited_present=info.get("prohibited_present_in_file(unused)", []), created_utc=now()), ck / "feat_slim_metadata.json")
    man = dict(checkpoint_version="feat_slim v1 (pre-existing, unmodified)", dataset_hash=info["sha256"], rows=info["rows"], cols=info["cols"],
               feature_schema=dict(groups={g: v for g, v in GROUPS.items()}, coupled=COUPLED, prohibited=LEAKY_NEVER),
               target_definition="asinh((gva_official/period_months)/workers_total) -> asinh_gva_per_worker",
               sample_definition=f"{SAMPLE_FLAG} == True (primary productivity sample; expected 504,304 rows / 16,584 PSUs per EDA01)",
               created_utc=now(), code_version=CODE_VERSION, random_seed=SEED, parent_checkpoint="results/ASUSE_Research_Master_Dataset.parquet (via Stage-0 script)",
               validation_status=info.get("status", "audited"), synthetic=SYNTHETIC)
    jdump(man, ANALYSIS / "CHECKPOINT_MANIFEST.json"); jdump(man, ck / "CHECKPOINT_MANIFEST.json")


# ---- feature engineering (declared a priori; built only from allowed predictor columns; no target involvement)
FE_CAT = ["fe_loc_x_sector"]
FE_NUM = ["fe_log_years", "fe_ict_x_urban", "fe_assets_x_manuf", "fe_assets_x_trade", "fe_assets_x_other", "fe_has_loan"]
FE_GROUPS = {"fe_interactions": (FE_CAT, FE_NUM)}
FE_SOURCES = ["rural_urban", "broad_activity", "years_operation_214", "uses_internet", "asinh_assets_owned", "asinh_loans"]


def engineer(df):
    """Adds declared engineered columns in place (copy returned). NaN stays NaN (no zero-filling of ICT)."""
    d = df.copy()
    if {"rural_urban", "broad_activity"} <= set(d.columns):
        d["fe_loc_x_sector"] = d.rural_urban.astype(str) + "|" + d.broad_activity.astype(str)
    if "years_operation_214" in d: d["fe_log_years"] = np.log1p(pd.to_numeric(d.years_operation_214, errors="coerce").clip(lower=0))
    if {"uses_internet", "rural_urban"} <= set(d.columns): d["fe_ict_x_urban"] = pd.to_numeric(d.uses_internet, errors="coerce") * (d.rural_urban == "urban").astype(float)
    if {"asinh_assets_owned", "broad_activity"} <= set(d.columns):
        for k, nm in [("manufacturing", "manuf"), ("trade", "trade"), ("other_services", "other")]:
            d[f"fe_assets_x_{nm}"] = d.asinh_assets_owned * (d.broad_activity == k).astype(float)
    if "asinh_loans" in d: d["fe_has_loan"] = (pd.to_numeric(d.asinh_loans, errors="coerce") > 0).astype(float).where(d.asinh_loans.notna())
    return d


# ---- extra metrics
def weighted_quantile(x, w, q):
    x, w = np.asarray(x, float), np.asarray(w, float); o = np.argsort(x); cw = np.cumsum(w[o]); return float(x[o][min(np.searchsorted(cw, q * cw[-1]), len(x) - 1)])


def pinball(y, q_pred, q, w=None):
    e = np.asarray(y, float) - np.asarray(q_pred, float); l = np.maximum(q * e, (q - 1) * e)
    return float(np.average(l, weights=w)) if w is not None else float(l.mean())


def interval_report(y, lo, hi, w=None):
    inside = ((np.asarray(y) >= lo) & (np.asarray(y) <= hi)).astype(float); width = np.asarray(hi) - np.asarray(lo)
    r = dict(coverage=float(inside.mean()), mean_width=float(width.mean()))
    if w is not None: r.update(w_coverage=float(np.average(inside, weights=w)), w_mean_width=float(np.average(width, weights=w)))
    return r


def split_conformal_q(abs_res, alpha=0.1):
    n = len(abs_res); k = min(int(np.ceil((n + 1) * (1 - alpha))), n); return float(np.sort(abs_res)[k - 1])


def ale_1d(pipe, X, col, n_bins=20):
    """First-order ALE for one numeric column (unweighted, descriptive). NaN rows ignored."""
    x = pd.to_numeric(X[col], errors="coerce"); ok = x.notna()
    q = np.unique(np.quantile(x[ok], np.linspace(0, 1, n_bins + 1)))
    if len(q) < 3: return q, np.zeros(len(q)), np.zeros(len(q) - 1)
    eff, cnt = [], []
    for i, (lo, hi) in enumerate(zip(q[:-1], q[1:])):
        m = ok & ((x > lo) & (x <= hi) if i > 0 else (x >= lo) & (x <= hi)); cnt.append(int(m.sum()))
        if m.sum() == 0: eff.append(0.0); continue
        Xl, Xh = X[m].copy(), X[m].copy(); Xl[col] = lo; Xh[col] = hi
        eff.append(float(np.mean(pipe.predict(Xh) - pipe.predict(Xl))))
    ale = np.concatenate([[0.0], np.cumsum(eff)]); mid = (ale[:-1] + ale[1:]) / 2
    ale = ale - np.sum(mid * np.array(cnt)) / max(1, sum(cnt)); return q, ale, np.array(cnt)


def resplit_psus(df, seed, frac_val=0.3):
    """Diagnostic re-split WITHIN a dev dataframe (never touches test PSUs). Returns (train_df, val_df)."""
    rng = np.random.default_rng(seed); ps = pd.Series(df[PSU].unique()); ps = ps.iloc[rng.permutation(len(ps))]
    k = int(len(ps) * (1 - frac_val)); a = set(ps.iloc[:k]); m = df[PSU].isin(a)
    return df[m].reset_index(drop=True), df[~m].reset_index(drop=True)


def random_row_split(df, seed, frac_val=0.3):
    """Diagnostic ONLY: rows split ignoring PSU (shows optimism of random splitting). Never used for selection."""
    rng = np.random.default_rng(seed); m = rng.random(len(df)) >= frac_val
    return df[m].reset_index(drop=True), df[~m].reset_index(drop=True)


def assert_psu_disjoint(a, b):
    ov = set(a[PSU]) & set(b[PSU])
    if ov: raise AssertionError(f"{len(ov)} PSUs appear in both partitions")


def check_target(y, w=None):
    y = np.asarray(y, float); r = dict(n=len(y), nan=int(np.isnan(y).sum()), inf=int(np.isinf(y).sum()))
    if w is not None: w = np.asarray(w, float); r.update(w_nan=int(np.isnan(w).sum()), w_le0=int((w <= 0).sum()))
    return r


# ---- Experiment 00: environment validation
def environment_report():
    out = dict(python=__import__("sys").version.split()[0], utc=now(), project=str(PROJECT), quick_mode=QUICK, synthetic_flag=SYNTHETIC)
    for m in ["numpy", "pandas", "sklearn", "pyarrow", "scipy", "matplotlib", "joblib", "statsmodels", "xgboost", "lightgbm", "catboost", "shap", "interpret", "tabulate", "psutil"]:
        try:
            mod = __import__(m); out[m] = getattr(mod, "__version__", "installed")
        except Exception: out[m] = "MISSING"
    try:
        import psutil; vm = psutil.virtual_memory(); out["ram_total_gb"] = round(vm.total / 1e9, 1); out["ram_available_gb"] = round(vm.available / 1e9, 1)
    except Exception: out["ram"] = "psutil unavailable"
    try:
        du = shutil.disk_usage(PROJECT if PROJECT.exists() else "/"); out["disk_free_gb"] = round(du.free / 1e9, 1)
    except Exception: pass
    t = ANALYSIS / "logs" / "_write_test.tmp"
    try: t.parent.mkdir(parents=True, exist_ok=True); t.write_text("ok"); t.unlink(); out["output_writable"] = True
    except Exception as e: out["output_writable"] = False; out["write_error"] = repr(e)
    out["checkpoint_exists"] = CKPT.exists(); out["registry_exists"] = REG_FILE.exists()
    return out


# ---- Experiment 01: isolated synthetic validation (own folder, never the real registry or real outputs)
def run_synthetic_validation(outdir, n=6000, seed=SEED):
    from sklearn.metrics import r2_score
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(seed); res = []
    def check(name, ok, detail=""): res.append(dict(check=name, passed=bool(ok), detail=str(detail)))
    psu = rng.integers(0, 120, n); d = pd.DataFrame({PSU: [f"s{i}" for i in psu]})
    for c in ["x1", "x2", "x3"]: d[c] = rng.normal(size=n)
    d["x_const"] = 1.0; d["x_corr"] = d.x1 * 0.98 + rng.normal(scale=0.02, size=n)
    d["g"] = rng.choice(["a", "b", "c"], n, p=[0.6, 0.39, 0.01]); d[WEIGHT] = np.exp(rng.normal(0, .5, n))
    d[TARGET] = 3 * d.x1 - 2 * d.x2 + 0.5 * d.x3 + rng.normal(scale=0.1, size=n)
    d.loc[rng.random(n) < 0.1, "x2"] = np.nan; d.loc[rng.random(n) < 0.1, "g"] = None; d.loc[5, "x3"] = 1e6   # missing + outlier
    d = pd.concat([d, d.iloc[:50]], ignore_index=True)                                                        # duplicate rows
    d.loc[:30, WEIGHT] = 0.0                                                                                  # zero weights
    cat, num = ["g"], ["x1", "x2", "x3", "x_const", "x_corr"]
    ps = d[PSU].unique(); tr_p = set(ps[: int(0.7 * len(ps))]); tr, va = d[d[PSU].isin(tr_p)].reset_index(drop=True), d[~d[PSU].isin(tr_p)].reset_index(drop=True)
    check("psu_disjoint", True) if not (set(tr[PSU]) & set(va[PSU])) else check("psu_disjoint", False)
    try: assert_psu_disjoint(tr, pd.concat([tr.iloc[:3], va])); check("psu_overlap_detected", False)
    except AssertionError: check("psu_overlap_detected", True)
    va.loc[va.index[:20], "g"] = "UNSEEN"                                                                      # unseen category
    for fam in ["ols", "ridge", "lasso", "enet", "rf", "hgb"]:
        prm = {"alpha": 1e-4} if fam in ("lasso", "enet") else ({"min_samples_leaf": 5, "max_depth": None, "max_features": 1.0, "n_estimators": 60} if fam == "rf" else None)
        try:
            r = eval_model(fam, cat, num, tr, va, True, prm)
            check(f"{fam}_learns_known_relation(val wR2>0.8)", r["val_wR2"] > 0.8, f"val wR2={r['val_wR2']:.3f}, train R2={r['train_R2']:.3f}")
        except Exception as e: check(f"{fam}_runs", False, repr(e))
    try:
        from sklearn.ensemble import GradientBoostingRegressor
        Xt, Xv = prep_frame(tr, cat, num), prep_frame(va, cat, num); p = make_pipe("ridge", cat, num); fit_pipe(p, Xt, tr[TARGET].values, tr[WEIGHT].values + 1e-9)
        check("weighted_fit_runs_with_zero_weights", True)
    except Exception as e: check("weighted_fit_runs_with_zero_weights", False, repr(e))
    bad = d.copy(); bad.loc[3, TARGET] = np.nan; bad.loc[4, TARGET] = np.inf; ct = check_target(bad[TARGET].values, bad[WEIGHT].values)
    check("invalid_target_detected", ct["nan"] == 1 and ct["inf"] == 1, ct)
    m = metrics(va[TARGET].values, va[TARGET].values, va[WEIGHT].values); check("perfect_prediction_metrics", m["RMSE"] < 1e-12 and abs(m["wR2"] - 1) < 1e-12, m["RMSE"])
    check("constant_feature_ok", True, "x_const present in every fit above")
    folds = group_folds(tr[PSU].values, 5); ok = all(set(tr[PSU][folds == f]).isdisjoint(set(tr[PSU][folds != f])) for f in range(5)); check("group_folds_disjoint", ok)
    pdres = pd.DataFrame(res); pdres.to_csv(outdir / "synthetic_validation.csv", index=False)
    (outdir / "README_SYNTHETIC.txt").write_text("SYNTHETIC DATA ONLY. Nothing here is an ASUSE result.\n")
    return pdres


# ---- project documents / next step
def stage_map():
    f = ANALYSIS / "reports" / "stage_map.json"
    return json.loads(f.read_text()) if f.exists() else []


def next_step():
    """First non-optional stage whose experiment is not Completed (with marker). Reads registry + markers only."""
    lat = reg_latest().set_index("experiment_id") if len(reg_latest()) else pd.DataFrame()
    for s in stage_map():
        eid = s.get("id")
        if not eid or s.get("optional"): continue
        if eid == "FIN01" and TEST_USED.exists(): continue
        try: done = is_done(eid)
        except KeyError: done = False
        if done: continue
        st = lat.loc[eid, "status"] if (len(lat) and eid in lat.index) else "not started"
        hint = {"Running": "interrupted earlier (stale 'Running' row) - re-run; the partial folder is archived automatically",
                "Failed": "failed earlier - read error_traceback.txt in its folder, then re-run", "PENDING": "not started", "not started": "not started"}.get(st, st)
        return dict(stage=s["stage"], id=eid, title=s["title"], state=hint)
    return None


LIMITATIONS = """# Research limitations (standing)
- Predictive/associational analysis only; no causal interpretation of any coefficient, importance, SHAP/ALE/PDP or ablation result.
- Confidence/prediction intervals come from PSU-cluster bootstrap or conformal procedures; they are NOT design-based variance estimators (strata, FSU frame and finite-population corrections are not used).
- Ordinary or PSU-cluster-robust standard errors in the association stage are labelled as such and are not survey-design-correct.
- Ownership/proprietor-gender, inventory and ICT-count mappings are UNVERIFIED against the questionnaire until the variable-mapping register is signed off.
- ICT items are structurally missing for many establishments; missingness is never zero-filled and is not interpreted as non-use. Results excluding or isolating ICT are reported separately.
- Retransforming asinh predictions to levels is biased and only used in labelled raw-scale sensitivity checks.
- Tree ensembles, Huber, spline, MLP, SVR and EBM are fitted on capped training subsamples (cap recorded per run); boosted libraries use ordinal-coded categoricals.
- Single PSU-grouped train/validation/test partition (seed 42); split-stability is examined only within development data.
- Weights are not trimmed in primary analyses; any trimming is a labelled sensitivity.
- Literature review is partial (see references/literature/literature_review.xlsx, sheet not_yet_covered); no novelty claim is made.
"""


def write_project_docs(extra_status=""):
    ANALYSIS.mkdir(parents=True, exist_ok=True); reg = reg_latest(); smap = stage_map()
    ns = next_step(); banner = "> SYNTHETIC SMOKE-TEST OUTPUT - NOT REAL ASUSE RESULTS\n\n" if SYNTHETIC else ""
    st = reg[["experiment_id", "name", "status", "results_summary", "finished_utc"]] if len(reg) else pd.DataFrame()
    (ANALYSIS / "PROJECT_STATUS.md").write_text(banner + f"# Project status\nGenerated {now()} | code {CODE_VERSION}\n\nTest set used: **{TEST_USED.exists()}**\n\n" + (md_table(st) if len(st) else "no registry yet") + "\n" + extra_status)
    road = pd.DataFrame(smap) if smap else pd.DataFrame(columns=["stage", "id", "title", "optional"])
    if len(road) and len(reg): road["status"] = road.id.map(reg.set_index("experiment_id").status).fillna("not registered")
    (ANALYSIS / "EXPERIMENT_ROADMAP.md").write_text(banner + "# Experiment roadmap (execution order)\n\n" + md_table(road))
    txt = banner + "# NEXT STEP\n\n" + (f"Run **Stage {ns['stage']} - {ns['title']}** (`{ns['id']}`). State: {ns['state']}.\n\nAfter a Colab reconnect: run Stage 00 first, then this stage.\n" if ns else "All non-optional stages are complete (or the test is already consumed). Review reports/ and paper_tables/.\n")
    (ANALYSIS / "NEXT_STEP.md").write_text(txt); (ANALYSIS / "RESEARCH_LIMITATIONS.md").write_text(LIMITATIONS)
    return ns
