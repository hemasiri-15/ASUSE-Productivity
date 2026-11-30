# =============================================================================
# STAGE 0 (memory-safe recovery): slim feature frame from the SAVED master parquet. Never rebuilds the 16-level merge.
# Use in Colab AFTER  Runtime > Restart session  (do not Run All):
#     %run -i /content/drive/MyDrive/ASUSE_Productivity_Research/colab_recovery/asuse_stage0_memory_safe.py
# Prerequisites already in the kernel (run these cells only): Drive mount; the "Analysis configuration" cell (save_table etc.);
# the "Feature engineering" cell that defines build_features / GROUPS / LEAKY_NEVER / available / group_features.
# Result: feat_all (slim, ~0.3-0.6 GB instead of ~2.2 GB x several copies), feat, sample; checkpoint files in results/analysis/checkpoints.
# =============================================================================
import gc, json, re, time, datetime
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.parquet as pq

try:
    import psutil
    def mem_gb(): return psutil.Process().memory_info().rss / 1024 ** 3
except Exception:
    def mem_gb(): return float('nan')

PROJECT = globals().get('PROJECT', Path('/content/drive/MyDrive/ASUSE_Productivity_Research')); PROJECT = Path(PROJECT)
RESULTS = Path(globals().get('RESULTS', PROJECT / 'results'))
MASTER = Path(globals().get('MASTER', RESULTS / 'ASUSE_Research_Master_Dataset.parquet'))
CKPT = RESULTS / 'analysis' / 'checkpoints'; CKPT.mkdir(parents=True, exist_ok=True)
print(f'[stage0] start RSS={mem_gb():.2f} GB')

# 1. release big objects left from earlier diagnostics (only deletes names that exist)
for name in ['master', 'feat_all', 'feat', 'sample', 'test_wide', 'master_check', 'm', 'df', 'x', 'w', 'comparison', 'level2', 'X', 'Xtr', 'Xva', 'Xte']:
    if name in globals(): del globals()[name]
gc.collect(); print(f'[stage0] after cleanup RSS={mem_gb():.2f} GB')
assert 'build_features' in globals(), 'Run the Feature-engineering definition cell first (it defines build_features, GROUPS, LEAKY_NEVER).'

# 2. choose ONLY the columns needed, from the parquet schema (no data read yet)
names = pq.ParquetFile(MASTER).schema_arrow.names
FIXED = ['ekey', 'fsu', 'segment', 'sss', 'est_no', 'sector', 'nss_region', 'stratum', 'sub_stratum', 'weight', 'mlt', 'survey_code', 'status_code', 'population', 'status_open', 'in_productivity_sample',
         'productivity_sample_reason', 'outlier_flag_robust_z', 'negative_gva_flag', 'gva_official', 'output_official', 'period_months', 'workers_total', 'gva_per_worker_monthly', 'asinh_gva_per_worker',
         'output_per_worker_monthly', 'ref_period_265', 'acct_months_267', 'closed_days_266', 'nic_major_202', 'ownership_204', 'education_205', 'tech_course_206', 'social_group_207', 'bank_account_211',
         'location_212', 'est_type_213', 'years_operation_214', 'nature_operation_216', 'months_operated_217', 'hours_per_day_218', 'computer_222', 'internet_223', 'registered_227', 'franchisee_244',
         'ict_block_present', 'recon_only_tier_core'] + [f'act_{i}' for i in range(251, 265)]
PATTERNS = [r'^i789__c[1-7]_', r'^i1019__c1_', r'^i1001__c1_', r'^i1119__c[12]_', r'^i1209__c1_', r'^ict_item_13(0[1-9]|1[1-9]|2[1-4])$']
cols = [c for c in FIXED if c in names] + [c for c in names if any(re.match(p, c) for p in PATTERNS)]
cols = list(dict.fromkeys(cols)); absent = [c for c in FIXED if c not in names]
print(f'[stage0] reading {len(cols)} of {len(names)} columns; not present in master: {absent}')

# 3. read just those columns; shrink dtypes where precision is not needed (money and target columns stay float64)
t0 = time.time(); master = pd.read_parquet(MASTER, columns=cols)
KEEP64 = {'gva_official', 'output_official', 'gva_per_worker_monthly', 'asinh_gva_per_worker', 'output_per_worker_monthly', 'weight', 'mlt', 'workers_total', 'period_months'}
for c in master.columns:
    if c in KEEP64: continue
    if master[c].dtype == 'float64': master[c] = master[c].astype('float32')
    elif master[c].dtype == object and c not in ('ekey',): master[c] = master[c].astype('category')
print(f'[stage0] loaded master slice {master.shape} in {time.time() - t0:.0f}s; deep size {master.memory_usage(deep=True).sum() / 1024 ** 3:.2f} GB; RSS={mem_gb():.2f} GB')

# 4. features (your build_features, unchanged) on the slim frame, then keep only what later stages use
t0 = time.time(); feat_all = build_features(master); print(f'[stage0] build_features done in {time.time() - t0:.0f}s; RSS={mem_gb():.2f} GB')
for c in ['status_open', 'in_productivity_sample']: feat_all[c] = feat_all[c].astype(bool)
raw_item_cols = [c for c in feat_all.columns if re.match(r'^i\d+__c\d+_', c) or c.startswith('ict_item_')]
feat_all = feat_all.drop(columns=raw_item_cols)           # raw item columns are no longer needed once features exist
del master; gc.collect()
for c in feat_all.columns:
    if feat_all[c].dtype == 'float64' and c not in KEEP64: feat_all[c] = feat_all[c].astype('float32')

# 5. populations are index masks / small copies, NOT repeated full-width copies
feat = feat_all.loc[(feat_all.population == 'market') & feat_all.status_open]
sample = feat_all.loc[feat_all.in_productivity_sample].reset_index(drop=True)
print(f'[stage0] feat_all={feat_all.shape} feat={feat.shape} sample={sample.shape} RSS={mem_gb():.2f} GB')

# 6. compare with what you observed earlier (reported, not asserted silently)
expected = {'master_rows': 523775, 'sample_rows': 504304}
got = {'master_rows': len(feat_all), 'sample_rows': len(sample)}
for k in expected: print(f'[stage0] {k}: {got[k]:,} vs previously observed {expected[k]:,} -> {"MATCH" if got[k] == expected[k] else "DIFFERS: investigate before analysis"}')
print('[stage0] sample reasons:', feat_all.productivity_sample_reason.value_counts().to_dict())

# 7. checkpoint (backup if present). Later stages reload ONLY this file.
out = CKPT / 'feat_slim.parquet'
if out.exists():
    b = CKPT / 'backups'; b.mkdir(exist_ok=True); out.replace(b / f"feat_slim__{datetime.datetime.now():%Y%m%d_%H%M%S}.parquet")
feat_all.to_parquet(out, index=False)
meta = dict(created=datetime.datetime.now().isoformat(timespec='seconds'), source=str(MASTER), columns=len(feat_all.columns), rows=len(feat_all), sample_rows=len(sample), dropped_raw_item_columns=len(raw_item_cols),
            rss_gb=round(mem_gb(), 2), results_compare=got)
(CKPT / 'feat_slim.meta.json').write_text(json.dumps(meta, indent=2)); print('[stage0] checkpoint written:', out, f'({out.stat().st_size / 1e6:.0f} MB)')
print('[stage0] DONE. To recover after any crash: feat_all = pd.read_parquet(CKPT/"feat_slim.parquet")')
