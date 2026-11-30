# =============================================================================
# DECISION PROBES for D3, D5, D7, D8, D12. Small, read-only, memory-light; each writes a CSV and prints a verdict-neutral table.
#   %run -i .../colab_recovery/asuse_decision_probes.py
#   probe_D3(feat_all); probe_D5(feat_all, pipeline_module); probe_D7(pipeline_module); probe_D8(feat_all); probe_D12(pipeline_module)
# They never change the master, the target, the features or the sample.
# =============================================================================
import re, json, gc
from pathlib import Path
import numpy as np, pandas as pd
PROJECT = Path(globals().get('PROJECT', '/content/drive/MyDrive/ASUSE_Productivity_Research')); RESULTS = Path(globals().get('RESULTS', PROJECT / 'results'))
PROBE_DIR = RESULTS / 'analysis' / 'audit_probes'; PROBE_DIR.mkdir(parents=True, exist_ok=True)
_num = lambda s: pd.to_numeric(pd.Series(s), errors='coerce')
def _save(df, name):
    p = PROBE_DIR / f'{name}.csv'; df.to_csv(p, index=False); print(f'  -> saved {p.name}'); return df
def _wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float); ok = np.isfinite(x) & np.isfinite(w) & (w > 0); return float(np.average(x[ok], weights=w[ok])) if ok.any() else np.nan
def _wq(x, w, q):
    x, w = np.asarray(x, float), np.asarray(w, float); ok = np.isfinite(x) & np.isfinite(w) & (w > 0); x, w = x[ok], w[ok]
    if not len(x): return np.nan
    o = np.argsort(x); x, w = x[o], w[o]; return float(np.interp(q, (np.cumsum(w) - .5 * w) / w.sum(), x))

# ---------------------------------------------------------------------------------------------------- D3
def probe_D3(f):
    """Reference period (item 265) and accounting months (item 267): who is in each code, what normalisation does, how different is the target."""
    d = f.loc[f.population == 'market'].copy(); d['rp'] = _num(d.ref_period_265)
    rows = []
    for code, g in d.groupby('rp', dropna=False):
        s = g[g.in_productivity_sample]
        rows.append(dict(ref_period_265=code, n_market=len(g), weighted_n=g.weight.sum(), n_in_sample=len(s), share_of_sample=len(s) / max(int(d.in_productivity_sample.sum()), 1),
                         median_gva_per_worker_Rs=s.gva_per_worker_monthly.median(), weighted_median_Rs=_wq(s.gva_per_worker_monthly, s.weight, .5), mean_asinh=s.asinh_gva_per_worker.mean(),
                         share_HWE=(g.est_type == 'HWE').mean() if 'est_type' in g else np.nan, median_workers=s.workers_total.median(),
                         period_months_values=json.dumps(s.period_months.value_counts().head(6).to_dict())))
    t = pd.DataFrame(rows); print('D3 distribution by reference-period code (market establishments)'); print(t.round(3).to_string(index=False)); _save(t, 'D3_by_reference_period')
    s = d[d.in_productivity_sample]; n0 = len(s)
    sens = pd.DataFrame([dict(restriction='primary (all codes, normalised)', n=n0), dict(restriction='drop code 3 (closure)', n=int((s.rp != 3).sum())), dict(restriction='drop code 4 (accounting year)', n=int((s.rp != 4).sum())),
                         dict(restriction='drop codes 3 and 4 (monthly 1,2 only)', n=int(s.rp.isin([1, 2]).sum())), dict(restriction='code 4 with 12 accounting months', n=int(((s.rp == 4) & (_num(s.get('acct_months_267', np.nan)) == 12)).sum()))])
    sens['share_of_primary'] = sens.n / n0; print('\nD3 sensitivity sample sizes'); print(sens.round(4).to_string(index=False)); _save(sens, 'D3_sensitivity_sample_sizes')
    a, b = s[s.rp.isin([1, 2])].asinh_gva_per_worker.dropna(), s[s.rp == 4].asinh_gva_per_worker.dropna()
    if len(a) and len(b): print(f'\nD3 asinh target: codes 1-2 median {a.median():.3f} (n={len(a):,}); code 4 median {b.median():.3f} (n={len(b):,}); difference {b.median() - a.median():+.3f}')
    print('Reading guide: code 4 is FY2022-23 audited books (Vol II item 265), a different year and a different kind of establishment; compare sizes/characteristics before pooling. Item 219 (audited books) is still unmapped in your pipeline.')
    return t

# ---------------------------------------------------------------------------------------------------- D5
def _level_items(pipe, lv, items):
    """(ekey, item) rows for a level restricted to the given item codes. Reads key+item columns only."""
    m = pipe.META[lv]; kc, ic = m['key_cols'], m['item_col']
    d = pipe.load_level(lv, kc + [ic]); d['item'] = pipe.norm_item(d[ic]); d = d[d['item'].isin(set(items))]
    d['ekey'] = pipe.make_key(d, kc); return d[['ekey', 'item']].drop_duplicates()
def probe_D5(f, pipe=None):
    """Zero or missing workers: is the worker total absent, or reported as zero?  What do those establishments look like?"""
    d = f.copy(); wt = _num(d.workers_total); tg = _num(d.gva_per_worker_monthly)
    miss, zero = wt.isna(), wt.eq(0)
    print(f'D5 workers_total: missing={int(miss.sum()):,}  reported zero={int(zero.sum()):,}  positive={int((wt > 0).sum()):,}  (all rows {len(d):,})')
    d['w_state'] = np.where(miss, 'missing', np.where(zero, 'zero', 'positive'))
    t = d.groupby(['population', 'w_state']).agg(n=('ekey', 'size'), weighted_n=('weight', 'sum'), gva_available=('gva_official', lambda s: int(s.notna().sum())), gva_negative=('gva_official', lambda s: int((s < 0).sum()))).reset_index()
    print(t.round(1).to_string(index=False)); _save(t, 'D5_worker_state_by_population')
    d['target_available'] = tg.notna()
    decomp = d[~d.target_available].assign(gva_missing=lambda x: x.gva_official.isna(), workers_missing_or_zero=lambda x: ~(_num(x.workers_total) > 0), period_missing=lambda x: x.period_months.isna()) \
        .groupby(['population', 'gva_missing', 'workers_missing_or_zero', 'period_missing']).size().rename('n').reset_index()
    print('\nD5 why the target is missing:'); print(decomp.to_string(index=False)); _save(decomp, 'D5_target_missing_decomposition')
    gap = d[d.target_available & ~d.in_productivity_sample]; print(f'\nTarget available but NOT in primary sample: {len(gap):,}'); print(gap.productivity_sample_reason.value_counts().to_string())
    _save(gap.productivity_sample_reason.value_counts().rename_axis('reason').reset_index(name='n'), 'D5_target_available_not_in_sample')
    if len(gap): print('  target summary of that group (asinh):'); print(gap.asinh_gva_per_worker.describe().round(3).to_string())
    if pipe is not None:
        try:
            comps = ['781', '782', '783', '784', '785', '791', '792', '793']
            have = set(_level_items(pipe, 9, comps).ekey); total_rows = set(_level_items(pipe, 9, ['789']).ekey)
            ek = d.loc[miss, 'ekey']; print(f'\nD5 raw Level 9 check for the {len(ek):,} establishments without a usable total: with any 781-785/791-793 rows = {int(ek.isin(have).sum()):,}; with a 789 row = {int(ek.isin(total_rows).sum()):,}')
            _save(pd.DataFrame([dict(missing_total=len(ek), with_component_rows=int(ek.isin(have).sum()), with_789_row=int(ek.isin(total_rows).sum()))]), 'D5_level9_component_rows_for_missing_total')
        except Exception as e: print('Level-9 probe skipped:', repr(e))
    return t

# ---------------------------------------------------------------------------------------------------- D7
def probe_D7(pipe=None):
    """Are explicit zeros / 'no' answers written in the CSVs, or is absence the only way 'none' appears?"""
    res = {}
    p = RESULTS / 'ASUSE_Level_Audit.xlsx'
    if p.exists():
        c = pd.read_excel(p, sheet_name='Columns'); c = c[c.get('Numeric', False) == True].copy()
        c['nonmissing'] = None
        if 'Missing_Pct' in c: c['nonmissing_pct'] = 100 - c.Missing_Pct
        keep = c[(c.get('Zero_Rows').notna()) & (c.nonmissing_pct > 1) & (c.Column.str.contains('amount|value|rent|interest|amt|outst', case=False, regex=True))]
        t = keep[['Level', 'Column', 'Missing_Pct', 'Zero_Rows', 'Negative_Rows', 'Min', 'Max']].sort_values(['Level', 'Column']); res['value_columns'] = _save(t, 'D7_value_columns_zero_rows')
        print('D7 money/value columns (non-missing > 1%): columns with ZERO zero-rows suggest zeros are not written:'); print(t.assign(no_zero_rows=t.Zero_Rows.eq(0)).groupby('Level').no_zero_rows.agg(['sum', 'count']).rename(columns={'sum': 'cols_with_no_zeros', 'count': 'cols'}))
    else: print('D7: ASUSE_Level_Audit.xlsx not found; skipping workbook part')
    if pipe is not None:
        try:
            m = pipe.META[15]; cols = [c for c in m['columns'] if re.search(r'item_no_13_13', c)]; d = pipe.load_level(15, cols)
            rows = [dict(column=c, n_yes_1=int((d[c].str.strip() == '1').sum()), n_no_2=int((d[c].str.strip() == '2').sum()), n_blank=int((d[c].str.strip() == '').sum()), n_other=int((~d[c].str.strip().isin(['1', '2', ''])).sum())) for c in cols]
            t = pd.DataFrame(rows); res['ict'] = _save(t, 'D7_ict_value_codes'); print('\nD7 Level 15 ICT item codes (1 = yes, 2 = no): if n_no_2 is ~0 everywhere, "no" is stored as blank'); print(t.to_string(index=False))
        except Exception as e: print('ICT probe skipped:', repr(e))
    return res

# ---------------------------------------------------------------------------------------------------- D8
def probe_D8(f):
    """Weights: concentration, effective sample size, relation to target and features. Informs weighted vs unweighted modelling."""
    w = _num(f.weight); s = f[f.in_productivity_sample]; ws = _num(s.weight)
    def kish(x): return float(x.sum() ** 2 / (x ** 2).sum())
    top = lambda x, q: float(x[x >= x.quantile(q)].sum() / x.sum())
    t = pd.DataFrame([dict(population='all eligible', n=len(w), n_eff_kish=kish(w), n_eff_share=kish(w) / len(w), cv=w.std() / w.mean(), p99_over_median=w.quantile(.99) / w.median(), max_over_median=w.max() / w.median(), mass_top1pct=top(w, .99), mass_top10pct=top(w, .9)),
                      dict(population='productivity sample', n=len(ws), n_eff_kish=kish(ws), n_eff_share=kish(ws) / len(ws), cv=ws.std() / ws.mean(), p99_over_median=ws.quantile(.99) / ws.median(), max_over_median=ws.max() / ws.median(), mass_top1pct=top(ws, .99), mass_top10pct=top(ws, .9))])
    print('D8 weight concentration'); print(t.round(3).to_string(index=False)); _save(t, 'D8_weight_concentration')
    y = _num(s.asinh_gva_per_worker); cap = ws.clip(upper=ws.quantile(.99))
    c = pd.DataFrame([dict(quantity='mean asinh target, unweighted', value=y.mean()), dict(quantity='mean asinh target, weighted', value=_wmean(y, ws)), dict(quantity='mean asinh target, weights capped at p99', value=_wmean(y, cap)),
                      dict(quantity='Spearman(weight, target)', value=pd.Series(ws.values).corr(pd.Series(y.values), method='spearman'))])
    print('\nD8 does weighting move the target?'); print(c.round(4).to_string(index=False)); _save(c, 'D8_weight_target_relation')
    g = s.groupby([k for k in ['est_type', 'rural_urban', 'segment'] if k in s]).agg(n=('weight', 'size'), mean_weight=('weight', 'mean'), weighted_share=('weight', 'sum')).reset_index(); g['weighted_share'] /= g.weighted_share.sum()
    print('\nD8 weight by design/enterprise groups'); print(g.round(4).to_string(index=False)); _save(g, 'D8_weight_by_group')
    tot = float(_num(f.weight).sum()); print(f'\nSum of weights over all {len(f):,} eligible records: {tot:,.0f} (compare with the official ASUSE report; press coverage quotes about 73.4 million establishments, a secondary source to verify)')
    if 'workers_total' in f: print(f'Weighted workers: {float((f.weight * _num(f.workers_total).fillna(0)).sum()):,.0f} (press-reported about 120.6 million; verify)')
    return t

# ---------------------------------------------------------------------------------------------------- D12
D12_RULES = {9: ('789', ['781', '782', '783', '784', '785']), 11: ('1019', [str(i) for i in range(1002, 1012)]), 12: ('1119', [str(i) for i in range(1101, 1114)]), 14: ('1209', ['1201', '1202', '1203', '1204', '1205', '1206', '1207']), 10: ('939', ['909', '919', '929'])}
def probe_D12(pipe):
    """Totals built from components: how often does the total row exist without components, or components without a total?"""
    rows = []
    for lv, (tot, comps) in D12_RULES.items():
        try:
            d = _level_items(pipe, lv, [tot] + comps); T = set(d[d.item == tot].ekey); C = set(d[d.item != tot].ekey)
            rows.append(dict(level=lv, total_item=tot, establishments_with_total=len(T), with_components=len(C), both=len(T & C), total_only=len(T - C), components_only=len(C - T)))
        except Exception as e: rows.append(dict(level=lv, total_item=tot, error=repr(e)[:120]))
        gc.collect()
    t = pd.DataFrame(rows); print('D12 total vs component presence (equality of values is already covered by your 48 total checks):'); print(t.to_string(index=False)); return _save(t, 'D12_total_component_presence')
print('probes ready: probe_D3(feat_all), probe_D5(feat_all, pipeline_module), probe_D7(pipeline_module), probe_D8(feat_all), probe_D12(pipeline_module)')
