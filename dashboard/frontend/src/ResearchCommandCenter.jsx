import React, { useEffect, useMemo, useState } from 'react';
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip,
  CartesianGrid, Legend, LineChart, Line, AreaChart, Area
} from 'recharts';
import {
  Activity, Database, Brain, ChartNoAxesCombined, FlaskConical,
  ShieldCheck, Microscope, BookOpen, SlidersHorizontal,
  FileCheck, ArrowRight, AlertTriangle, RefreshCw
} from 'lucide-react';
import './ResearchCommandCenter.css';

const ROOT = import.meta.env.BASE_URL || '/';
const DATA_ROOT = `${ROOT}research-data/`;
const FIG_ROOT = `${ROOT}research-figures/`;

const ASSETS = {
  baselines: 'tables/T1_baselines.json',
  extendedBaselines: 'tables/T1b_baselines_extended.json',
  modelComparison: 'tables/T2_model_comparison.json',
  ablation: 'tables/T3_ablation.json',
  pairwiseAblation: 'tables/T3b_pairwise_ablation.json',
  sensitivity: 'tables/T4_sensitivity.json',
  targetSensitivity: 'tables/T4b_target_sample_sensitivity.json',
  subgroups: 'tables/T5_subgroups.json',
  groupImportance: 'tables/T6_group_importance.json',
  missingData: 'tables/T7_missing_data.json',
  featureEngineering: 'tables/T8_feature_engineering.json',
  splitComparison: 'tables/T10_split_comparison.json',
  intervals: 'tables/T11_intervals.json',
  wls: 'tables/T12_association_wls.json',
  featurePermutation: 'experiments/E09a/feature_permutation_importance.json',
  groupPermutation: 'experiments/E09a/group_permutation_importance.json',
  importanceStability: 'experiments/E09b/importance_stability.json',
  importanceCorrelation: 'experiments/E09b/importance_rank_correlation.json',
  subgroupMetrics: 'experiments/E08a/subgroup_metrics.json',
  regionResults: 'experiments/E16a/leave_one_region_out.json',
  regionCV: 'experiments/E16a/region_block_cv.json',
  missingSpecs: 'experiments/E13a/missing_data_specs.json',
  sensitivityResults: 'experiments/E10a/sensitivity_results.json',
  intervalSummary: 'experiments/E17a/interval_summary.json',
  registry: 'experiment_registry.json',
  variableAudit: 'variable_mapping_register.json',
  frozenConfig: 'model/frozen_config.json',
  testResults: 'model/test_results.json',
  manifest: 'research_manifest.json'
};

const PAGES = [
  ['overview', 'Overview', Activity],
  ['research', 'Research & Gap', BookOpen],
  ['data', 'Dataset & Sampling', Database],
  ['features', 'Feature Explorer', SlidersHorizontal],
  ['methods', 'Methods & Algorithms', FlaskConical],
  ['model', 'Model Laboratory', Brain],
  ['results', 'Performance Results', ChartNoAxesCombined],
  ['ablation', 'Feature Ablation', Activity],
  ['explain', 'Explainability', Microscope],
  ['robust', 'Robustness', ShieldCheck],
  ['statistics', 'Statistical Analysis', ChartNoAxesCombined],
  ['audit', 'Research Audit', FileCheck]
];

const featureGroups = [
  {
    name: 'Establishment',
    count: 30,
    features: [
      'broad_activity', 'nic2', 'rural_urban', 'nss_region',
      'location_212', 'ownership_204', 'education_205',
      'social_group_207', 'est_type', 'nature_operation_216',
      'years_operation_214', 'months_operated_217',
      'hours_per_day_218', 'registered', 'franchisee',
      'tech_course', 'act_251', 'act_252', 'act_253',
      'act_254', 'act_255', 'act_256', 'act_257',
      'act_258', 'act_259', 'act_260', 'act_261',
      'act_262', 'act_263', 'act_264'
    ]
  },
  {
    name: 'Workforce',
    count: 2,
    features: ['female_worker_share', 'part_time_share']
  },
  {
    name: 'Finance',
    count: 3,
    features: ['bank_account_211', 'asinh_loans', 'asinh_interest']
  },
  {
    name: 'Capital',
    count: 3,
    features: ['asinh_assets_owned', 'asinh_land', 'asinh_inventory']
  },
  {
    name: 'ICT',
    count: 3,
    features: ['uses_computer', 'uses_internet', 'ict_use_count']
  }
];

const levels = [
  [1, 'Block 1 + selected Block 15 items', 537199, 'Establishment core'],
  [2, 'Block 2', 523775, 'Establishment frame'],
  [3, 'Blocks 2.1, 2.2 and 2.3', 523775, 'Reference period and establishment details'],
  [4, 'Block 3', 2175580, 'Item/activity detail'],
  [5, 'Block 4', 3250787, 'Item-level operational/financial records'],
  [6, 'Block 5', 2252820, 'Item/activity detail'],
  [7, 'Block 6', 124580, 'Item/transaction detail'],
  [8, 'Blocks 7.1 and 7.2', 1803432, 'GVA/value-added records'],
  [9, 'Block 8', 1245483, 'Employment composition'],
  [10, 'Block 9', 463618, 'Emoluments / compensation'],
  [11, 'Block 10', 3032903, 'Finance/operating item records'],
  [12, 'Block 11', 114132, 'Assets / fixed capital'],
  [13, 'Block 11.1', 36104, 'Supporting asset records'],
  [14, 'Block 12', 1162601, 'Loans / credit items'],
  [15, 'Block 13', 159910, 'ICT; conditional applicability'],
  [16, 'Block 14', 1562796, 'Other item records']
];

const finalMetrics = [
  ['Weighted RMSE', '0.6344'],
  ['Weighted MAE', '0.4170'],
  ['Weighted R²', '0.5759'],
  ['Unweighted RMSE', '0.6651'],
  ['Unweighted MAE', '0.4123'],
  ['Unweighted R²', '0.5256'],
  ['Weighted median AE', '0.3141'],
  ['Test observations', '100,738']
];

const formalSelection = [
  {model: 'Ridge', cv: 0.736214, validation: 0.705353, r2: 0.487066, mae: 0.470129},
  {model: 'Lasso', cv: 0.736476, validation: 0.705639, r2: 0.486651, mae: 0.469802},
  {model: 'Histogram Gradient Boosting', cv: 0.691325, validation: 0.639896, r2: 0.577851, mae: 0.408893}
];

const ablationRows = [
  {group: 'All five groups', score: 0.639896, delta: 0},
  {group: 'Drop establishment', score: 0.746341, delta: 0.106445},
  {group: 'Drop capital', score: 0.675125, delta: 0.035229},
  {group: 'Drop workforce', score: 0.659798, delta: 0.019902},
  {group: 'Drop finance', score: 0.643075, delta: 0.003179},
  {group: 'Drop ICT', score: 0.640914, delta: 0.001018}
];

const cumulativeRows = [
  {step: 'Establishment', score: 0.7039},
  {step: '+ Workforce', score: 0.6852},
  {step: '+ Finance', score: 0.6775},
  {step: '+ Capital', score: 0.6409},
  {step: '+ ICT', score: 0.6399}
];

const learningRows = [
  {fraction: '10%', rows: 30269, score: 0.6872},
  {fraction: '25%', rows: 75598, score: 0.6647},
  {fraction: '50%', rows: 150766, score: 0.6474},
  {fraction: '75%', rows: 226534, score: 0.6443},
  {fraction: '100%', rows: 303066, score: 0.6399}
];

const groupImportanceRows = [
  {group: 'Establishment', score: 0.2724},
  {group: 'Capital', score: 0.1414},
  {group: 'Workforce', score: 0.0742},
  {group: 'Finance', score: 0.0089},
  {group: 'ICT', score: 0.0068}
];

const subgroupRows = [
  {dimension: 'Rural / urban', group: 'Rural', n: 52407, rmse: 0.5939, r2: 0.6195},
  {dimension: 'Rural / urban', group: 'Urban', n: 48093, rmse: 0.6837, r2: 0.4991},
  {dimension: 'Activity', group: 'Manufacturing', n: 28025, rmse: 0.5730, r2: 0.6825},
  {dimension: 'Activity', group: 'Other services', n: 50204, rmse: 0.5785, r2: 0.5514},
  {dimension: 'Activity', group: 'Trade', n: 22271, rmse: 0.7727, r2: 0.3922},
  {dimension: 'PSU size', group: 'Small', n: 33500, rmse: 0.6348, r2: 0.6011},
  {dimension: 'PSU size', group: 'Mid', n: 33500, rmse: 0.6710, r2: 0.5293},
  {dimension: 'PSU size', group: 'Large', n: 33500, rmse: 0.6108, r2: 0.5989},
  {dimension: 'Weight tertile', group: 'Low', n: 33527, rmse: 0.7069, r2: 0.4562},
  {dimension: 'Weight tertile', group: 'Mid', n: 33478, rmse: 0.6681, r2: 0.5060},
  {dimension: 'Weight tertile', group: 'High', n: 33495, rmse: 0.6288, r2: 0.5957}
];

const wlsRows = [
  {term: 'Constant', beta: 7.7067, se: 0.0837, lo: 7.5427, hi: 7.8706},
  {term: 'Urban', beta: 0.3419, se: 0.0130, lo: 0.3164, hi: 0.3673},
  {term: 'Trade', beta: 0.2442, se: 0.0165, lo: 0.2118, hi: 0.2767},
  {term: 'Other services', beta: 0.1812, se: 0.0140, lo: 0.1537, hi: 0.2088},
  {term: 'Asinh assets owned', beta: 0.1056, se: 0.0044, lo: 0.0969, hi: 0.1142},
  {term: 'Female worker share', beta: -0.9029, se: 0.0132, lo: -0.9288, hi: -0.8771},
  {term: 'Log years', beta: 0.4054, se: 0.0322, lo: 0.3423, hi: 0.4685}
];

const images = [
  ['Model comparison', 'figures/F1_model_comparison.png', 'Saved model-comparison figure.'],
  ['Target and weight distribution', 'experiments/A00_audits_validation/AUD03/target_weight_hist.png', 'Historical target/weight distribution diagnostic.'],
  ['Feature-group ablation', 'experiments/E05_feature_ablation/E05a/drop_group_delta.png', 'Change in validation error after feature-group removal.'],
  ['Partial dependence', 'experiments/E09_explainability/E09a/pdp_top_numeric.png', 'Partial-dependence plots for selected numerical predictors.'],
  ['ALE and ICE', 'experiments/E09_explainability/E09b/ale_ice_top_numeric.png', 'Accumulated local effects and individual conditional expectation.'],
  ['Learning curve', 'experiments/E12_additional_experiments/E12a/learning_curve.png', 'HGB learning curve.'],
  ['Residual diagnostics', 'experiments/E12_additional_experiments/E12c/residual_diagnostics.png', 'Saved residual diagnostics.'],
  ['Absolute-error distribution', 'experiments/E21_residual_analysis/E21_absolute_error_histogram.png', 'Error-distribution diagnostic.'],
  ['Residual distribution', 'experiments/E21_residual_analysis/E21_residual_histogram.png', 'Residual histogram.'],
  ['Error by target decile', 'experiments/E21_residual_analysis/E21_rmse_by_target_decile.png', 'RMSE by target decile; inspect its saved definition before interpreting.'],
  ['Extreme observed vs predicted', 'experiments/E22_extreme_error_profiles/E22_extreme_observed_predicted.png', 'Extreme-error profile.'],
  ['Extreme vs remaining errors', 'experiments/E22_extreme_error_profiles/E22_extreme_vs_rest_error_distribution.png', 'Extreme-error distribution comparison.'],
  ['Target vs absolute error', 'experiments/E23_extreme_observation_audit/E23_target_vs_absolute_error.png', 'Extreme-observation audit.'],
  ['Weight vs absolute error', 'experiments/E23_extreme_observation_audit/E23_weight_vs_absolute_error.png', 'Weight/error diagnostic.']
];

function nfmt(value, digits = 4) {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : String(value);
}

function countfmt(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toLocaleString('en-IN') : '—';
}

function rowsOf(value) {
  if (Array.isArray(value)) return value;
  if (value && Array.isArray(value.data)) return value.data;
  if (value && Array.isArray(value.rows)) return value.rows;
  return [];
}

function DataTable({rows, columns, limit = 30}) {
  const list = rowsOf(rows);
  if (!list.length) return <div className="rc-empty">No saved table is available for this experiment.</div>;

  const cols = columns || Object.keys(list[0]);
  return (
    <div className="rc-table-wrap">
      <table className="rc-table">
        <thead><tr>{cols.map(c => <th key={c}>{c.replaceAll('_', ' ')}</th>)}</tr></thead>
        <tbody>
          {list.slice(0, limit).map((row, i) => (
            <tr key={i}>
              {cols.map(c => {
                const v = row[c];
                const shown = typeof v === 'number'
                  ? (Math.abs(v) >= 1000 ? countfmt(v) : nfmt(v, 4))
                  : (v === null || v === undefined || v === '' ? '—' : String(v));
                return <td key={c}>{shown}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {list.length > limit && <p className="rc-muted">Showing {limit} of {list.length} saved rows.</p>}
    </div>
  );
}

function MetricCard({label, value, note}) {
  return <div className="rc-metric"><small>{label}</small><strong>{value}</strong>{note && <span>{note}</span>}</div>;
}

function Panel({title, subtitle, children, right}) {
  return (
    <section className="rc-panel">
      <div className="rc-panel-head">
        <div>{title && <h3>{title}</h3>}{subtitle && <p>{subtitle}</p>}</div>
        {right}
      </div>
      {children}
    </section>
  );
}

function FigureCard({item}) {
  const [failed, setFailed] = useState(false);
  const [name, path, description] = item;
  return (
    <article className="rc-figure">
      <div className="rc-figure-image">
        {!failed
          ? <img src={FIG_ROOT + path} alt={name} loading="lazy" onError={() => setFailed(true)}/>
          : <div className="rc-empty">Figure unavailable: {path}</div>}
      </div>
      <div className="rc-figure-caption"><strong>{name}</strong><p>{description}</p></div>
    </article>
  );
}

export default function ResearchCommandCenter({onOpenModel}) {
  const [page, setPage] = useState('overview');
  const [data, setData] = useState({});
  const [loading, setLoading] = useState(true);
  const [loadedAt, setLoadedAt] = useState('');

  useEffect(() => {
    let active = true;
    async function load() {
      const result = {};
      await Promise.all(Object.entries(ASSETS).map(async ([key, path]) => {
        try {
          const response = await fetch(DATA_ROOT + path);
          if (!response.ok) return;
          result[key] = await response.json();
        } catch {
          // Optional artifacts remain unavailable without blocking the page.
        }
      }));
      if (active) {
        setData(result);
        setLoadedAt(new Date().toLocaleString());
        setLoading(false);
      }
    }
    load();
    return () => { active = false; };
  }, []);

  const individualImportance = useMemo(() => {
    const r = rowsOf(data.featurePermutation)
      .map(x => ({
        feature: x.group || x.feature || x.variable || 'Unknown',
        score: Number(x.importance ?? x.score)
      }))
      .filter(x => Number.isFinite(x.score))
      .sort((a,b) => b.score-a.score)
      .slice(0, 12)
      .reverse();
    return r.length ? r : [
      {feature:'hours_per_day_218',score:0.080390},
      {feature:'nss_region',score:0.074066},
      {feature:'asinh_inventory',score:0.070364},
      {feature:'nic2',score:0.066472},
      {feature:'female_worker_share',score:0.053805},
      {feature:'asinh_assets_owned',score:0.030098},
      {feature:'asinh_land',score:0.022312},
      {feature:'part_time_share',score:0.017055}
    ].reverse();
  }, [data.featurePermutation]);

  const registryRows = rowsOf(data.registry);
  const mappingRows = rowsOf(data.variableAudit);

  const test = data.testResults?.metrics || {};
  const params = data.frozenConfig?.params || {
    learning_rate: 0.03,
    max_leaf_nodes: 63,
    min_samples_leaf: 200,
    l2_regularization: 10,
    max_iter: 400
  };

  const tab = PAGES.find(x => x[0] === page);
  const PageIcon = tab?.[2] || Activity;

  return (
    <div className="research-command">
      <header className="rc-hero">
        <div className="rc-kicker">PRODUCTIVITY ATLAS / ASUSE RESEARCH WORKSPACE</div>
        <h1>Research Command Centre</h1>
        <p>
          A complete evidence-led view of the ASUSE 2023–24 enterprise
          productivity study — from survey data engineering and algorithms
          to validation, explainability, robustness and live inference.
        </p>
        <div className="rc-hero-meta">
          <span><Database size={14}/> ASUSE 2023–24</span>
          <span><Brain size={14}/> Histogram Gradient Boosting</span>
          <span><ShieldCheck size={14}/> Frozen final evaluation</span>
        </div>
      </header>

      <nav className="rc-tabs">
        {PAGES.map(([id, label, Icon]) => (
          <button key={id} className={page === id ? 'active' : ''} onClick={() => setPage(id)}>
            <Icon size={15}/>{label}
          </button>
        ))}
      </nav>

      <div className="rc-page-title">
        <div>
          <div className="rc-kicker">RESEARCH MODULE</div>
          <h2>{tab?.[1]}</h2>
        </div>
        <span className="rc-loaded">{loading ? 'Loading saved evidence…' : `Evidence loaded · ${loadedAt}`}</span>
      </div>

      {page === 'overview' && <>
        <div className="rc-kpis">
          <MetricCard label="Final weighted RMSE" value={nfmt(test.test_wRMSE ?? 0.6343965)} note="Frozen test evaluation"/>
          <MetricCard label="Final weighted R²" value={nfmt(test.test_wR2 ?? 0.5758606)} note="Frozen test evaluation"/>
          <MetricCard label="Test establishments" value={countfmt(data.testResults?.n_test ?? 100738)} note="Recorded FIN01"/>
          <MetricCard label="Test PSUs" value={countfmt(data.testResults?.n_test_psus ?? 3317)} note="Recorded FIN01"/>
        </div>
        <div className="rc-two">
          <Panel title="Research question" subtitle="What this study investigates">
            <p>
              How accurately can questionnaire-derived establishment
              characteristics predict transformed monthly gross value added
              per worker for eligible market establishments, and how well
              does predictive performance generalise to PSUs not represented
              in model fitting?
            </p>
            <p className="rc-muted">
              This is a predictive and descriptive/associational study.
              It does not identify causal effects.
            </p>
          </Panel>
          <Panel title="Selected research model" subtitle="Frozen final model artifact">
            <div className="rc-model-banner"><Brain size={28}/><div><strong>Histogram Gradient Boosting Regressor</strong><small>scikit-learn pipeline · 41 predictors</small></div></div>
            <div className="rc-mini-grid">
              <div><small>Learning rate</small><b>0.03</b></div>
              <div><small>Leaf nodes</small><b>63</b></div>
              <div><small>Min. leaf samples</small><b>200</b></div>
              <div><small>Iterations</small><b>400</b></div>
            </div>
          </Panel>
        </div>
        <Panel title="What this research contributes" subtitle="Methodological and empirical contribution, not a new algorithm">
          <div className="rc-cards">
            {[
              ['16-level data integration','Source architecture, record-grain checks and documented analytical lineage.'],
              ['Leakage safeguards','Explicit exclusions for target-derived and denominator-coupled variables.'],
              ['Cluster-aware evaluation','PSU-disjoint training, validation and historical test partitions.'],
              ['Model comparison','Baselines, regularised linear models and tree-based learners.'],
              ['Explainability and ablation','Permutation importance, feature groups and response diagnostics.'],
              ['Robustness and audit','Subgroups, missingness, region transfer, uncertainty and limitations.']
            ].map(([a,b]) => <div className="rc-card" key={a}><strong>{a}</strong><p>{b}</p></div>)}
          </div>
        </Panel>
        <Panel title="Official survey count versus historical modelling sample" subtitle="These are separate historical quantities; reconciliation remains unresolved.">
          <div className="rc-kpis rc-kpis-4">
            <MetricCard label="Official establishments" value="498,024" note="MoSPI ASUSE 2023–24"/>
            <MetricCard label="Official FSUs" value="16,842"/>
            <MetricCard label="Historical model sample" value="504,304"/>
            <MetricCard label="Constructed model PSUs" value="16,584"/>
          </div>
          <div className="rc-warning"><AlertTriangle size={18}/><p>The historical analytical sample exceeds the official establishment count by 6,280, while the constructed PSU count is 258 below the official FSU count. The source handoff flags both differences as unresolved. Do not treat the quantities as reconciled.</p></div>
        </Panel>
      </>}

      {page === 'research' && <>
        <Panel title="Research motivation" subtitle="Productivity heterogeneity in India's unincorporated sector">
          <p>Unincorporated enterprises differ in activity, geography, operating scale, workforce composition, financial resources and technology access. The study investigates whether these observable characteristics can support establishment-level prediction of transformed monthly GVA per worker.</p>
          <p>The outcome is the inverse-hyperbolic-sine transformed productivity measure. The study retains predictive and associational language and does not claim causal identification.</p>
        </Panel>
        <Panel title="Research questions">
          <ol className="rc-ordered">
            <li>How accurately can productivity be predicted for establishments in PSUs absent from model fitting?</li>
            <li>How do baselines, regularised linear models, spline models and tree-based learners compare?</li>
            <li>How much predictive information is carried by establishment, workforce, finance, capital and ICT groups?</li>
            <li>How does predictive performance vary by location, activity, PSU size, weight groups and region?</li>
            <li>What do bootstrap intervals, residual diagnostics and prediction-interval checks establish — and what do they not establish?</li>
            <li>How sensitive are results to weighting, missingness, feature groups, sample restrictions and split strategy?</li>
          </ol>
        </Panel>
        <Panel title="Research positioning" subtitle="How to describe the contribution without overclaiming">
          <div className="rc-cards">
            <div className="rc-card"><strong>Prior literature</strong><p>Prior Indian informal-sector and ASUSE research already examines productivity, investment, ICT, gender and enterprise characteristics.</p></div>
            <div className="rc-card"><strong>Closest ASUSE comparator</strong><p>Samaddar and Srivastava (2025) study the productivity–investment nexus using ASUSE 2023–24 and weighted econometric analysis.</p></div>
            <div className="rc-card"><strong>Defensible distinction</strong><p>This project emphasises PSU-held-out prediction, model-family comparison, feature-group ablation, explainability, subgroup error analysis and reproducible evidence packaging.</p></div>
          </div>
          <div className="rc-warning"><AlertTriangle size={18}/><p>Do not claim “better than everyone”, “state of the art”, “first study” or superiority over all published research. External studies use different outcomes, populations, estimands and validation protocols. Our defensible comparison is among the candidates evaluated within the recorded project experiments.</p></div>
        </Panel>
      </>}

      {page === 'data' && <>
        <Panel title="Dataset profile" subtitle="ASUSE 2023–24 · Annual Survey of Unincorporated Sector Enterprises">
          <div className="rc-kpis rc-kpis-4">
            <MetricCard label="Official establishments" value="498,024"/>
            <MetricCard label="Official FSUs" value="16,842"/>
            <MetricCard label="Source levels" value="16"/>
            <MetricCard label="Modelling checkpoint rows" value="523,775" note="Historical record"/>
          </div>
          <p className="rc-muted">The source architecture contains establishment-grain and item-grain files. File-row counts below are historical inventory counts, not unique establishments and must not be summed as a sample size.</p>
          <DataTable rows={levels.map(x=>({level:x[0],block:x[1],historical_file_rows:x[2],grain_note:x[3]}))}/>
        </Panel>
        <Panel title="Historical analytical sample flow" subtitle="Do not force these distinct snapshots into equality">
          <DataTable rows={[
            {stage:'Official surveyed establishments',count:498024,status:'Official benchmark'},
            {stage:'Level 1 historical raw rows',count:537199,status:'File rows'},
            {stage:'After survey-code filters',count:524105,status:'Historical selection'},
            {stage:'After status-code filters',count:523775,status:'Historical checkpoint count'},
            {stage:'Historical market population',count:520932,status:'Historical snapshot'},
            {stage:'Later v5 productivity sample',count:504304,status:'Historical model sample'},
            {stage:'Training records',count:303066,status:'9,950 PSUs'},
            {stage:'Validation records',count:100500,status:'3,317 PSUs'},
            {stage:'Test records',count:100738,status:'3,317 PSUs; FIN01 consumed'}
          ]}/>
        </Panel>
        <Panel title="Target, weights and split design">
          <div className="rc-two">
            <div className="rc-card"><strong>Target specification</strong><p><code>asinh_gva_per_worker</code></p><p className="rc-muted">Historical specification: asinh of stored official GVA divided by reference-period months and average workers. Source-level period and denominator mappings require verification.</p></div>
            <div className="rc-card"><strong>Survey weighting</strong><p>Recorded modelling weight: <code>MLT / 100</code>.</p><p className="rc-muted">Weighting in model fitting and weighting in scoring are separate decisions. The project reports both weighted and unweighted metrics.</p></div>
          </div>
          <div className="rc-card"><strong>PSU split</strong><p>Historical seed 42 · 60% / 20% / 20% PSU allocation.</p><p>Training: 9,950 PSUs · Validation: 3,317 PSUs · Test: 3,317 PSUs.</p></div>
          <div className="rc-warning"><AlertTriangle size={18}/><p>Constructed PSU identifiers do not yet reconcile to the official FSU count. The persisted split map and full raw source files were not available for independent row-level revalidation in the dashboard export.</p></div>
        </Panel>
      </>}

      {page === 'features' && <>
        <Panel title="The 41-feature model schema" subtitle="Five conceptual feature groups · 11 categorical and 30 numerical features">
          <div className="rc-kpis rc-kpis-4">
            <MetricCard label="Total features" value="41"/>
            <MetricCard label="Categorical" value="11"/>
            <MetricCard label="Numerical / flags" value="30"/>
            <MetricCard label="Feature groups" value="5"/>
          </div>
          {featureGroups.map(group => (
            <div className="rc-feature-group" key={group.name}>
              <div className="rc-feature-title"><strong>{group.name}</strong><span>{group.count} features</span></div>
              <div className="rc-chips">{group.features.map(f=><code key={f}>{f}</code>)}</div>
            </div>
          ))}
        </Panel>
        <Panel title="Target leakage safeguards" subtitle="Excluded from the primary 41-feature model">
          <div className="rc-chips">
            {['gva_official','output_official','gva_per_worker_monthly','asinh_gva_per_worker','output_per_worker_monthly','workers_total','period_months','capital_intensity','closed_days_266','acct_months_267'].map(x=><code className="rc-danger-chip" key={x}>{x}</code>)}
          </div>
          <p className="rc-muted">Denominator-coupled variables such as log_workers and capital_per_worker_asinh were confined to separately labelled sensitivity analyses, not the primary model.</p>
        </Panel>
        <Panel title="Feature mapping and data-quality status" subtitle="Source dictionary verification is not complete for every constructed field">
          <DataTable rows={mappingRows} limit={53}/>
          <div className="rc-warning"><AlertTriangle size={18}/><p>Mappings including ownership_204, inventory aggregation and ICT variables require questionnaire/layout confirmation. Numeric category codes should not be given descriptive labels unless the official codebook verifies them.</p></div>
        </Panel>
      </>}

      {page === 'methods' && <>
        <Panel title="End-to-end analytical workflow">
          <div className="rc-flow">
            {['Official ASUSE levels and documentation','Record-grain, key and duplicate audits','Target, sample and weight construction','Feature engineering and leakage exclusions','PSU-disjoint train / validation / test split','Baseline and algorithm comparison','Grouped model selection and robustness','Final model freeze and one-time test evaluation','Explainability, diagnostics and dashboard'].map((x,i)=><div className="rc-flow-step" key={x}><b>{String(i+1).padStart(2,'0')}</b><span>{x}</span></div>)}
          </div>
        </Panel>
        <Panel title="Algorithms and model families" subtitle="Separate formal selection from later exploratory comparisons">
          <div className="rc-alg-grid">
            {[
              ['Weighted mean and group means','Baseline estimators'],
              ['Ridge Regression','Regularised linear benchmark'],
              ['Lasso','L1 regularisation; convergence warnings recorded'],
              ['Elastic Net','Combined L1/L2 regularisation'],
              ['Histogram Gradient Boosting','Selected final model'],
              ['Random Forest','Exploratory tree ensemble'],
              ['Extra Trees','Exploratory randomised tree ensemble'],
              ['XGBoost','Separate exploratory benchmark and SHAP model'],
              ['Spline-expanded Ridge','Exploratory nonlinear benchmark']
            ].map(([a,b])=><div className="rc-card" key={a}><strong>{a}</strong><p>{b}</p></div>)}
          </div>
          <div className="rc-warning"><AlertTriangle size={18}/><p>CatBoost was unavailable and EBM results are not recorded. Formal E07a model selection compared Ridge, Lasso and HGB only. Random Forest, Extra Trees, XGBoost and spline results belong to separate exploratory protocols and should not be portrayed as an equal-budget exhaustive competition.</p></div>
        </Panel>
        <Panel title="Preprocessing and evaluation">
          <ul className="rc-list">
            <li>Categorical fields are converted to string representation and ordinal encoded for the HGB pipeline.</li>
            <li>Unknown categorical values use the encoder's configured unknown value; numeric missing values are handled by the fitted HGB pipeline.</li>
            <li>Linear-model pipelines use one-hot encoding, imputation and missingness indicators fitted within training folds.</li>
            <li>Weights are used for weighted fitting in the frozen final model; weighted and unweighted evaluation metrics are reported separately.</li>
            <li>PSU-grouped validation is used for the main split and formal grouped cross-validation.</li>
          </ul>
        </Panel>
      </>}

      {page === 'model' && <>
        <Panel title="Formal model selection · E07a" subtitle="Five-fold PSU-grouped cross-validation on training PSUs">
          <div className="rc-kpis rc-kpis-3">
            <MetricCard label="HGB grouped-CV weighted RMSE" value="0.6913"/>
            <MetricCard label="HGB validation weighted RMSE" value="0.6399"/>
            <MetricCard label="HGB validation weighted R²" value="0.5779"/>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={formalSelection} margin={{top:10,right:25,left:10,bottom:20}}>
              <CartesianGrid strokeDasharray="3 3" vertical={false}/>
              <XAxis dataKey="model" tick={{fontSize:11}}/>
              <YAxis domain={[0,0.8]}/>
              <Tooltip formatter={v=>nfmt(v)}/>
              <Bar dataKey="cv" name="Grouped CV weighted RMSE" fill="#87916b" radius={[5,5,0,0]}/>
            </BarChart>
          </ResponsiveContainer>
          <DataTable rows={formalSelection.map(x=>({model:x.model,grouped_cv_wRMSE:x.cv,validation_wRMSE:x.validation,validation_wR2:x.r2,validation_wMAE:x.mae}))}/>
          <p className="rc-muted">Grouped-CV scores and full validation scores use different training/fold sizes and must not be interpreted as the same evaluation quantity. E07a was single-level grouped CV, not nested CV.</p>
        </Panel>
        <Panel title="Frozen final HGB configuration" subtitle="The saved final model uses all 41 features">
          <div className="rc-param-grid">
            {Object.entries(params).map(([key,value])=><div className="rc-param" key={key}><small>{key.replaceAll('_',' ')}</small><strong>{String(value)}</strong></div>)}
            <div className="rc-param"><small>Feature set</small><strong>All 41</strong></div>
            <div className="rc-param"><small>Random seed</small><strong>42</strong></div>
            <div className="rc-param"><small>Weighted fit</small><strong>True</strong></div>
          </div>
          <div className="rc-warning"><AlertTriangle size={18}/><p>The frozen configuration records cap=150,000, but the helper's HGB cap logic did not clearly apply this cap. The effective E07a HGB training-row count remains unresolved. HGB's internal early-stopping validation was random-row based rather than PSU-grouped.</p></div>
        </Panel>
        <Panel title="Model file and runtime">
          <div className="rc-two">
            <div className="rc-card"><strong>Saved artifact</strong><p><code>final_model.joblib</code></p><p className="rc-muted">Pipeline: ColumnTransformer + HistGradientBoostingRegressor.</p></div>
            <div className="rc-card"><strong>Compatibility</strong><p>scikit-learn 1.6.1</p><p className="rc-muted">The dashboard API verifies the model SHA-256 before loading.</p></div>
          </div>
          <p className="rc-hash">SHA-256: f2579a74e434126a0c63ebcb8aa4a784a3380687b120560e321b8fa15a9fd97b</p>
          <button className="rc-primary" onClick={onOpenModel}>Open live ASUSE prediction studio <ArrowRight size={16}/></button>
        </Panel>
      </>}

      {page === 'results' && <>
        <Panel title="Frozen final test evaluation · FIN01" subtitle="Historical recorded metrics · test set consumed once and read-only">
          <div className="rc-kpis">
            {finalMetrics.map(([label,value])=><MetricCard key={label} label={label} value={value}/>)}
          </div>
          <div className="rc-two">
            <div className="rc-card"><strong>Weighted RMSE bootstrap interval</strong><h2>0.6032 – 0.6660</h2><p>PSU-cluster percentile interval · 200 replicates.</p></div>
            <div className="rc-card"><strong>Weighted MAE bootstrap interval</strong><h2>0.4088 – 0.4272</h2><p>PSU-cluster percentile interval · 200 replicates.</p></div>
          </div>
          <div className="rc-warning"><AlertTriangle size={18}/><p>These are PSU-cluster bootstrap percentile intervals with predictions held fixed. They are not design-based confidence intervals and do not include model-refitting uncertainty.</p></div>
        </Panel>
        <Panel title="Formal model-selection comparison" subtitle="E07a · matching formal selection protocol">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={formalSelection} margin={{top:10,right:25,left:10,bottom:20}}>
              <CartesianGrid strokeDasharray="3 3" vertical={false}/>
              <XAxis dataKey="model" tick={{fontSize:11}}/>
              <YAxis domain={[0,0.8]}/>
              <Tooltip formatter={v=>nfmt(v)}/>
              <Bar dataKey="validation" name="Validation weighted RMSE" fill="#68744b" radius={[5,5,0,0]}/>
            </BarChart>
          </ResponsiveContainer>
          <p><strong>Within E07a:</strong> HGB's validation weighted RMSE of 0.6399 was approximately 9.3% lower than Ridge's 0.7054 under this recorded comparison.</p>
          <p className="rc-muted">This is an internal candidate comparison, not proof that HGB beats all algorithms or published studies.</p>
        </Panel>
        <Panel title="Broader E02a comparison" subtitle="Earlier default model comparison; distinct from formal E07a selection">
          <DataTable rows={rowsOf(data.modelComparison)} limit={20}/>
          <p className="rc-muted">This table contains weighted and unweighted fit modes. In E02a, unweighted HGB had a slightly lower weighted validation RMSE than weighted HGB. Do not state that weighted fitting improves every result.</p>
        </Panel>
        <Panel title="Baseline comparison · E01" subtitle="Weighted validation RMSE on the transformed outcome">
          <DataTable rows={rowsOf(data.baselines)} limit={20}/>
          <p className="rc-muted">The baseline experiment is presented separately from the formal final model-selection protocol.</p>
        </Panel>
      </>}

      {page === 'ablation' && <>
        <Panel title="Feature-group removal" subtitle="E05a · higher RMSE after removal indicates incremental predictive information in that fitted specification">
          <ResponsiveContainer width="100%" height={330}>
            <BarChart data={ablationRows} layout="vertical" margin={{left:15,right:30,top:5,bottom:5}}>
              <CartesianGrid strokeDasharray="3 3" horizontal={false}/>
              <XAxis type="number" domain={[0,0.85]}/>
              <YAxis type="category" dataKey="group" width={145} tick={{fontSize:11}}/>
              <Tooltip formatter={v=>nfmt(v)}/>
              <Bar dataKey="score" name="Validation weighted RMSE" fill="#68744b" radius={[0,5,5,0]}/>
            </BarChart>
          </ResponsiveContainer>
          <DataTable rows={ablationRows.map(x=>({specification:x.group,validation_wRMSE:x.score,delta_vs_full:x.delta}))}/>
          <p className="rc-muted">The ICT drop-group increase is very small and its paired PSU-bootstrap interval includes zero. This is conditional predictive contribution, not evidence of no economic or causal importance.</p>
        </Panel>
        <Panel title="Cumulative feature-group addition" subtitle="Recorded sequence from the feature-group analysis">
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={cumulativeRows} margin={{top:10,right:25,left:10,bottom:25}}>
              <CartesianGrid strokeDasharray="3 3"/>
              <XAxis dataKey="step" tick={{fontSize:10}} angle={-12} textAnchor="end" height={60}/>
              <YAxis domain={[0.62,0.72]}/>
              <Tooltip formatter={v=>nfmt(v)}/>
              <Line type="monotone" dataKey="score" name="Weighted RMSE" stroke="#68744b" strokeWidth={3} dot={{r:5}}/>
            </LineChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Pairwise ablation results" subtitle="Saved T3b experiment output">
          <DataTable rows={rowsOf(data.pairwiseAblation)} limit={20}/>
        </Panel>
        <Panel title="Feature-engineering sensitivity" subtitle="T8 · base versus base + feature engineering">
          <DataTable rows={rowsOf(data.featureEngineering)} limit={20}/>
          <p className="rc-muted">Negative delta versus base means lower validation weighted RMSE in that recorded comparison. Interval columns are reproduced from the saved table.</p>
        </Panel>
      </>}

      {page === 'explain' && <>
        <Panel title="Group permutation importance" subtitle="E09a · increase in validation weighted RMSE after group permutation">
          <ResponsiveContainer width="100%" height={320}>
            <BarChart data={groupImportanceRows} layout="vertical" margin={{left:15,right:25,top:5,bottom:5}}>
              <CartesianGrid strokeDasharray="3 3" horizontal={false}/>
              <XAxis type="number"/>
              <YAxis type="category" dataKey="group" width={120}/>
              <Tooltip formatter={v=>nfmt(v)}/>
              <Bar dataKey="score" name="Increase in weighted RMSE" fill="#87916b" radius={[0,5,5,0]}/>
            </BarChart>
          </ResponsiveContainer>
          <p className="rc-muted">Establishment, capital and workforce formed the leading trio in this saved model-specific analysis. Importance is not causality.</p>
          <DataTable rows={rowsOf(data.groupPermutation)} limit={15}/>
        </Panel>
        <Panel title="Individual permutation importance" subtitle="E09a · top recorded features">
          <ResponsiveContainer width="100%" height={370}>
            <BarChart data={individualImportance} layout="vertical" margin={{left:15,right:30,top:5,bottom:5}}>
              <CartesianGrid strokeDasharray="3 3" horizontal={false}/>
              <XAxis type="number"/>
              <YAxis type="category" dataKey="feature" width={180} tick={{fontSize:10}}/>
              <Tooltip formatter={v=>nfmt(v,5)}/>
              <Bar dataKey="score" name="Permutation importance" fill="#68744b" radius={[0,5,5,0]}/>
            </BarChart>
          </ResponsiveContainer>
          <p className="rc-muted">Examples include operating hours, NSS region, inventory, NIC-2 industry and female-worker share. These scores depend on the evaluated model and validation setup.</p>
        </Panel>
        <Panel title="Importance stability" subtitle="E09b">
          <div className="rc-kpis rc-kpis-3">
            <MetricCard label="Mean pairwise Spearman correlation" value="0.967"/>
            <MetricCard label="Seeds" value="3"/>
            <MetricCard label="PSU folds" value="3"/>
          </div>
          <DataTable rows={rowsOf(data.importanceStability)} limit={20}/>
          <DataTable rows={rowsOf(data.importanceCorrelation)} limit={20}/>
        </Panel>
        <Panel title="Saved response-shape figures">
          <div className="rc-fig-grid">
            {images.filter(x=>['experiments/E09_explainability/E09a/pdp_top_numeric.png','experiments/E09_explainability/E09b/ale_ice_top_numeric.png'].includes(x[1])).map(x=><FigureCard key={x[1]} item={x}/>)}
          </div>
          <div className="rc-warning"><AlertTriangle size={18}/><p>PDP, ALE and ICE describe fitted response patterns, not interventions or causal effects. The TreeSHAP results in the research handoff belong to a separate XGBoost model, not the final HGB model.</p></div>
        </Panel>
      </>}

      {page === 'robust' && <>
        <Panel title="Subgroup model performance" subtitle="E08a · validation diagnostics">
          <ResponsiveContainer width="100%" height={340}>
            <BarChart data={subgroupRows} margin={{top:10,right:20,left:10,bottom:60}}>
              <CartesianGrid strokeDasharray="3 3" vertical={false}/>
              <XAxis dataKey="group" angle={-22} textAnchor="end" interval={0} height={75} tick={{fontSize:10}}/>
              <YAxis/>
              <Tooltip formatter={v=>nfmt(v)}/>
              <Bar dataKey="rmse" name="Weighted RMSE" fill="#68744b" radius={[5,5,0,0]}/>
            </BarChart>
          </ResponsiveContainer>
          <DataTable rows={subgroupRows}/>
          <p className="rc-muted">Differences are descriptive subgroup diagnostics. The saved study did not report formal tests of subgroup differences, and some category labels remain subject to mapping verification.</p>
        </Panel>
        <Panel title="Missing-data sensitivity · E13a" subtitle="Complete-case results use a smaller and different evaluation population">
          <DataTable rows={rowsOf(data.missingSpecs)} limit={20}/>
          <div className="rc-warning"><AlertTriangle size={18}/><p>ICT-depth missingness may reflect questionnaire routing. Missing ICT fields must not automatically be interpreted as zero or as non-adoption. Complete-case metrics are not directly comparable with full-sample metrics.</p></div>
        </Panel>
        <Panel title="Split-strategy diagnostic · E15a">
          <div className="rc-kpis rc-kpis-2">
            <MetricCard label="PSU-grouped weighted RMSE" value="0.6448"/>
            <MetricCard label="Random-row diagnostic weighted RMSE" value="0.6024"/>
          </div>
          <p>The random-row diagnostic was about 6.6% lower in weighted RMSE than the PSU-grouped diagnostic. This is consistent with optimistic performance when observations from the same PSU can appear on both sides of a split.</p>
          <p className="rc-muted">This is a development diagnostic, not FIN01 and not a direct quantified estimate of leakage.</p>
          <DataTable rows={rowsOf(data.splitComparison)} limit={20}/>
        </Panel>
        <Panel title="Regional generalisation · E16a">
          <div className="rc-kpis rc-kpis-3">
            <MetricCard label="Lowest reported leave-one-region-out RMSE" value="0.4268"/>
            <MetricCard label="Highest reported leave-one-region-out RMSE" value="1.6219"/>
            <MetricCard label="Mean region-block CV RMSE" value="0.6917"/>
          </div>
          <DataTable rows={rowsOf(data.regionResults)} limit={20}/>
          <DataTable rows={rowsOf(data.regionCV)} limit={20}/>
          <p className="rc-muted">Regional and region-block analyses are exploratory development stress tests, not the final test protocol.</p>
        </Panel>
        <Panel title="Other robustness and sensitivity artifacts">
          <DataTable rows={rowsOf(data.sensitivityResults)} limit={20}/>
          <DataTable rows={rowsOf(data.targetSensitivity)} limit={20}/>
        </Panel>
        <Panel title="Residual and extreme-error figures">
          <div className="rc-fig-grid">
            {images.filter(x=>/E12c|E21_|E22_|E23_/.test(x[1])).map(x=><FigureCard key={x[1]} item={x}/>)}
          </div>
        </Panel>
      </>}

      {page === 'statistics' && <>
        <Panel title="Weighted least-squares association analysis · E18a" subtitle="Separate associational analysis, not the prediction model">
          <p>The saved WLS analysis uses the transformed outcome and reports PSU-cluster-robust standard errors. The displayed coefficients are conditional associations from the historical analysis.</p>
          <DataTable rows={wlsRows.map(x=>({term:x.term,coefficient:x.beta,psu_cluster_robust_se:x.se,ci_95_lower:x.lo,ci_95_upper:x.hi}))}/>
          <div className="rc-warning"><AlertTriangle size={18}/><p>The full E18a formula, analytic sample size, covariate set, reference categories and covariance settings should be checked in the original experiment artifact before detailed economic interpretation. These standard errors are not full design-based survey variance estimates. Coefficients are not causal effects.</p></div>
        </Panel>
        <Panel title="Uncertainty intervals">
          <DataTable rows={rowsOf(data.intervals)} limit={20}/>
          <DataTable rows={rowsOf(data.intervalSummary)} limit={20}/>
          <p className="rc-muted">FIN01 intervals are PSU-cluster bootstrap percentile intervals using 200 resamples with predictions held fixed. They are not design-based confidence intervals.</p>
        </Panel>
        <Panel title="Metric definitions">
          <div className="rc-definition"><strong>Weighted RMSE</strong><code>sqrt(sum(weight × residual²) / sum(weight))</code></div>
          <div className="rc-definition"><strong>Weighted MAE</strong><code>sum(weight × absolute residual) / sum(weight)</code></div>
          <div className="rc-definition"><strong>Weighted R²</strong><code>1 − weighted residual sum of squares / weighted total sum of squares</code></div>
          <div className="rc-definition"><strong>Median absolute error</strong><span>Median of absolute prediction errors; weighted version uses survey weights to locate the weighted 50th percentile.</span></div>
          <p className="rc-muted">Metrics are reported on the transformed asinh target scale unless explicitly stated otherwise.</p>
        </Panel>
      </>}

      {page === 'audit' && <>
        <Panel title="Evidence inventory" subtitle="Files exported from the saved analysis workspace">
          <div className="rc-kpis rc-kpis-4">
            <MetricCard label="Paper tables" value={String(data.manifest?.tables?.length ?? 14)}/>
            <MetricCard label="Figure files" value={String(data.manifest?.figures?.length ?? 20)}/>
            <MetricCard label="Completed run folders" value="36"/>
            <MetricCard label="Research documents" value={String(data.manifest?.documents?.length ?? 5)}/>
          </div>
          <p className="rc-muted">The 36 completed folders include audits, environment checks, synthetic smoke tests and final freeze/test records; they are not 36 separate real-ASUSE modelling experiments.</p>
          <DataTable rows={registryRows.map(x=>({experiment_id:x.experiment_id,name:x.name,status:x.status,results_summary:x.results_summary,synthetic_data:x.synthetic_data}))} limit={50}/>
        </Panel>
        <Panel title="Open scientific verification items">
          <ul className="rc-list">
            <li>Official 498,024 establishments versus historical 504,304 model sample: difference of 6,280 remains unreconciled.</li>
            <li>Official 16,842 FSUs versus historical 16,584 constructed PSUs: difference of 258 remains unresolved.</li>
            <li>Reference-period mapping and worker-denominator semantics require source-level verification.</li>
            <li>Some variable mappings, including ownership, inventory and ICT, are not verified against the questionnaire/layout.</li>
            <li>HGB internal early stopping used a random row validation fraction rather than PSU-grouped validation.</li>
            <li>Formal selection was single-level grouped CV, not nested CV; HGB effective tuning sample cap is unresolved.</li>
            <li>Lasso convergence warnings were recorded; E04b was interrupted and should not be shown as a completed result.</li>
            <li>FIN01 is consumed and must remain read-only. Do not rerun or tune against the test set.</li>
          </ul>
        </Panel>
        <Panel title="Variable mapping audit">
          <DataTable rows={mappingRows} limit={53}/>
        </Panel>
        <Panel title="Research limitations">
          <div className="rc-cards">
            <div className="rc-card"><strong>Prediction, not causation</strong><p>Cross-sectional survey patterns do not identify intervention effects.</p></div>
            <div className="rc-card"><strong>Survey design</strong><p>PSU grouping and weights do not amount to complete design-based estimation.</p></div>
            <div className="rc-card"><strong>Transferability</strong><p>Performance can vary across activities and regions; later survey rounds require harmonisation and new validation.</p></div>
            <div className="rc-card"><strong>Reproducibility</strong><p>The dashboard displays retained historical evidence; the original raw files and persisted split map are not independently rebuilt here.</p></div>
          </div>
        </Panel>
        <Panel title="Synthetic validation is kept separate">
          <p>SMK experiments validate pipeline/software behaviour on designed synthetic data. Their metrics are not empirical ASUSE productivity results and are excluded from the real-ASUSE model-performance claims.</p>
        </Panel>
      </>}

      <footer className="rc-footer">
        <span>PRODUCTIVITY ATLAS · ASUSE 2023–24</span>
        <span>Research evidence workspace · historical outputs are labelled by experiment</span>
      </footer>
    </div>
  );
}
