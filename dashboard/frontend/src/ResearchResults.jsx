import React, { useEffect, useMemo, useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend
} from 'recharts';
import './ResearchResults.css';

const DATA_ROOT = `${import.meta.env.BASE_URL}research-data/`;
const IMAGE_ROOT = `${import.meta.env.BASE_URL}research-figures/`;

const FAMILY_NAMES = {
  hgb: 'Histogram Gradient Boosting',
  rf: 'Random Forest',
  et: 'Extra Trees',
  ridge: 'Ridge Regression',
  enet: 'Elastic Net',
  lasso: 'Lasso',
  spline: 'Spline Regression',
};

const FIGURES = [
  {
    file: 'F1_model_comparison.png',
    title: 'Model comparison',
    description: 'Recorded comparison of candidate model performance.',
  },
  {
    file: 'E12a_learning_curve.png',
    title: 'Learning curve',
    description: 'Training and validation behaviour as training data increases.',
  },
  {
    file: 'E12c_residual_diagnostics.png',
    title: 'Residual diagnostics',
    description: 'Diagnostics from the completed residual analysis.',
  },
  {
    file: 'E09a_pdp_top_numeric.png',
    title: 'Partial dependence',
    description: 'Partial dependence plots for selected numerical features.',
  },
  {
    file: 'E09b_ale_ice_top_numeric.png',
    title: 'ALE and ICE analysis',
    description: 'Accumulated local effects and individual conditional expectation.',
  },
  {
    file: 'E05a_drop_group_delta.png',
    title: 'Feature-group ablation',
    description: 'Recorded changes after dropping feature groups.',
  },
  {
    file: 'AUD03_target_weight_hist.png',
    title: 'Target and weight distribution',
    description: 'Distributional diagnostic from the research workflow.',
  },
];

function Metric({ label, value, note }) {
  return (
    <div className="rr-metric">
      <small>{label}</small>
      <strong>{value}</strong>
      {note && <span>{note}</span>}
    </div>
  );
}

function FigureCard({ figure }) {
  const [failed, setFailed] = useState(false);

  return (
    <article className="rr-figure">
      <div className="rr-figure-image">
        {!failed ? (
          <img
            src={IMAGE_ROOT + figure.file}
            alt={figure.title}
            loading="lazy"
            onError={() => setFailed(true)}
          />
        ) : (
          <div className="rr-image-missing">
            Figure could not be loaded: {figure.file}
          </div>
        )}
      </div>
      <div className="rr-figure-caption">
        <strong>{figure.title}</strong>
        <p>{figure.description}</p>
      </div>
    </article>
  );
}

export default function ResearchResults() {
  const [tables, setTables] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;

    async function loadTables() {
      try {
        const names = [
          'model_comparison.json',
          'feature_engineering.json',
          'feature_importance.json',
        ];

        const responses = await Promise.all(
          names.map((name) => fetch(DATA_ROOT + name))
        );

        for (const response of responses) {
          if (!response.ok) {
            throw new Error(
              `Could not load research data (${response.status}).`
            );
          }
        }

        const [models, engineering, importance] = await Promise.all(
          responses.map((response) => response.json())
        );

        if (active) {
          setTables({ models, engineering, importance });
        }
      } catch (err) {
        if (active) setError(err.message);
      } finally {
        if (active) setLoading(false);
      }
    }

    loadTables();

    return () => {
      active = false;
    };
  }, []);

  const modelRows = useMemo(() => {
    if (!tables) return [];

    return tables.models.map((row) => {
      const weighted =
        row.weighted_fit === true ||
        String(row.weighted_fit).toLowerCase() === 'true' ||
        String(row.weighted_fit) === '1';

      return {
        ...row,
        label: `${FAMILY_NAMES[row.family] || row.family} (${weighted ? 'weighted' : 'unweighted'} fit)`,
        val_wRMSE: Number(row.val_wRMSE),
        val_wMAE: Number(row.val_wMAE),
        val_wR2: Number(row.val_wR2),
      };
    }).sort((a, b) => a.val_wRMSE - b.val_wRMSE);
  }, [tables]);

  const importanceRows = useMemo(() => {
    if (!tables) return [];

    return tables.importance
      .map((row) => ({
        ...row,
        importance: Number(row.importance),
      }))
      .filter((row) => Number.isFinite(row.importance))
      .sort((a, b) => b.importance - a.importance)
      .slice(0, 12)
      .reverse();
  }, [tables]);

  const engineeringRows = useMemo(() => {
    if (!tables) return [];

    const grouped = new Map();

    for (const row of tables.engineering) {
      const entry = grouped.get(row.family) || {
        family: FAMILY_NAMES[row.family] || row.family,
      };

      if (row.features === 'base') {
        entry.base = Number(row.val_wRMSE);
      } else if (row.features === 'base+FE') {
        entry.engineered = Number(row.val_wRMSE);
        entry.delta = Number(row.delta_vs_base);
        entry.lo = Number(row.delta_lo);
        entry.hi = Number(row.delta_hi);
      }

      grouped.set(row.family, entry);
    }

    return Array.from(grouped.values()).filter(
      (row) => Number.isFinite(row.base) &&
               Number.isFinite(row.engineered)
    );
  }, [tables]);

  if (loading) {
    return (
      <section className="research-results">
        <div className="pagehead">
          <div className="sectionlabel">PRODUCTIVITY ATLAS / RESEARCH</div>
          <h1>Research Results</h1>
        </div>
        <div className="panel">Loading saved research results...</div>
      </section>
    );
  }

  if (error || !tables) {
    return (
      <section className="research-results">
        <div className="pagehead">
          <div className="sectionlabel">PRODUCTIVITY ATLAS / RESEARCH</div>
          <h1>Research Results</h1>
        </div>
        <div className="panel warning">
          <h3>Research data unavailable</h3>
          <p>{error || 'Could not load the research result tables.'}</p>
          <p className="muted">
            Check that the research-data JSON files are present in the
            frontend public directory.
          </p>
        </div>
      </section>
    );
  }

  return (
    <section className="research-results">
      <div className="pagehead">
        <div className="sectionlabel">PRODUCTIVITY ATLAS / RESEARCH EVIDENCE</div>
        <h1>Research Results</h1>
        <p>
          Explore the recorded model comparisons, feature-importance
          analysis, feature-engineering sensitivity and diagnostic
          visualizations from the ASUSE 2023–24 research workflow.
        </p>
      </div>

      <div className="rr-intro">
        <strong>Results provenance</strong>
        <p>
          The charts below are generated from saved experiment outputs.
          Validation experiments and the frozen final test evaluation
          are presented separately. These are predictive results, not
          causal estimates.
        </p>
      </div>

      <div className="rr-section-title">
        <div className="sectionlabel">EXPERIMENT E02a</div>
        <h2>Model comparison</h2>
        <p>
          Weighted validation RMSE across the recorded candidate models.
          Lower values indicate lower weighted validation error.
        </p>
      </div>

      <div className="panel rr-chart-panel">
        <div className="rr-chart-heading">
          <div>
            <h3>Weighted validation RMSE</h3>
            <p className="muted">
              Models are labelled by estimator and whether weighted fitting
              was used.
            </p>
          </div>
          <span className="rr-source">T2 · Model comparison</span>
        </div>

        <ResponsiveContainer width="100%" height={390}>
          <BarChart
            data={modelRows}
            layout="vertical"
            margin={{ top: 8, right: 28, left: 15, bottom: 8 }}
          >
            <CartesianGrid strokeDasharray="3 3" horizontal={false} />
            <XAxis
              type="number"
              domain={[0, 'auto']}
              tickFormatter={(v) => Number(v).toFixed(2)}
            />
            <YAxis
              type="category"
              dataKey="label"
              width={220}
              tick={{ fontSize: 11 }}
            />
            <Tooltip
              formatter={(value) => Number(value).toFixed(4)}
            />
            <Bar
              dataKey="val_wRMSE"
              name="Validation weighted RMSE"
              fill="#68744b"
              radius={[0, 5, 5, 0]}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="panel">
        <h3>Detailed validation comparison</h3>
        <div className="tablewrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Fit weighting</th>
                <th>Weighted RMSE</th>
                <th>Weighted MAE</th>
                <th>Weighted R²</th>
              </tr>
            </thead>
            <tbody>
              {modelRows.map((row, index) => (
                <tr key={`${row.family}-${row.weighted_fit}-${index}`}>
                  <td>{FAMILY_NAMES[row.family] || row.family}</td>
                  <td>
                    {String(row.weighted_fit).toLowerCase() === 'true' ||
                     String(row.weighted_fit) === '1'
                      ? 'Weighted'
                      : 'Unweighted'}
                  </td>
                  <td>{row.val_wRMSE.toFixed(4)}</td>
                  <td>{row.val_wMAE.toFixed(4)}</td>
                  <td>{row.val_wR2.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted">
          Source: completed E02a model comparison. This is a validation
          experiment, not the frozen final test evaluation.
        </p>
      </div>

      <div className="rr-section-title">
        <div className="sectionlabel">EXPERIMENT E09a</div>
        <h2>Feature importance</h2>
        <p>
          The highest-ranked features in the saved permutation-importance
          results, using weighted RMSE as the reported metric.
        </p>
      </div>

      <div className="panel rr-chart-panel">
        <div className="rr-chart-heading">
          <div>
            <h3>Top 12 feature scores</h3>
            <p className="muted">
              Ranked from the recorded feature permutation table.
            </p>
          </div>
          <span className="rr-source">E09a · wRMSE</span>
        </div>

        <ResponsiveContainer width="100%" height={390}>
          <BarChart
            data={importanceRows}
            layout="vertical"
            margin={{ top: 8, right: 28, left: 15, bottom: 8 }}
          >
            <CartesianGrid strokeDasharray="3 3" horizontal={false} />
            <XAxis type="number" />
            <YAxis
              type="category"
              dataKey="group"
              width={165}
              tick={{ fontSize: 11 }}
            />
            <Tooltip
              formatter={(value) => Number(value).toFixed(5)}
            />
            <Bar
              dataKey="importance"
              name="Permutation importance score"
              fill="#87916b"
              radius={[0, 5, 5, 0]}
            />
          </BarChart>
        </ResponsiveContainer>
        <p className="muted">
          These are experiment-specific permutation scores, not causal
          effects. Their interpretation is limited to the saved E09a
          evaluation setup.
        </p>
      </div>

      <div className="rr-section-title">
        <div className="sectionlabel">EXPERIMENT E14 / PAPER TABLE T8</div>
        <h2>Feature engineering sensitivity</h2>
        <p>
          Compare validation weighted RMSE before and after the addition
          of the recorded feature-engineering set.
        </p>
      </div>

      <div className="panel rr-chart-panel">
        <ResponsiveContainer width="100%" height={320}>
          <BarChart
            data={engineeringRows}
            margin={{ top: 12, right: 25, left: 8, bottom: 12 }}
          >
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="family" tick={{ fontSize: 11 }} />
            <YAxis
              domain={['auto', 'auto']}
              tickFormatter={(v) => Number(v).toFixed(3)}
            />
            <Tooltip
              formatter={(value) => Number(value).toFixed(4)}
            />
            <Legend />
            <Bar
              dataKey="base"
              name="Base features"
              fill="#a9ad9a"
              radius={[4, 4, 0, 0]}
            />
            <Bar
              dataKey="engineered"
              name="Base + feature engineering"
              fill="#68744b"
              radius={[4, 4, 0, 0]}
            />
          </BarChart>
        </ResponsiveContainer>

        <div className="tablewrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Delta vs. base</th>
                <th>Lower interval</th>
                <th>Upper interval</th>
              </tr>
            </thead>
            <tbody>
              {engineeringRows.map((row) => (
                <tr key={row.family}>
                  <td>{row.family}</td>
                  <td>{Number.isFinite(row.delta) ? row.delta.toFixed(4) : '—'}</td>
                  <td>{Number.isFinite(row.lo) ? row.lo.toFixed(4) : '—'}</td>
                  <td>{Number.isFinite(row.hi) ? row.hi.toFixed(4) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="muted">
          Negative deltas indicate lower validation weighted RMSE relative
          to the corresponding base-feature model. Intervals are shown
          as recorded in T8.
        </p>
      </div>

      <div className="rr-section-title">
        <div className="sectionlabel">COMPLETED RESEARCH EXPERIMENTS</div>
        <h2>Research visualizations</h2>
        <p>
          Original figures generated during the completed analysis workflow.
        </p>
      </div>

      <div className="rr-figure-grid">
        {FIGURES.map((figure) => (
          <FigureCard key={figure.file} figure={figure} />
        ))}
      </div>

      <div className="panel warning">
        <h3>Interpretation note</h3>
        <p>
          Validation comparisons, permutation scores, partial dependence,
          ALE/ICE plots and residual diagnostics describe particular
          experiments and model specifications. They should not be treated
          as causal effects or automatically generalised to every enterprise.
          The final frozen test results are reported separately in the
          ASUSE Research Model section.
        </p>
      </div>
    </section>
  );
}
