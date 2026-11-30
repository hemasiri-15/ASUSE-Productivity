import React, { useEffect, useState } from 'react';
import { Activity, Brain, RefreshCw, ShieldCheck } from 'lucide-react';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const MISSING = '__MISSING__';

const LABELS = {
  broad_activity: 'Broad business activity',
  nic2: 'NIC-2 industry code',
  rural_urban: 'Rural / urban location',
  nss_region: 'NSS region code',
  location_212: 'Location category',
  ownership_204: 'Ownership category',
  education_205: 'Education category',
  social_group_207: 'Social group category',
  est_type: 'Establishment type',
  nature_operation_216: 'Nature of operation',
  bank_account_211: 'Bank account category',
  years_operation_214: 'Years in operation',
  months_operated_217: 'Months operated',
  hours_per_day_218: 'Operating hours per day',
  registered: 'Registration indicator',
  franchisee: 'Franchisee indicator',
  tech_course: 'Technical training indicator',
  female_worker_share: 'Female worker share',
  part_time_share: 'Part-time worker share',
  asinh_loans: 'Loans (asinh transformed)',
  asinh_interest: 'Interest (asinh transformed)',
  asinh_assets_owned: 'Owned assets (asinh transformed)',
  asinh_land: 'Land (asinh transformed)',
  asinh_inventory: 'Inventory (asinh transformed)',
  uses_computer: 'Uses a computer',
  uses_internet: 'Uses the internet',
  ict_use_count: 'ICT usage count',
};

function labelFor(feature) {
  if (LABELS[feature]) return LABELS[feature];

  const activity = feature.match(/^act_(\d+)$/);
  if (activity) return `Activity indicator ${activity[1]}`;

  return feature.replaceAll('_', ' ');
}

function createEmptyInputs(schema) {
  const result = {};

  for (const feature of schema.categorical_features || []) {
    result[feature] = MISSING;
  }

  for (const feature of schema.numeric_features || []) {
    result[feature] = '';
  }

  return result;
}

function MetricCard({ label, value, note }) {
  return (
    <div className="research-metric">
      <small>{label}</small>
      <strong>{value}</strong>
      {note && <span>{note}</span>}
    </div>
  );
}

export default function ResearchModel() {
  const [status, setStatus] = useState(null);
  const [inputs, setInputs] = useState({});
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');

  useEffect(() => {
    let active = true;

    async function loadModel() {
      try {
        const response = await fetch(`${API}/api/research-model/status`);
        const data = await response.json();

        if (!response.ok || !data.loaded) {
          throw new Error(data.error || 'Research model is unavailable.');
        }

        if (active) {
          setStatus(data);
          setInputs(createEmptyInputs(data));
        }
      } catch (err) {
        if (active) setError(err.message);
      } finally {
        if (active) setLoading(false);
      }
    }

    loadModel();

    return () => {
      active = false;
    };
  }, []);

  const categorical = status?.categorical_features || [];
  const numeric = status?.numeric_features || [];

  const isProvided = (feature) => {
    const value = inputs[feature];

    if (categorical.includes(feature)) {
      return value !== MISSING && value !== undefined;
    }

    return value !== undefined && value !== null && value !== '';
  };

  const providedCount = status
    ? status.features.filter(isProvided).length
    : 0;

  const updateInput = (feature, value) => {
    setInputs((previous) => ({
      ...previous,
      [feature]: value,
    }));
    setPrediction(null);
    setMessage('');
  };

  const resetInputs = () => {
    setInputs(createEmptyInputs(status));
    setPrediction(null);
    setError('');
    setMessage('Inputs reset.');
  };

  const makePrediction = async (event) => {
    event.preventDefault();
    setError('');
    setMessage('');
    setPrediction(null);

    if (providedCount === 0) {
      setError('Enter at least one feature before requesting a prediction.');
      return;
    }

    const payload = {};

    for (const feature of categorical) {
      payload[feature] =
        inputs[feature] === MISSING ? null : inputs[feature];
    }

    for (const feature of numeric) {
      const value = inputs[feature];

      if (value === '' || value === undefined || value === null) {
        payload[feature] = null;
      } else {
        const number = Number(value);

        if (!Number.isFinite(number)) {
          setError(`${labelFor(feature)} must be a valid finite number.`);
          return;
        }

        payload[feature] = number;
      }
    }

    setBusy(true);

    try {
      const response = await fetch(`${API}/api/research-model/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction request failed.');
      }

      setPrediction(data);
      setMessage(
        `${providedCount} of ${status.features.length} features supplied.`
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const renderCategoricalField = (feature) => {
    const options = status.categories?.[feature] || [];

    return (
      <label className="research-field" key={feature}>
        <span>{labelFor(feature)}</span>
        <small>{feature}</small>

        <select
          value={inputs[feature] ?? MISSING}
          onChange={(event) => updateInput(feature, event.target.value)}
        >
          <option value={MISSING}>Not provided / missing</option>

          {options.map((value, index) => (
            <option key={`${feature}-${index}`} value={value}>
              {value === ''
                ? '(Blank category observed in training)'
                : value}
            </option>
          ))}
        </select>
      </label>
    );
  };

  const renderNumericField = (feature) => (
    <label className="research-field" key={feature}>
      <span>{labelFor(feature)}</span>
      <small>{feature}</small>

      <input
        type="number"
        step="any"
        value={inputs[feature] ?? ''}
        placeholder="Leave blank if unavailable"
        onChange={(event) => updateInput(feature, event.target.value)}
      />
    </label>
  );

  if (loading) {
    return (
      <section className="research-page">
        <div className="panel">Loading the saved ASUSE research model...</div>
      </section>
    );
  }

  if (!status) {
    return (
      <section className="research-page">
        <div className="pagehead">
          <div className="sectionlabel">PRODUCTIVITY ATLAS / RESEARCH MODEL</div>
          <h1>ASUSE Research Model</h1>
        </div>

        <div className="panel warning">
          <h3>Research model unavailable</h3>
          <p>{error}</p>
          <p className="muted">
            Check that the FastAPI backend is running and its model artifact
            is available.
          </p>
          <button
            className="secondary"
            onClick={() => window.location.reload()}
          >
            <RefreshCw size={15} /> Retry
          </button>
        </div>
      </section>
    );
  }

  const metrics = status.test_metrics || {};
  const intervals = status.bootstrap_intervals || {};

  const operationalFeatures = numeric.filter(
    (feature) =>
      !feature.startsWith('asinh_') &&
      !['uses_computer', 'uses_internet', 'ict_use_count'].includes(feature)
  );

  const financialFeatures = numeric.filter((feature) =>
    feature.startsWith('asinh_')
  );

  const technologyFeatures = numeric.filter((feature) =>
    ['uses_computer', 'uses_internet', 'ict_use_count'].includes(feature)
  );

  return (
    <section className="research-page">
      <div className="pagehead">
        <div className="sectionlabel">
          PRODUCTIVITY ATLAS / FROZEN RESEARCH MODEL
        </div>
        <h1>ASUSE Research Model</h1>
        <p>
          Interactive inference using the final Histogram Gradient Boosting
          model developed from ASUSE 2023–24 research data.
        </p>
      </div>

      <div className="research-identity">
        <div className="research-identity-icon"><Brain size={25} /></div>
        <div>
          <h2>{status.model_name}</h2>
          <p>
            {status.estimator} · {status.scikit_learn_version} ·
            {' '}{status.features.length} input features
          </p>
        </div>
        <span className="research-ready">
          <span className="live-dot" /> Loaded
        </span>
      </div>

      <div className="research-section-heading">
        <div className="sectionlabel">RECORDED FINAL TEST PERFORMANCE</div>
        <p className="muted">
          These are the frozen research evaluation results, not metrics
          calculated from the current scenario.
        </p>
      </div>

      <div className="research-metrics">
        <MetricCard
          label="Weighted RMSE"
          value={metrics.test_wRMSE?.toFixed(4) ?? '—'}
          note="Lower is better"
        />
        <MetricCard
          label="Weighted MAE"
          value={metrics.test_wMAE?.toFixed(4) ?? '—'}
          note="Lower is better"
        />
        <MetricCard
          label="Weighted R²"
          value={metrics.test_wR2?.toFixed(4) ?? '—'}
          note="Explained variation"
        />
        <MetricCard
          label="Test observations"
          value={status.test_observations?.toLocaleString('en-IN') ?? '—'}
          note={`${status.test_psus?.toLocaleString('en-IN') ?? '—'} PSUs`}
        />
      </div>

      <div className="panel">
        <h3>Recorded bootstrap intervals</h3>
        <div className="research-intervals">
          <div>
            <small>Weighted RMSE</small>
            <strong>
              {intervals.wRMSE
                ? `${intervals.wRMSE.lo.toFixed(4)} – ${intervals.wRMSE.hi.toFixed(4)}`
                : '—'}
            </strong>
          </div>
          <div>
            <small>Weighted MAE</small>
            <strong>
              {intervals.wMAE
                ? `${intervals.wMAE.lo.toFixed(4)} – ${intervals.wMAE.hi.toFixed(4)}`
                : '—'}
            </strong>
          </div>
        </div>
        <p className="muted">
          PSU-cluster bootstrap percentile intervals based on 200 replicates.
          These are not design-based confidence intervals.
        </p>
      </div>

      <div className="research-section-heading">
        <div className="sectionlabel">INTERACTIVE MODEL INFERENCE</div>
        <h2>Explore an enterprise scenario.</h2>
        <p className="muted">
          Provide the enterprise characteristics below and submit them to
          the saved ASUSE model. The model uses its original preprocessing.
        </p>
      </div>

      <div className="research-notice">
        <ShieldCheck size={19} />
        <div>
          <strong>Use the same feature definitions and scales as training.</strong>
          <p>
            In particular, fields beginning with <code>asinh_</code> must
            already contain their transformed values. This form does not
            convert raw rupee amounts or calculate workforce shares for you.
            Unfilled fields are passed as missing values.
          </p>
        </div>
      </div>

      <form onSubmit={makePrediction}>
        <div className="panel research-form-panel">
          <div className="research-form-heading">
            <div>
              <h3>1. Enterprise profile</h3>
              <p className="muted">
                Choose the categories used in the original research model.
              </p>
            </div>
            <span>{categorical.length} features</span>
          </div>

          <div className="research-fields">
            {categorical.map(renderCategoricalField)}
          </div>
        </div>

        <div className="panel research-form-panel">
          <div className="research-form-heading">
            <div>
              <h3>2. Operations and workforce</h3>
              <p className="muted">
                Enter the numerical operational and workforce features.
              </p>
            </div>
            <span>{operationalFeatures.length} features</span>
          </div>

          <div className="research-fields">
            {operationalFeatures.map(renderNumericField)}
          </div>
        </div>

        <div className="panel research-form-panel">
          <div className="research-form-heading">
            <div>
              <h3>3. Finance and assets</h3>
              <p className="muted">
                These financial variables use the asinh-transformed input
                scales from training.
              </p>
            </div>
            <span>{financialFeatures.length} features</span>
          </div>

          <div className="research-fields">
            {financialFeatures.map(renderNumericField)}
          </div>
        </div>

        <div className="panel research-form-panel">
          <div className="research-form-heading">
            <div>
              <h3>4. Technology adoption</h3>
              <p className="muted">
                Provide the computer, internet and ICT usage features.
              </p>
            </div>
            <span>{technologyFeatures.length} features</span>
          </div>

          <div className="research-fields">
            {technologyFeatures.map(renderNumericField)}
          </div>
        </div>

        <div className="research-submit-row">
          <div>
            <strong>{providedCount} / {status.features.length}</strong>
            <span> features provided</span>
            <p className="muted">
              Remaining inputs will use the model's missing-value handling.
            </p>
          </div>

          <div className="research-actions">
            <button
              type="button"
              className="secondary"
              onClick={resetInputs}
              disabled={busy}
            >
              Reset inputs
            </button>

            <button className="primary" type="submit" disabled={busy}>
              <Activity size={16} />
              {busy ? 'Predicting...' : 'Run ASUSE prediction'}
            </button>
          </div>
        </div>
      </form>

      {error && (
        <div className="panel warning research-message" role="alert">
          <strong>Unable to complete the request</strong>
          <p>{error}</p>
        </div>
      )}

      {message && !error && (
        <p className="muted" role="status">{message}</p>
      )}

      {prediction && (
        <div className="research-result">
          <div className="sectionlabel">MODEL INFERENCE RESULT</div>
          <h2>{prediction.prediction.toFixed(4)}</h2>
          <strong>{prediction.target}</strong>
          <p>
            Predicted value on the transformed asinh gross-value-added-per-worker
            scale.
          </p>
          <p className="muted">
            {prediction.warning}
          </p>
          <div className="research-result-meta">
            <span><ShieldCheck size={15} /> Saved ASUSE research artifact</span>
            <span>{providedCount} of 41 inputs provided</span>
          </div>
        </div>
      )}

      <div className="panel warning">
        <h3>Research interpretation and limitations</h3>
        <p>
          The prediction is an exploratory model output, not a causal effect,
          official enterprise assessment or guaranteed productivity estimate.
          The recorded test metrics belong to the frozen research test set;
          they are not a measure of this individual scenario.
        </p>
        <p>
          The target is {status.target}. Predictions are on the transformed
          asinh scale, not directly in rupees. A simple inverse transformation
          should not be interpreted as an unbiased estimate on the original
          scale.
        </p>
        <p className="muted">
          Model configuration: {JSON.stringify(status.parameters)}
        </p>
      </div>
    </section>
  );
}
