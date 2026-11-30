# Productivity Atlas · India

A cream / olive research-intelligence web application for the ASUSE 2023–24 productivity research, designed to grow into a general enterprise productivity exploration and modelling workspace.

## What is included
- Research landing page with abstract and overview
- Data explorer (CSV / Excel upload, data dimensions, missingness and preview)
- Prediction Studio (train Ridge, Histogram Gradient Boosting, Random Forest, Extra Trees; validation metrics and single-row prediction)
- Methods and modelling overview
- Explainability roadmap and interpretation cautions
- Live macroeconomic pulse (World Bank API, India indicators)
- FastAPI backend and React/Vite frontend

## Run locally
Requires Docker and Docker Compose.

```bash
cd asuse_productivity_dashboard
docker compose up --build
```
Then open `http://localhost:5173`.

API documentation: `http://localhost:8000/docs`

## Non-Docker run
API:
```bash
cd backend
python -m venv .venv
# activate it, then:
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Frontend:
```bash
cd frontend
npm install
npm run dev
```

## Important modelling limitations
- Uploaded data training uses a generic random train/validation split; it is NOT survey-design-aware and does not group PSUs. For ASUSE or clustered survey data, replace the generic validation pipeline with PSU/strata-aware splitting and appropriate weighted evaluation.
- Prediction is exploratory and not a causal estimate.
- Feature attribution (permutation importance, SHAP, PDP/ICE) is planned but not yet implemented in this initial scaffold. The interface avoids presenting invented importance values.
- Live indicators depend on the World Bank API and can fail or lag publication. Source and retrieval timestamps are displayed.
- The application is a local prototype. Do not upload sensitive or personally identifiable data to a deployment without security, access-control and privacy review.
