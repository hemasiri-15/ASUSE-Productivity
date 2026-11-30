#!/usr/bin/env python3
"""Run inference with the SYNTHETIC-ONLY ASUSE pipeline demonstration model.

This is engineering QA on generated records. It is not a model trained on ASUSE
microdata and must not be used as an empirical research result.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path(__file__).parent / "synthetic_hgb_demo" / "synthetic_only_hgb_demo.joblib")
    ap.add_argument("--input", type=Path, required=True, help="CSV containing the model feature columns")
    ap.add_argument("--output", type=Path, required=True, help="Destination CSV for synthetic predictions")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    if bundle.get("provenance") != "SYNTHETIC ONLY — not ASUSE data and not a research result":
        raise ValueError("Unexpected model provenance; refusing to run.")
    features = bundle["features"]
    frame = pd.read_csv(args.input)
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ValueError(f"Input is missing required feature columns: {missing}")
    pred = bundle["pipeline"].predict(frame[features])
    result = pd.DataFrame({"row_index": frame.index, "prediction_target_asinh_synthetic": pred})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Synthetic-only inference completed: {len(result)} rows -> {args.output}")
    print("WARNING: These are synthetic demonstration predictions, not ASUSE predictions.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
