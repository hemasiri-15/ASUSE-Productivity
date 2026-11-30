from pathlib import Path
import json
import math
import shutil
import numpy as np
import pandas as pd

BASE = Path(
    "research_archive/ASUSE_Productivity_Research/results/analysis"
)

DASH = Path(
    "~/projects/asuse_productivity_dashboard"
).expanduser()

OUT = DASH / "frontend/public"
DATA = OUT / "research-data"
FIGURES = OUT / "research-figures"

DATA.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"read_error": str(exc)}



def make_json_safe(obj):
    if obj is None:
        return None
    if isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return make_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [make_json_safe(v) for v in obj]

    try:
        missing = pd.isna(obj)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return None
    except (TypeError, ValueError):
        pass

    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except Exception:
            pass

    return str(obj)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            make_json_safe(obj),
            indent=2,
            allow_nan=False,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


manifest = {
    "project": "ASUSE 2023-24 Enterprise Productivity Research",
    "evidence_policy": {
        "raw_establishment_records_exported": False,
        "individual_test_predictions_exported": False,
        "test_set_recomputed": False,
        "only_saved_research_outputs": True,
    },
    "tables": [],
    "figures": [],
    "completed_experiments": [],
    "documents": [],
}

print("\n========== PAPER TABLES ==========")

TABLE_DIR = BASE / "paper_tables"
for source in sorted(TABLE_DIR.glob("*.csv")):
    try:
        df = pd.read_csv(source)
        rel = Path("tables") / f"{source.stem}.json"
        write_json(
            DATA / rel,
            json.loads(df.to_json(orient="records", date_format="iso")),
        )

        manifest["tables"].append({
            "name": source.stem,
            "file": str(Path("research-data") / rel),
            "rows": len(df),
            "columns": list(df.columns),
            "source": str(source.relative_to(BASE)),
        })

        print(f"{source.name}: {len(df)} rows")

    except Exception as exc:
        print("SKIPPED:", source.name, exc)


print("\n========== COMPLETED EXPERIMENTS ==========")

SAFE_TOKENS = (
    "metrics", "importance", "ablation", "subgroup",
    "sensitivity", "comparison", "interval", "split",
    "region", "association", "coefficient", "selection",
    "summary", "missing_data", "sector", "feature",
)

FORBIDDEN_TOKENS = (
    "prediction", "residual", "observation", "raw_data",
    "row_level", "test_predictions", "individual",
)

markers = sorted(BASE.rglob("_COMPLETED"))

for marker in markers:
    folder = marker.parent
    record = {
        "id": folder.name,
        "path": str(folder.relative_to(BASE)),
        "completed": True,
        "config": None,
        "metrics": None,
        "interpretation": None,
        "aggregate_tables": [],
    }

    for name in ("config.json", "metrics.json"):
        source = folder / name
        if source.exists():
            record[name.replace(".json", "")] = read_json(source)

    interpretation = folder / "interpretation.md"
    if interpretation.exists():
        record["interpretation"] = interpretation.read_text(
            encoding="utf-8"
        )[:12000]


    cfg = record.get("config") or {}

    def truthy(value):
        return value is True or str(value).strip().lower() in {
            "true", "1", "yes"
        }

    if folder.name.startswith(("AUD", "ENV")):
        record["evidence_class"] = "audit"
    elif (
        folder.name.startswith("SMK")
        or truthy(cfg.get("synthetic_data"))
        or truthy(cfg.get("quick_mode"))
    ):
        record["evidence_class"] = "synthetic_validation"
    elif folder.name.startswith("FIN"):
        record["evidence_class"] = "final_test_record"
    elif folder.name.startswith("E"):
        record["evidence_class"] = "real_asuse_experiment"
    else:
        record["evidence_class"] = "other"

    for source in sorted(folder.glob("*.csv")):
        stem = source.stem.lower()

        if not any(token in stem for token in SAFE_TOKENS):
            continue

        if any(token in stem for token in FORBIDDEN_TOKENS):
            continue

        if source.stat().st_size > 2_000_000:
            continue

        try:
            df = pd.read_csv(source, nrows=2001)
            if len(df) > 2000:
                continue

            rel = (
                Path("experiments")
                / folder.name
                / f"{source.stem}.json"
            )

            write_json(
                DATA / rel,
                json.loads(df.to_json(orient="records")),
            )

            record["aggregate_tables"].append({
                "name": source.stem,
                "file": str(Path("research-data") / rel),
                "rows": len(df),
                "columns": list(df.columns),
            })

        except Exception as exc:
            print("CSV skipped:", source.name, exc)

    exp_file = (
        Path("experiments")
        / f"{folder.name}.json"
    )
    write_json(DATA / exp_file, record)

    manifest["completed_experiments"].append({
        "id": record["id"],
        "file": str(Path("research-data") / exp_file),
        "tables": len(record["aggregate_tables"]),
        "evidence_class": record["evidence_class"],
    })

    print(
        folder.name,
        "|",
        len(record["aggregate_tables"]),
        "aggregate tables"
    )


print("\n========== EXPERIMENT REGISTRY ==========")

registry = BASE / "experiment_registry" / "experiment_registry.csv"

if registry.exists():
    df = pd.read_csv(registry)

    if "experiment_id" in df.columns:
        df = df.groupby(
            "experiment_id", sort=False
        ).tail(1).reset_index(drop=True)

    rel = Path("experiment_registry.json")

    write_json(
        DATA / rel,
        json.loads(df.to_json(orient="records")),
    )

    manifest["registry"] = str(Path("research-data") / rel)
    print("Latest experiment states:", len(df))
else:
    print("Registry not found.")


print("\n========== VARIABLE AUDIT ==========")

for source in BASE.rglob("variable_mapping_register.csv"):
    df = pd.read_csv(source)

    rel = Path("variable_mapping_register.json")

    write_json(
        DATA / rel,
        json.loads(df.to_json(orient="records")),
    )

    manifest["variable_audit"] = str(Path("research-data") / rel)

    print("Variables:", len(df))
    if "mapping_status" in df.columns:
        print(df["mapping_status"].value_counts(dropna=False).to_string())
    break


print("\n========== FINAL MODEL RECORD ==========")

model_files = [
    "final_model/frozen_config.json",
    "final_model/test_results.json",
    "final_model/TEST_USED.json",
]

for relative in model_files:
    source = BASE / relative

    if source.exists():
        destination = DATA / "model" / source.name
        write_json(destination, read_json(source))
        manifest.setdefault("model_files", []).append(
            str(Path("research-data") / "model" / source.name)
        )
        print("Exported:", source.name)


print("\n========== FIGURES ==========")

for source in sorted(BASE.rglob("*")):
    if not source.is_file() or source.suffix.lower() not in {
        ".png", ".jpg", ".jpeg", ".webp"
    }:
        continue

    relative = source.relative_to(BASE)

    if any(part in {"backups", "checkpoints"} for part in relative.parts):
        continue

    destination = FIGURES / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)

    manifest["figures"].append({
        "name": source.stem,
        "file": str(Path("research-figures") / relative),
        "source": str(relative),
    })

    print(relative)


print("\n========== RESEARCH DOCUMENTS ==========")

documents = [
    "PROJECT_STATUS.md",
    "EXPERIMENT_ROADMAP.md",
    "RESEARCH_LIMITATIONS.md",
    "FINAL_MODEL_SELECTION.md",
    "reports/RESEARCH_REPORT_DRAFT.md",
]

for relative in documents:
    source = BASE / relative

    if source.exists():
        destination = DATA / "documents" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

        manifest["documents"].append({
            "name": source.name,
            "file": str(
                Path("research-data") / "documents" / source.name
            ),
        })

        print("Exported:", source.name)


write_json(DATA / "research_manifest.json", manifest)

print("\n========== EXPORT SUMMARY ==========")
print("Paper tables:", len(manifest["tables"]))
print("Completed experiments:", len(manifest["completed_experiments"]))
print("Figures:", len(manifest["figures"]))
print("Documents:", len(manifest["documents"]))
print("Evidence manifest:", DATA / "research_manifest.json")
print("\nEXPORT COMPLETE")
