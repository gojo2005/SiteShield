"""Leak-free TF-IDF baseline classifiers for SiteShield categorical fields."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from siteshield.eda import detect_narrative_column
from siteshield.labelling import KAPPA_CATEGORICAL_FIELDS
from siteshield.schema import (
    ActivityCategory,
    CauseCategory,
    EquipmentCategory,
    MissingControlCategory,
)
from siteshield.split import load_config


def _has_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def classify_cause_rule(text: str) -> str:
    if _has_any(text, [r"\belectrocut\w*\b", r"\belectric\s+shock\b", r"\bpower\s*line\b", r"\benergized\b", r"\bvoltage\b"]):
        return CauseCategory.ELECTROCUTION.value
    if _has_any(text, [r"\bfell\b", r"\bfall\b", r"\bfallen\b", r"\bslipped\b.*\b(?:roof|ladder|scaffold|height|story|stories|platform)\b"]):
        return CauseCategory.FALL_FROM_HEIGHT.value
    if _has_any(text, [r"\bcaught\s+(?:in|between)\b", r"\bpinch\w*\b", r"\bcrushed\s+(?:by|between)\b", r"\bcave[\s-]?in\b", r"\btrench\s+collaps\w*\b"]):
        return CauseCategory.CAUGHT_IN_OR_BETWEEN.value
    if _has_any(text, [r"\bstruck\s+by\b", r"\bhit\s+by\b", r"\bstr\w*\s+by\b", r"\bfalling\s+(?:object|pipe|beam|material|load|tree|limb)\b"]):
        return CauseCategory.STRUCK_BY.value
    return CauseCategory.OTHER.value


def classify_activity_rule(text: str) -> str:
    if _has_any(text, [r"\btrench\w*\b", r"\bexcavat\w*\b", r"\bshor\w*\b", r"\bdigging\b"]):
        return ActivityCategory.EXCAVATION_AND_TRENCHING.value
    if _has_any(text, [r"\bcrane\b", r"\bhoist\b", r"\brigging\b", r"\blift\w*\s+(?:load|beam|panel|steel|bundle)\b"]):
        return ActivityCategory.LIFTING_AND_CRANE_OPS.value
    if _has_any(text, [r"\bwire\w*\b", r"\bwiring\b", r"\belectrical\b", r"\bcircuit\b", r"\btransformer\b", r"\bpanel\b"]):
        return ActivityCategory.ELECTRICAL_AND_UTILITIES.value
    if _has_any(text, [r"\bconcrete\b", r"\bformwork\b", r"\brebar\b", r"\bcement\b"]):
        return ActivityCategory.FORMWORK_AND_CONCRETE.value
    if _has_any(text, [r"\bdemolish\w*\b", r"\bdemolition\b", r"\btearing\s+down\b", r"\bsite\s+prep\w*\b"]):
        return ActivityCategory.DEMOLITION_AND_SITE_PREP.value
    if _has_any(text, [r"\bscaffold\w*\b", r"\bladder\b", r"\broof\w*\b", r"\belevat\w*\b", r"\bheight\b", r"\bplatform\b"]):
        return ActivityCategory.WORKING_AT_HEIGHT.value
    if _has_any(text, [r"\bhauling\b", r"\btruck\b", r"\bforklift\b", r"\bunload\w*\b", r"\bloading\b", r"\bmaterial\s+handling\b"]):
        return ActivityCategory.MATERIAL_HANDLING_AND_HAULING.value
    return ActivityCategory.OTHER.value


def classify_equipment_rule(text: str) -> str:
    if _has_any(text, [r"\bscaffold\w*\b", r"\bladder\b", r"\bmanlift\b", r"\bscissor\s*lift\b", r"\baerial\s*lift\b"]):
        return EquipmentCategory.SCAFFOLD_LADDER_ELEVATED.value
    if _has_any(text, [r"\bcrane\b", r"\bhoist\b", r"\brigging\b", r"\bsling\b", r"\bwinch\b"]):
        return EquipmentCategory.CRANE_HOIST_RIGGING.value
    if _has_any(text, [r"\bexcavator\b", r"\bbackhoe\b", r"\bdozer\b", r"\bbulldozer\b", r"\bloader\b", r"\bskid\s*steer\b"]):
        return EquipmentCategory.EXCAVATOR_HEAVY_MACHINERY.value
    if _has_any(text, [r"\bsaw\b", r"\bdrill\b", r"\bgrinder\b", r"\bnail\s*gun\b", r"\bpower\s*tool\b"]):
        return EquipmentCategory.POWER_TOOL_SAW_DRILL.value
    if _has_any(text, [r"\bwire\w*\b", r"\bpanel\b", r"\btransformer\b", r"\bbreaker\b", r"\bconduit\b", r"\bcable\b"]):
        return EquipmentCategory.ELECTRICAL_WIRING_PANEL.value
    if _has_any(text, [r"\bforklift\b", r"\btruck\b", r"\bvehicle\b", r"\bdump\s*truck\b", r"\btrailer\b"]):
        return EquipmentCategory.VEHICLE_FORKLIFT_TRUCK.value
    return EquipmentCategory.NONE_OR_UNSPECIFIED.value


def classify_missing_control_rule(text: str) -> str:
    if _has_any(text, [r"\bfall\s+protection\b", r"\bharness\b", r"\bguardrail\b", r"\blanyard\b", r"\btie[\s-]?off\b"]):
        return MissingControlCategory.FALL_PROTECTION_GUARDRAIL_HARNESS.value
    if _has_any(text, [r"\blockout\b", r"\btagout\b", r"\bde[\s-]?energ\w*\b", r"\bloto\b"]):
        return MissingControlCategory.LOCKOUT_TAGOUT_DEENERGIZATION.value
    if _has_any(text, [r"\bshoring\b", r"\bsloping\b", r"\btrench\s*box\b", r"\bcave[\s-]?in\b"]):
        return MissingControlCategory.TRENCH_SHORING_SLOPING_PROTECTIVE.value
    if _has_any(text, [r"\bguard\w*\b", r"\bshield\b", r"\bclearance\b", r"\bsafe\s+distance\b"]):
        return MissingControlCategory.MACHINE_GUARDING_SAFE_DISTANCE.value
    if _has_any(text, [r"\brigging\b", r"\bload\s+chart\b", r"\binspect\w*\b"]):
        return MissingControlCategory.RIGGING_LOAD_INSPECTION_EXCLUSION.value
    if _has_any(text, [r"\btraining\b", r"\bppe\b", r"\bhard\s*hat\b", r"\bhelmet\b", r"\bprocedure\b"]):
        return MissingControlCategory.PPE_TRAINING_SITE_PROCEDURE.value
    return MissingControlCategory.UNSPECIFIED_IN_TEXT.value


def derive_weak_labels(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """Populate schema enum columns on training data using rule heuristics (no test data)."""
    out = df.copy()
    texts = out[text_col].fillna("").astype(str)
    out["cause"] = texts.map(classify_cause_rule)
    out["activity_category"] = texts.map(classify_activity_rule)
    out["equipment_category"] = texts.map(classify_equipment_rule)
    out["missing_control_category"] = texts.map(classify_missing_control_rule)
    return out


def build_tfidf_model(model_type: str = "logreg", seed: int = 42) -> Pipeline:
    """Create a TF-IDF + linear classifier pipeline."""
    vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=25000,
        sublinear_tf=True,
    )
    if model_type == "svc":
        clf: Any = LinearSVC(random_state=seed)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=seed)
    return Pipeline([("tfidf", vec), ("clf", clf)])


def _resolve_train_df(config: dict[str, Any]) -> pd.DataFrame:
    """Load training split and verify no coded target leakage in text features."""
    splits_dir = Path(config["paths"]["splits_dir"])
    coded_cols = set(config.get("splits", {}).get("coded_columns", []))

    if not splits_dir.exists():
        raise FileNotFoundError(f"Splits directory does not exist: {splits_dir}")

    candidates = [
        splits_dir / "train_pool.csv",
        splits_dir / "train.csv",
        splits_dir / "train_split.csv",
        splits_dir / "train_data.csv",
    ]
    candidates.extend(
        sorted(
            p for p in splits_dir.glob("train*.csv")
            if p not in candidates and not p.name.startswith(("test", "val"))
        )
    )

    for p in candidates:
        if p.exists():
            df = pd.read_csv(p, low_memory=False)
            narr_col = detect_narrative_column(df)
            if narr_col in coded_cols:
                raise RuntimeError(f"Leakage guard: narrative column '{narr_col}' is in coded_columns.")
            return df

    available = [f.name for f in splits_dir.iterdir() if f.is_file()]
    raise FileNotFoundError(
        f"No training CSV found in {splits_dir}. Files present: {available}"
    )


def run_baselines(
    config: dict[str, Any],
    labels_csv: str | Path = "data/labels/test_150_labels_a.csv",
    output_json: str | Path = "outputs/reports/baselines_report.json",
) -> dict[str, Any]:
    """Train TF-IDF baselines on train split and evaluate against labelled test CSV."""
    seed = int(config["random_seed"])
    raw_train_df = _resolve_train_df(config)
    narr_col = detect_narrative_column(raw_train_df)
    train_df = derive_weak_labels(raw_train_df, narr_col)

    test_path = Path(labels_csv)
    if not test_path.exists():
        raise FileNotFoundError(f"Labelled test CSV not found: {test_path}")

    test_df = pd.read_csv(test_path, dtype=str).fillna("")
    test_narr_col = "abstract_text" if "abstract_text" in test_df.columns else detect_narrative_column(test_df)

    report: dict[str, Any] = {
        "train_rows": int(len(train_df)),
        "train_label_source": "rule_weak_labels_from_narrative",
        "test_rows_total": int(len(test_df)),
        "models": {},
    }

    for model_type in ["logreg", "svc"]:
        model_results: dict[str, Any] = {}
        for field in KAPPA_CATEGORICAL_FIELDS:
            if field not in train_df.columns or field not in test_df.columns:
                model_results[field] = {"status": "skipped_missing_column"}
                continue

            tr_sub = train_df[
                train_df[narr_col].notna()
                & (train_df[narr_col].astype(str).str.strip() != "")
                & train_df[field].notna()
                & (train_df[field].astype(str).str.strip() != "")
            ]
            te_sub = test_df[
                (test_df[test_narr_col].str.strip() != "")
                & (test_df[field].str.strip() != "")
            ]

            if len(tr_sub) < 10 or tr_sub[field].astype(str).nunique() < 2:
                model_results[field] = {
                    "status": "skipped_insufficient_train_classes",
                    "train_rows_used": int(len(tr_sub)),
                }
                continue

            if len(te_sub) < 2:
                model_results[field] = {
                    "status": "skipped_unlabelled_test_rows",
                    "labelled_test_rows": int(len(te_sub)),
                }
                continue

            x_train = tr_sub[narr_col].astype(str).tolist()
            y_train = tr_sub[field].astype(str).str.strip().tolist()
            x_test = te_sub[test_narr_col].astype(str).tolist()
            y_test = te_sub[field].astype(str).str.strip().tolist()

            pipe = build_tfidf_model(model_type=model_type, seed=seed)
            pipe.fit(x_train, y_train)
            preds = pipe.predict(x_test).tolist()

            model_results[field] = {
                "status": "evaluated",
                "train_rows_used": int(len(tr_sub)),
                "labelled_test_rows": int(len(te_sub)),
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "macro_f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
                "weighted_f1": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
            }
        report["models"][model_type] = model_results

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free TF-IDF baselines for SiteShield.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--labels-csv", default="data/labels/test_150_labels_a.csv", help="Labelled blind test CSV.")
    parser.add_argument("--out", default="outputs/reports/baselines_report.json", help="Output JSON report path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = run_baselines(cfg, labels_csv=args.labels_csv, output_json=args.out)
    print("Baselines report:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
