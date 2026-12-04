"""Evaluation CLI for SiteShield structured extraction vs TF-IDF baselines."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from siteshield.eda import detect_narrative_column
from siteshield.env_loader import load_project_env
from siteshield.extract import extract_record_with_meta, resolve_llm_env
from siteshield.labelling import KAPPA_CATEGORICAL_FIELDS
from siteshield.split import load_config


def _evaluate_mode(
    df: pd.DataFrame,
    narr_col: str,
    mode: str,
    base_url: str = "",
    model_name: str = "",
    api_key: str = "",
) -> dict[str, Any]:
    """Run extraction once per row in the requested mode and compute per-field metrics."""
    id_col = "record_id" if "record_id" in df.columns else ""

    # Determine rows that have at least one non-empty target field so we only call LLM where needed
    active_mask = pd.Series(False, index=df.index)
    for field in KAPPA_CATEGORICAL_FIELDS:
        if field in df.columns:
            active_mask = active_mask | (df[field].str.strip() != "")
    active_df = df[active_mask & (df[narr_col].str.strip() != "")].copy()

    preds_by_idx: dict[int, dict[str, str]] = {}
    sources_by_idx: dict[int, str] = {}
    errors_by_idx: dict[int, str | None] = {}
    error_counts: dict[str, int] = {}
    llm_ok_running = 0
    fb_running = 0
    total_active = len(active_df)

    for pos, (idx, row) in enumerate(active_df.iterrows()):
        rec_id = str(row[id_col]).strip() if id_col and str(row[id_col]).strip() else f"IDX-{pos}"
        narr = str(row[narr_col]).strip()
        if mode == "llm":
            extraction, source, err = extract_record_with_meta(
                record_id=rec_id,
                narrative=narr,
                llm_base_url=base_url,
                llm_model=model_name,
                llm_api_key=api_key,
            )
        else:
            extraction, source, err = extract_record_with_meta(
                record_id=rec_id,
                narrative=narr,
                llm_base_url="",
                llm_model="",
                llm_api_key="",
            )
            err = None

        dumped = extraction.model_dump()
        preds_by_idx[int(idx)] = {field: str(dumped[field].value if hasattr(dumped[field], "value") else dumped[field]) for field in KAPPA_CATEGORICAL_FIELDS}
        sources_by_idx[int(idx)] = source
        errors_by_idx[int(idx)] = err
        if source == "llm":
            llm_ok_running += 1
        else:
            fb_running += 1
        if err:
            error_counts[err] = error_counts.get(err, 0) + 1
        if mode == "llm" and ((pos + 1) % 10 == 0 or (pos + 1) == total_active):
            print(
                f"[evaluate] {mode} progress: {pos + 1}/{total_active} "
                f"(llm_ok={llm_ok_running}, fallback={fb_running})",
                file=sys.stderr,
                flush=True,
            )

    def _compute_field_metrics(sub_df: pd.DataFrame) -> dict[str, Any]:
        field_metrics: dict[str, Any] = {}
        for field in KAPPA_CATEGORICAL_FIELDS:
            if field not in sub_df.columns:
                field_metrics[field] = {"status": "skipped_missing_column"}
                continue
            eval_rows = sub_df[(sub_df[narr_col].str.strip() != "") & (sub_df[field].str.strip() != "")]
            if len(eval_rows) < 2:
                field_metrics[field] = {
                    "status": "skipped_insufficient_labelled_rows",
                    "labelled_rows": int(len(eval_rows)),
                }
                continue

            y_true = eval_rows[field].str.strip().tolist()
            y_pred = [preds_by_idx[int(i)][field] for i in eval_rows.index]
            row_sources = [sources_by_idx[int(i)] for i in eval_rows.index]
            fallback_cnt = sum(1 for s in row_sources if s != "llm")
            llm_cnt = len(row_sources) - fallback_cnt

            field_metrics[field] = {
                "status": "evaluated",
                "labelled_rows": int(len(eval_rows)),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
                "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
                "llm_success_count": int(llm_cnt),
                "rule_fallback_count": int(fallback_cnt),
                "llm_fallback_rate": round(float(fallback_cnt / len(eval_rows)), 4),
            }
        return field_metrics

    fields_all = _compute_field_metrics(active_df)

    # Subset where human annotator started annotating (cause or activity_category non-empty)
    annotated_mask = pd.Series(False, index=active_df.index)
    for col in ("cause", "activity_category"):
        if col in active_df.columns:
            annotated_mask = annotated_mask | (active_df[col].str.strip() != "")
    annotated_sub = active_df[annotated_mask]
    fields_annotated_only = _compute_field_metrics(annotated_sub)

    total_rows = len(active_df)
    total_fallback = sum(1 for s in sources_by_idx.values() if s != "llm")
    total_llm = total_rows - total_fallback

    return {
        "status": "evaluated",
        "mode": mode,
        "model": model_name if mode == "llm" else "deterministic_rules",
        "rows_evaluated": int(total_rows),
        "llm_success_count": int(total_llm),
        "rule_fallback_count": int(total_fallback),
        "llm_fallback_rate": round(float(total_fallback / total_rows), 4) if total_rows else 0.0,
        "error_reasons": error_counts,
        "fields": fields_all,
        "manually_annotated_subset_fields": fields_annotated_only,
    }


def _build_baseline_comparison(
    baselines_report: dict[str, Any] | None,
    rule_eval: dict[str, Any],
    llm_eval: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build side-by-side comparison of baselines vs rule_fallback vs LLM."""
    models_map = (baselines_report or {}).get("models", {})
    logreg_map = models_map.get("logreg", {})
    svc_map = models_map.get("svc", {})

    comparison: dict[str, Any] = {}
    for field in KAPPA_CATEGORICAL_FIELDS:
        lr = logreg_map.get(field, {})
        sv = svc_map.get(field, {})
        rf = rule_eval.get("fields", {}).get(field, {})
        lm = llm_eval.get("fields", {}).get(field, {}) if llm_eval and llm_eval.get("status") == "evaluated" else None

        best_base_acc = max(
            [m.get("accuracy", 0.0) for m in (lr, sv) if m.get("status") == "evaluated"],
            default=None,
        )
        best_base_f1 = max(
            [m.get("macro_f1", 0.0) for m in (lr, sv) if m.get("status") == "evaluated"],
            default=None,
        )

        primary_eval = lm if lm and lm.get("status") == "evaluated" else rf
        delta_acc = (
            round(float(primary_eval["accuracy"] - best_base_acc), 4)
            if best_base_acc is not None and primary_eval.get("status") == "evaluated"
            else None
        )
        delta_f1 = (
            round(float(primary_eval["macro_f1"] - best_base_f1), 4)
            if best_base_f1 is not None and primary_eval.get("status") == "evaluated"
            else None
        )

        comparison[field] = {
            "labelled_rows": rf.get("labelled_rows"),
            "logreg": {
                "accuracy": lr.get("accuracy"),
                "macro_f1": lr.get("macro_f1"),
                "weighted_f1": lr.get("weighted_f1"),
            }
            if lr.get("status") == "evaluated"
            else None,
            "svc": {
                "accuracy": sv.get("accuracy"),
                "macro_f1": sv.get("macro_f1"),
                "weighted_f1": sv.get("weighted_f1"),
            }
            if sv.get("status") == "evaluated"
            else None,
            "rule_fallback": {
                "accuracy": rf.get("accuracy"),
                "macro_f1": rf.get("macro_f1"),
                "weighted_f1": rf.get("weighted_f1"),
                "llm_fallback_rate": rf.get("llm_fallback_rate"),
            }
            if rf.get("status") == "evaluated"
            else None,
            "llm": {
                "accuracy": lm.get("accuracy"),
                "macro_f1": lm.get("macro_f1"),
                "weighted_f1": lm.get("weighted_f1"),
                "llm_fallback_rate": lm.get("llm_fallback_rate"),
            }
            if lm and lm.get("status") == "evaluated"
            else None,
            "best_extractor_vs_best_baseline_delta": {
                "accuracy_delta": delta_acc,
                "macro_f1_delta": delta_f1,
            },
        }
    return comparison


def run_evaluation(
    config: dict[str, Any],
    labels_csv: str | Path = "data/labels/test_150_labels_a.csv",
    baselines_json: str | Path = "outputs/reports/baselines_report.json",
    output_json: str | Path = "outputs/reports/final_eval_report.json",
    limit: int = 0,
) -> dict[str, Any]:
    """Evaluate rule_fallback and optional LLM extractor against blind test labels and baselines."""
    labels_path = Path(labels_csv)
    if ".test_coded_vault" in str(labels_path):
        raise RuntimeError("Leakage guard triggered: .test_coded_vault.csv is strictly forbidden.")
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_path}")

    df = pd.read_csv(labels_path, dtype=str).fillna("")
    if limit > 0:
        df = df.head(limit).copy()

    narr_col = "abstract_text" if "abstract_text" in df.columns else detect_narrative_column(df)
    load_project_env(override=True)
    rule_eval = _evaluate_mode(df=df, narr_col=narr_col, mode="rule_fallback")

    base_url, model_name, api_key = resolve_llm_env()
    if base_url and model_name:
        llm_eval: dict[str, Any] = _evaluate_mode(
            df=df,
            narr_col=narr_col,
            mode="llm",
            base_url=base_url,
            model_name=model_name,
            api_key=api_key,
        )
    else:
        llm_eval = {
            "status": "skipped_not_configured",
            "mode": "llm",
            "model": None,
            "reason": "SITESHILD_LLM_BASE_URL and SITESHILD_LLM_MODEL are not set.",
            "llm_fallback_rate": None,
            "fields": {},
        }

    baselines_path = Path(baselines_json)
    baselines_data: dict[str, Any] | None = None
    if baselines_path.exists():
        baselines_data = json.loads(baselines_path.read_text(encoding="utf-8"))

    comparison = _build_baseline_comparison(baselines_data, rule_eval=rule_eval, llm_eval=llm_eval)

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "labels_csv": str(labels_path),
        "test_rows_total": int(len(df)),
        "anti_leakage_note": (
            "Evaluated strictly against blind test narratives in test_150_labels_a.csv; "
            ".test_coded_vault.csv was never accessed. Note: cause (n=26) and activity_category (n=27) "
            "reflect manual annotations, while equipment_category and missing_control_category (n=150) "
            "include prefilled schema defaults on unannotated rows."
        ),
        "rule_fallback_eval": rule_eval,
        "llm_eval": llm_eval,
        "baselines_source": str(baselines_path) if baselines_data is not None else None,
        "baseline_comparison": comparison,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SiteShield extractors vs TF-IDF baselines.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--labels-csv", default="data/labels/test_150_labels_a.csv", help="Path to blind labels CSV.")
    parser.add_argument("--baselines-report", default="outputs/reports/baselines_report.json", help="Path to baselines report JSON.")
    parser.add_argument("--out", default="outputs/reports/final_eval_report.json", help="Output report JSON path.")
    parser.add_argument("--limit", type=int, default=0, help="Optional row limit for quick smoke evaluation (0 = all).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = run_evaluation(
        config=cfg,
        labels_csv=args.labels_csv,
        baselines_json=args.baselines_report,
        output_json=args.out,
        limit=args.limit,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
