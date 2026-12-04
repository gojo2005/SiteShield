"""Exploratory Data Analysis on non-test splits (dev_pool + train_pool)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from siteshield.split import load_config


NARRATIVE_CANDIDATES = [
    "abstract",
    "narrative",
    "accident_abstract",
    "incident_abstract",
    "description",
    "summary",
    "text",
]


def detect_narrative_column(df: pd.DataFrame) -> str:
    """Identify the free-text narrative column in the dataset."""
    for col in NARRATIVE_CANDIDATES:
        if col in df.columns:
            return col

    object_cols = [c for c in df.columns if df[c].dtype == "object"]
    if not object_cols:
        raise ValueError("No text/object column found to use as narrative.")

    avg_lens = {
        col: df[col].dropna().astype(str).str.len().mean()
        for col in object_cols
    }
    return max(avg_lens, key=lambda k: (avg_lens[k] if pd.notna(avg_lens[k]) else -1.0))


def normalize_text_for_dupes(series: pd.Series) -> pd.Series:
    """Normalize whitespace and casing for duplicate narrative checks."""
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .map(lambda s: re.sub(r"\s+", " ", s).strip())
    )


def summarize_lengths(series: pd.Series) -> dict[str, float]:
    """Compute word and character length stats for non-null narratives."""
    non_empty = series.dropna().astype(str).map(str.strip)
    non_empty = non_empty[non_empty != ""]
    if non_empty.empty:
        return {
            "non_empty_count": 0,
            "char_min": 0.0,
            "char_median": 0.0,
            "char_mean": 0.0,
            "char_p90": 0.0,
            "char_max": 0.0,
            "word_min": 0.0,
            "word_median": 0.0,
            "word_mean": 0.0,
            "word_p90": 0.0,
            "word_max": 0.0,
        }

    char_lens = non_empty.str.len()
    word_lens = non_empty.map(lambda s: len(s.split()))
    return {
        "non_empty_count": int(len(non_empty)),
        "char_min": float(char_lens.min()),
        "char_median": float(char_lens.median()),
        "char_mean": round(float(char_lens.mean()), 2),
        "char_p90": float(char_lens.quantile(0.90)),
        "char_max": float(char_lens.max()),
        "word_min": float(word_lens.min()),
        "word_median": float(word_lens.median()),
        "word_mean": round(float(word_lens.mean()), 2),
        "word_p90": float(word_lens.quantile(0.90)),
        "word_max": float(word_lens.max()),
    }


def run_eda(config: dict[str, Any]) -> dict[str, Any]:
    """Run EDA across dev_pool and train_pool without touching test splits."""
    splits_dir = Path(config["paths"]["splits_dir"])
    reports_dir = Path(config["paths"].get("reports_dir", "outputs/reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)

    dev_path = splits_dir / "dev_pool.csv"
    train_path = splits_dir / "train_pool.csv"
    if not dev_path.exists() or not train_path.exists():
        raise FileNotFoundError("Missing dev_pool.csv or train_pool.csv. Run Phase 0 split first.")

    dev_df = pd.read_csv(dev_path, low_memory=False)
    train_df = pd.read_csv(train_path, low_memory=False)
    eda_df = pd.concat([dev_df.assign(_split="dev"), train_df.assign(_split="train")], ignore_index=True)

    narrative_col = detect_narrative_column(eda_df)
    missing_counts = {col: int(eda_df[col].isna().sum()) for col in eda_df.columns if col != "_split"}
    missing_pcts = {
        col: round(float(eda_df[col].isna().mean() * 100), 2)
        for col in eda_df.columns
        if col != "_split"
    }

    raw_narr = eda_df[narrative_col].fillna("").astype(str).str.strip()
    empty_narrative_count = int((raw_narr == "").sum())

    norm_narr = normalize_text_for_dupes(eda_df[narrative_col])
    non_empty_mask = norm_narr != ""
    dup_exact_narratives = int(eda_df[narrative_col].dropna().astype(str).duplicated().sum())
    dup_norm_narratives = int(norm_narr[non_empty_mask].duplicated().sum())
    dup_record_ids = int(eda_df["record_id"].duplicated().sum()) if "record_id" in eda_df.columns else 0

    coded_cols_cfg = config.get("splits", {}).get("coded_columns", [])
    present_coded_cols = [c for c in coded_cols_cfg if c in eda_df.columns]
    coded_top_values: dict[str, dict[str, int]] = {}
    for col in present_coded_cols:
        vc = eda_df[col].fillna("<MISSING>").astype(str).value_counts().head(8)
        coded_top_values[col] = {str(k): int(v) for k, v in vc.items()}

    summary: dict[str, Any] = {
        "scope_note": "Computed on dev_pool + train_pool only; test set excluded.",
        "dev_rows": int(len(dev_df)),
        "train_rows": int(len(train_df)),
        "total_eda_rows": int(len(eda_df)),
        "columns": [c for c in eda_df.columns if c != "_split"],
        "detected_narrative_column": narrative_col,
        "empty_or_whitespace_narratives": empty_narrative_count,
        "length_stats": summarize_lengths(eda_df[narrative_col]),
        "duplicates": {
            "duplicate_record_ids": dup_record_ids,
            "duplicate_exact_narratives": dup_exact_narratives,
            "duplicate_normalized_narratives": dup_norm_narratives,
        },
        "missing_counts": missing_counts,
        "missing_pcts": missing_pcts,
        "coded_columns_present_in_eda": present_coded_cols,
        "coded_top_values": coded_top_values,
    }

    json_path = reports_dir / "eda_summary.json"
    md_path = reports_dir / "eda_summary.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Phase 1: EDA Summary (Non-Test Splits)",
        "",
        f"- **Rows inspected:** {summary['total_eda_rows']} (`dev`: {summary['dev_rows']}, `train`: {summary['train_rows']})",
        f"- **Narrative column:** `{narrative_col}` (empty/blank: {empty_narrative_count})",
        f"- **Word length:** min={summary['length_stats']['word_min']}, median={summary['length_stats']['word_median']}, mean={summary['length_stats']['word_mean']}, p90={summary['length_stats']['word_p90']}, max={summary['length_stats']['word_max']}",
        f"- **Duplicates:** record_id={dup_record_ids}, exact_narrative={dup_exact_narratives}, normalized_narrative={dup_norm_narratives}",
        "",
        "## Missing Values (%)",
        "",
    ]
    for col, pct in sorted(missing_pcts.items(), key=lambda x: -x[1]):
        md_lines.append(f"- `{col}`: {missing_counts[col]} ({pct}%)")

    if coded_top_values:
        md_lines.extend(["", "## Coded Column Top Values (EDA Pool)", ""])
        for col, vals in coded_top_values.items():
            md_lines.append(f"### `{col}`")
            for k, v in vals.items():
                md_lines.append(f"- {k}: {v}")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 EDA on dev and train splits.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = run_eda(cfg)
    print(f"EDA complete on {summary['total_eda_rows']} non-test rows.")
    print(f"Narrative column: {summary['detected_narrative_column']}")
    print(
        f"Words -> median: {summary['length_stats']['word_median']}, "
        f"mean: {summary['length_stats']['word_mean']}, p90: {summary['length_stats']['word_p90']}"
    )
    print(f"Duplicates -> exact: {summary['duplicates']['duplicate_exact_narratives']}, normalized: {summary['duplicates']['duplicate_normalized_narratives']}")
    print("Saved outputs/reports/eda_summary.json and outputs/reports/eda_summary.md")


if __name__ == "__main__":
    main()