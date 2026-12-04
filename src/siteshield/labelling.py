"""Labelling sheet preparation and Cohen's kappa calculation for SiteShield."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from siteshield.eda import detect_narrative_column
from siteshield.schema import EquipmentCategory, MissingControlCategory
from siteshield.split import load_config


LABEL_COLUMNS = [
    "cause",
    "activity_category",
    "activity_detail",
    "equipment_category",
    "equipment_detail",
    "missing_control_category",
    "missing_control_detail",
    "confidence",
    "annotator_notes",
]

KAPPA_CATEGORICAL_FIELDS = [
    "cause",
    "activity_category",
    "equipment_category",
    "missing_control_category",
]


def prepare_labelling_sheets(config: dict[str, Any], second_annotator_n: int = 50) -> dict[str, str]:
    """Create blind 150-record labelling CSV and 50-record second-annotator subset."""
    seed = int(config["random_seed"])
    splits_dir = Path(config["paths"]["splits_dir"])
    coded_cols = set(config.get("splits", {}).get("coded_columns", []))

    test_blind_path = splits_dir / "test_blind.csv"
    if not test_blind_path.exists():
        raise FileNotFoundError("Missing data/splits/test_blind.csv. Run Phase 0 split first.")

    df = pd.read_csv(test_blind_path, low_memory=False)
    leaked = sorted(list(coded_cols & set(df.columns)))
    if leaked:
        raise RuntimeError(f"Leakage guard triggered: coded columns found in test_blind.csv: {leaked}")

    narr_col = detect_narrative_column(df)
    labels_dir = Path("data/labels")
    labels_dir.mkdir(parents=True, exist_ok=True)

    keep_base = [c for c in ["record_id", narr_col] if c in df.columns]
    sheet = df[keep_base].copy()
    if narr_col != "abstract_text":
        sheet = sheet.rename(columns={narr_col: "abstract_text"})

    for col in LABEL_COLUMNS:
        if col == "confidence":
            sheet[col] = "medium"
        elif col == "equipment_category":
            sheet[col] = EquipmentCategory.NONE_OR_UNSPECIFIED.value
        elif col == "missing_control_category":
            sheet[col] = MissingControlCategory.UNSPECIFIED_IN_TEXT.value
        else:
            sheet[col] = ""

    full_150_path = labels_dir / "test_150_labels_a.csv"
    sheet.to_csv(full_150_path, index=False)

    sub_n = min(second_annotator_n, len(sheet))
    sub_50 = sheet.sample(n=sub_n, random_state=seed).reset_index(drop=True)
    sub_50_path = labels_dir / f"test_{sub_n}_labels_b.csv"
    sub_50.to_csv(sub_50_path, index=False)

    return {
        "annotator_a_150": str(full_150_path),
        "annotator_b_50": str(sub_50_path),
    }


def compute_kappa(
    annotator_a_csv: str | Path,
    annotator_b_csv: str | Path,
    output_json: str | Path = "outputs/reports/inter_annotator_kappa.json",
) -> dict[str, Any]:
    """Compute Cohen's kappa on overlapping record_ids between Annotator A and B."""
    df_a = pd.read_csv(annotator_a_csv, dtype=str).fillna("")
    df_b = pd.read_csv(annotator_b_csv, dtype=str).fillna("")

    merged = pd.merge(
        df_a,
        df_b,
        on="record_id",
        suffixes=("_a", "_b"),
        how="inner",
    )

    results: dict[str, Any] = {
        "overlapping_records": int(len(merged)),
        "per_field_kappa": {},
    }

    for field in KAPPA_CATEGORICAL_FIELDS:
        col_a = f"{field}_a"
        col_b = f"{field}_b"
        if col_a not in merged.columns or col_b not in merged.columns or len(merged) == 0:
            results["per_field_kappa"][field] = None
            continue

        valid_mask = (merged[col_a].str.strip() != "") & (merged[col_b].str.strip() != "")
        sub = merged[valid_mask]
        if len(sub) < 2:
            results["per_field_kappa"][field] = None
            continue

        y_a = sub[col_a].str.strip().tolist()
        y_b = sub[col_b].str.strip().tolist()
        kappa_val = float(cohen_kappa_score(y_a, y_b))
        raw_agree = float(sum(a == b for a, b in zip(y_a, y_b)) / len(sub))
        results["per_field_kappa"][field] = {
            "labelled_pairs": int(len(sub)),
            "raw_agreement": round(raw_agree, 4),
            "cohens_kappa": round(kappa_val, 4),
        }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare labelling sheets or compute Cohen's kappa.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--prepare", action="store_true", help="Create 150 and 50 labelling CSVs.")
    parser.add_argument("--kappa", action="store_true", help="Compute Cohen's kappa from two CSVs.")
    parser.add_argument("--ann-a", default="data/labels/test_150_labels_a.csv", help="Annotator A CSV.")
    parser.add_argument("--ann-b", default="data/labels/test_50_labels_b.csv", help="Annotator B CSV.")
    parser.add_argument("--n-b", type=int, default=50, help="Subset size for second annotator.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.prepare:
        paths = prepare_labelling_sheets(cfg, second_annotator_n=args.n_b)
        print("Prepared labelling sheets:", json.dumps(paths, indent=2))
    if args.kappa:
        res = compute_kappa(args.ann_a, args.ann_b)
        print("Cohen's kappa summary:", json.dumps(res, indent=2))
    if not args.prepare and not args.kappa:
        paths = prepare_labelling_sheets(cfg, second_annotator_n=args.n_b)
        print("Prepared labelling sheets:", json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
