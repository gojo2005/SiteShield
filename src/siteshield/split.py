"""Deterministic dataset splitting with strict test-set quarantine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to snake_case for consistent downstream access."""
    renamed = {
        col: col.strip().lower().replace(" ", "_").replace("-", "_")
        for col in df.columns
    }
    return df.rename(columns=renamed)


def ensure_record_id(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure every row has a unique, traceable record_id string."""
    out = df.copy()
    if "id" in out.columns and out["id"].notna().all():
        out["record_id"] = out["id"].astype(str).str.strip()
    elif "record_id" not in out.columns:
        out["record_id"] = [f"OSHA-{idx:06d}" for idx in range(len(out))]
    else:
        out["record_id"] = out["record_id"].astype(str).str.strip()
    return out


def create_splits(config: dict[str, Any], raw_csv_override: str | None = None) -> dict[str, Any]:
    """Split raw OSHA CSV into blind test (150), dev (200), and train pools."""
    seed = int(config["random_seed"])
    test_size = int(config["splits"]["test_size"])
    dev_size = int(config["splits"]["dev_size"])
    coded_cols = set(config["splits"].get("coded_columns", []))

    raw_path = Path(raw_csv_override) if raw_csv_override else Path(config["paths"]["raw_csv"])
    splits_dir = Path(config["paths"]["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{raw_path}'. Check the filename inside data/raw/."
        )

    try:
        df = pd.read_csv(raw_path, low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(raw_path, low_memory=False, encoding="latin1")

    df = normalize_columns(df)
    df = ensure_record_id(df)

    total_rows = len(df)
    if total_rows < test_size + dev_size:
        raise ValueError(
            f"Dataset has {total_rows} rows, fewer than test_size ({test_size}) + dev_size ({dev_size})."
        )

    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    test_df = shuffled.iloc[:test_size].copy()
    dev_df = shuffled.iloc[test_size : test_size + dev_size].copy()
    train_df = shuffled.iloc[test_size + dev_size :].copy()

    blind_cols = [c for c in test_df.columns if c not in coded_cols]
    test_blind_df = test_df[blind_cols].copy()

    test_blind_path = splits_dir / "test_blind.csv"
    test_full_vault_path = splits_dir / ".test_coded_vault.csv"
    dev_path = splits_dir / "dev_pool.csv"
    train_path = splits_dir / "train_pool.csv"
    manifest_path = splits_dir / "split_manifest.json"

    test_blind_df.to_csv(test_blind_path, index=False)
    test_df.to_csv(test_full_vault_path, index=False)
    dev_df.to_csv(dev_path, index=False)
    train_df.to_csv(train_path, index=False)

    manifest = {
        "random_seed": seed,
        "source_csv": str(raw_path),
        "total_records": total_rows,
        "test_size": len(test_blind_df),
        "dev_size": len(dev_df),
        "train_size": len(train_df),
        "blinded_columns_removed_from_test_blind": sorted(list(coded_cols & set(test_df.columns))),
        "test_record_ids": test_blind_df["record_id"].tolist(),
        "assumption": "No external test IDs were provided; sampled 150 records using fixed seed 42.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic train/dev/test splits.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--raw-csv", default=None, help="Optional override path to raw CSV.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest = create_splits(cfg, raw_csv_override=args.raw_csv)
    print(
        f"Splits created (seed={manifest['random_seed']}): "
        f"test_blind={manifest['test_size']}, dev={manifest['dev_size']}, train={manifest['train_size']}"
    )


if __name__ == "__main__":
    main()