"""Lightweight Streamlit app for blind manual labelling of SiteShield records."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import streamlit as st

from siteshield.schema import (
    ActivityCategory,
    CauseCategory,
    EquipmentCategory,
    MissingControlCategory,
)


def load_sheet(csv_path: Path) -> pd.DataFrame:
    """Load labelling sheet as strings with empty strings for missing values."""
    return pd.read_csv(csv_path, dtype=str).fillna("")


def save_sheet(df: pd.DataFrame, csv_path: Path) -> None:
    """Persist updated labelling sheet back to disk."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def run_app(csv_path: Path) -> None:
    """Render Streamlit annotation interface for blind test records."""
    st.set_page_config(page_title="SiteShield Blind Labeller", layout="wide")
    st.title("SiteShield Blind Accident Labeller")
    st.caption("Blind test set only — coded outcome fields are never loaded here.")

    if not csv_path.exists():
        st.error(f"Labelling file not found: {csv_path}")
        return

    df = load_sheet(csv_path)
    total = len(df)
    if total == 0:
        st.warning("Labelling CSV has 0 rows.")
        return

    done_count = int((df["cause"].str.strip() != "").sum())
    st.progress(done_count / total, text=f"Completed: {done_count} / {total} records")

    idx = st.number_input("Record index", min_value=0, max_value=total - 1, value=0, step=1)
    row = df.iloc[int(idx)]

    st.subheader(f"Record ID: `{row.get('record_id', idx)}`")
    st.write(row.get("abstract_text", ""))

    cause_options = [""] + [e.value for e in CauseCategory]
    act_options = [""] + [e.value for e in ActivityCategory]
    eq_options = [e.value for e in EquipmentCategory]
    ctrl_options = [e.value for e in MissingControlCategory]
    conf_options = ["high", "medium", "low"]

    cause_val = st.selectbox(
        "Primary Cause (Focus Four + other)",
        options=cause_options,
        index=cause_options.index(row["cause"]) if row["cause"] in cause_options else 0,
    )
    act_cat_val = st.selectbox(
        "Activity Category",
        options=act_options,
        index=act_options.index(row["activity_category"]) if row["activity_category"] in act_options else 0,
    )
    act_det_val = st.text_input("Activity Detail (short phrase)", value=row["activity_detail"])

    eq_cat_val = st.selectbox(
        "Equipment Category",
        options=eq_options,
        index=eq_options.index(row["equipment_category"]) if row["equipment_category"] in eq_options else 0,
    )
    eq_det_val = st.text_input("Equipment Detail", value=row["equipment_detail"])

    ctrl_cat_val = st.selectbox(
        "Missing Control Category",
        options=ctrl_options,
        index=ctrl_options.index(row["missing_control_category"]) if row["missing_control_category"] in ctrl_options else 0,
    )
    ctrl_det_val = st.text_input("Missing Control Detail", value=row["missing_control_detail"])

    conf_val = st.selectbox(
        "Confidence",
        options=conf_options,
        index=conf_options.index(row["confidence"]) if row["confidence"] in conf_options else 1,
    )
    notes_val = st.text_area("Annotator Notes", value=row["annotator_notes"], height=70)

    if st.button("Save Record", type="primary"):
        df.at[int(idx), "cause"] = cause_val
        df.at[int(idx), "activity_category"] = act_cat_val
        df.at[int(idx), "activity_detail"] = act_det_val
        df.at[int(idx), "equipment_category"] = eq_cat_val
        df.at[int(idx), "equipment_detail"] = eq_det_val
        df.at[int(idx), "missing_control_category"] = ctrl_cat_val
        df.at[int(idx), "missing_control_detail"] = ctrl_det_val
        df.at[int(idx), "confidence"] = conf_val
        df.at[int(idx), "annotator_notes"] = notes_val
        save_sheet(df, csv_path)
        st.success(f"Saved index {int(idx)} to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--csv", default="data/labels/test_150_labels_a.csv")
    args, _ = parser.parse_known_args()
    run_app(Path(args.csv))
