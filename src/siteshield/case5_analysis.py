"""Case 5 offline analyses over train_pool.csv (strictly leak-free)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

from siteshield.eda import detect_narrative_column
from siteshield.extract import (
    build_pretask_warning,
    extract_record_rule_fallback,
    resolve_llm_env,
)
from siteshield.retrieval import HybridIncidentRetriever
from siteshield.split import load_config


BENCHMARK_QUERIES_20: list[dict[str, str]] = [
    {
        "id": "Q01",
        "query": "Shuttering for a bridge pier at 8 m height with a crane working nearby",
        "expected_cause": "fall_from_height",
        "expected_activity": "working_at_height",
    },
    {
        "id": "Q02",
        "query": "Installing metal roof decking from an extension ladder without fall protection tie-off",
        "expected_cause": "fall_from_height",
        "expected_activity": "working_at_height",
    },
    {
        "id": "Q03",
        "query": "Trenching 9 feet deep in clay soil for storm sewer pipe without shoring or trench box",
        "expected_cause": "caught_in_or_between",
        "expected_activity": "excavation_and_trenching",
    },
    {
        "id": "Q04",
        "query": "Troubleshooting energized 480V electrical switchgear panel without lockout/tagout",
        "expected_cause": "electrocution",
        "expected_activity": "electrical_and_utilities",
    },
    {
        "id": "Q05",
        "query": "Hoisting steel I-beams with a mobile crane near overhead power lines",
        "expected_cause": "electrocution",
        "expected_activity": "lifting_and_crane_ops",
    },
    {
        "id": "Q06",
        "query": "Erecting tubular frame scaffolding on the fourth floor perimeter without guardrails",
        "expected_cause": "fall_from_height",
        "expected_activity": "working_at_height",
    },
    {
        "id": "Q07",
        "query": "Cutting concrete block wall with a handheld cut-off saw without blade guard or face shield",
        "expected_cause": "struck_by",
        "expected_activity": "formwork_and_concrete",
    },
    {
        "id": "Q08",
        "query": "Unloading pallets of drywall from a flatbed truck using a rough-terrain forklift",
        "expected_cause": "struck_by",
        "expected_activity": "material_handling_and_hauling",
    },
    {
        "id": "Q09",
        "query": "Demolishing an interior masonry partition wall with sledgehammers and skid-steer loader",
        "expected_cause": "caught_in_or_between",
        "expected_activity": "demolition_and_site_prep",
    },
    {
        "id": "Q10",
        "query": "Applying adhesive near an uncovered plastic skylight on a commercial warehouse roof",
        "expected_cause": "fall_from_height",
        "expected_activity": "working_at_height",
    },
    {
        "id": "Q11",
        "query": "Clearing trees and brush along a drainage ditch using an excavator on sloped ground",
        "expected_cause": "struck_by",
        "expected_activity": "excavation_and_trenching",
    },
    {
        "id": "Q12",
        "query": "Pouring concrete bridge deck formwork from a boom pump truck next to rebar mat",
        "expected_cause": "fall_from_height",
        "expected_activity": "formwork_and_concrete",
    },
    {
        "id": "Q13",
        "query": "Clearing a jammed belt conveyor roller while the conveyor drive motor remains energized",
        "expected_cause": "caught_in_or_between",
        "expected_activity": "material_handling_and_hauling",
    },
    {
        "id": "Q14",
        "query": "Welding structural steel pipe brackets inside a confined tank using an acetylene torch",
        "expected_cause": "other",
        "expected_activity": "other",
    },
    {
        "id": "Q15",
        "query": "Paving an asphalt highway lane behind a reversing dump truck and roller",
        "expected_cause": "struck_by",
        "expected_activity": "material_handling_and_hauling",
    },
    {
        "id": "Q16",
        "query": "Trimming high branches from an elevated aerial bucket lift near utility lines",
        "expected_cause": "fall_from_height",
        "expected_activity": "working_at_height",
    },
    {
        "id": "Q17",
        "query": "Ripping 2x4 lumber on a portable table saw with the blade guard removed",
        "expected_cause": "caught_in_or_between",
        "expected_activity": "other",
    },
    {
        "id": "Q18",
        "query": "Torch-cutting steel bridge girder diaphragms from aerial lifts while supported by assist cranes",
        "expected_cause": "struck_by",
        "expected_activity": "lifting_and_crane_ops",
    },
    {
        "id": "Q19",
        "query": "Replacing underground water main pipe using a backhoe next to an unsupported excavation wall",
        "expected_cause": "caught_in_or_between",
        "expected_activity": "excavation_and_trenching",
    },
    {
        "id": "Q20",
        "query": "Walking across an upper mezzanine deck near unguarded floor openings during punch-list inspection",
        "expected_cause": "fall_from_height",
        "expected_activity": "working_at_height",
    },
]


def _load_train_pool_only(config: dict[str, Any]) -> tuple[pd.DataFrame, str, Path]:
    """Load train_pool.csv only, asserting strict test-vault isolation."""
    splits_dir = Path(config["paths"]["splits_dir"])
    train_path = splits_dir / "train_pool.csv"
    assert ".test_coded_vault" not in str(train_path), "Leakage guard: .test_coded_vault is forbidden."
    assert train_path.name == "train_pool.csv", f"Expected train_pool.csv, got {train_path}"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}")

    df = pd.read_csv(train_path, low_memory=False)
    narr_col = detect_narrative_column(df)
    return df, narr_col, train_path


def _extract_train_pool(
    df: pd.DataFrame,
    narr_col: str,
    cache_jsonl: Path | None = Path("outputs/checkpoints/train_pool_extractions.jsonl"),
) -> pd.DataFrame:
    """Run deterministic extraction over train_pool.csv and cache records to disk."""
    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        rec_id = str(row["record_id"]).strip() if "record_id" in df.columns else f"ROW-{idx}"
        narr = str(row[narr_col]) if pd.notna(row[narr_col]) else ""
        ext = extract_record_rule_fallback(record_id=rec_id, narrative=narr)
        dumped = ext.model_dump()
        rows.append(
            {
                "record_id": rec_id,
                "cause": dumped["cause"].value if hasattr(dumped["cause"], "value") else str(dumped["cause"]),
                "activity_category": (
                    dumped["activity_category"].value
                    if hasattr(dumped["activity_category"], "value")
                    else str(dumped["activity_category"])
                ),
                "equipment_category": (
                    dumped["equipment_category"].value
                    if hasattr(dumped["equipment_category"], "value")
                    else str(dumped["equipment_category"])
                ),
                "missing_control_category": (
                    dumped["missing_control_category"].value
                    if hasattr(dumped["missing_control_category"], "value")
                    else str(dumped["missing_control_category"])
                ),
            }
        )

    if cache_jsonl is not None:
        cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with cache_jsonl.open("w", encoding="utf-8") as fh:
            for item in rows:
                fh.write(json.dumps(item) + "\n")

    ext_df = pd.DataFrame(rows)
    out = df.reset_index(drop=True).copy()
    for col in ("cause", "activity_category", "equipment_category", "missing_control_category"):
        out[col] = ext_df[col]
    return out


def _classify_severity(row: pd.Series, narr_col: str) -> str:
    deg = str(row.get("degree_of_injury", "")).strip()
    if deg.lower() == "fatal":
        return "Fatal"
    narr = str(row.get(narr_col, "") or "")
    if re.search(r"\bhospital\w*\b|\badmitted\b", narr, flags=re.IGNORECASE):
        return "Nonfatal (Hospitalized)"
    return "Nonfatal (Other / Unspecified)"


def run_severity_analysis(
    enriched_df: pd.DataFrame,
    narr_col: str,
    output_json: Path = Path("outputs/reports/severity_analysis.json"),
) -> dict[str, Any]:
    """Task 3: Cross-tabulate (activity_category, cause) vs OSHA severity with bias analysis."""
    df = enriched_df.copy()
    df["severity_bucket"] = df.apply(lambda r: _classify_severity(r, narr_col), axis=1)
    df["is_fatal"] = df["severity_bucket"] == "Fatal"
    df["is_hospitalized"] = df["severity_bucket"] == "Nonfatal (Hospitalized)"
    df["is_fatal_or_hospitalized"] = df["is_fatal"] | df["is_hospitalized"]

    grouped = (
        df.groupby(["activity_category", "cause"], dropna=False)
        .agg(
            total_incidents=("record_id", "count"),
            fatal_count=("is_fatal", "sum"),
            hospitalized_count=("is_hospitalized", "sum"),
            fatal_or_hospitalized_count=("is_fatal_or_hospitalized", "sum"),
        )
        .reset_index()
    )
    grouped["nonfatal_other_count"] = grouped["total_incidents"] - grouped["fatal_or_hospitalized_count"]
    grouped["fatality_share_in_incidents"] = (grouped["fatal_count"] / grouped["total_incidents"]).round(4)
    grouped["fatal_or_hosp_share_in_incidents"] = (
        grouped["fatal_or_hospitalized_count"] / grouped["total_incidents"]
    ).round(4)

    by_fatal_or_hosp = grouped.sort_values(
        ["fatal_or_hospitalized_count", "fatal_count", "total_incidents"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    by_fatal = grouped.sort_values(
        ["fatal_count", "total_incidents"],
        ascending=[False, False],
    ).reset_index(drop=True)

    severity_counts = {str(k): int(v) for k, v in df["severity_bucket"].value_counts().items()}
    degree_counts = {str(k): int(v) for k, v in df["degree_of_injury"].fillna("<MISSING>").value_counts().items()}

    report = {
        "corpus_source": "data/splits/train_pool.csv",
        "total_incidents": int(len(df)),
        "degree_of_injury_counts": degree_counts,
        "severity_bucket_counts": severity_counts,
        "top_fatal_or_hospitalized_pairs": by_fatal_or_hosp.head(15).to_dict(orient="records"),
        "top_fatal_pairs": by_fatal.head(10).to_dict(orient="records"),
        "full_activity_cause_crosstab": by_fatal_or_hosp.to_dict(orient="records"),
        "what_this_data_can_and_cannot_say": {
            "summary": (
                "Incident-only OSHA logs measure the share of reported severe events, NOT true per-hour "
                "activity risk, because exposure denominators (worker-hours or headcount per activity) "
                "and minor/near-miss events are unobserved."
            ),
            "cannot_measure": [
                "True incidence rate (injuries per 100,000 worker-hours) for any activity or trade, because train_pool.csv has no exposure denominators (hours worked, crew size, or task frequency).",
                "Comparative baseline safety between common tasks and rare tasks: high counts in common activities may reflect greater exposure hours rather than higher per-hour hazard.",
                "Near-miss and minor first-aid rates: OSHA abstracts are heavily skewed toward reportable fatalities and in-patient hospitalizations, creating severe-outcome selection and reporting bias.",
            ],
            "can_measure": [
                "Which (activity_category, cause) combinations dominate reported severe OSHA incidents in train_pool.csv (e.g., working_at_height + fall_from_height).",
                "Conditional severity mix within reported incidents (Fatal vs Nonfatal Hospitalized vs Nonfatal Other).",
                "Co-occurring equipment, body parts, and missing controls to inform targeted pre-task briefings.",
            ],
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_coded_consistency_check(
    enriched_df: pd.DataFrame,
    output_json: Path = Path("outputs/reports/coded_consistency_check.json"),
) -> dict[str, Any]:
    """Task 2: Cross-tabulate extracted fields vs OSHA coded columns on train_pool.csv."""
    df = enriched_df.copy()
    part_col = "part_of_body.1" if "part_of_body.1" in df.columns else "part_of_body"
    event_col = "event_type.1" if "event_type.1" in df.columns else "event_type"
    end_use_col = "construction_end_use" if "construction_end_use" in df.columns else "con_end"

    df["_part_label"] = df[part_col].fillna("<MISSING>").astype(str).str.strip().replace("", "<BLANK>")
    df["_event_label"] = df[event_col].fillna("<MISSING>").astype(str).str.strip().replace("", "<BLANK>")
    df["_end_use_label"] = df[end_use_col].fillna("<MISSING>").astype(str).str.strip().replace("", "<UNSPECIFIED_OR_NON_CONST>")

    def _top_crosstab(col_a: str, col_b: str, top_n: int = 20) -> list[dict[str, Any]]:
        ct = (
            df.groupby([col_a, col_b], dropna=False)
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .head(top_n)
        )
        return ct.to_dict(orient="records")

    # Sanity-check consistency rules comparing extracted fields against OSHA coded fields
    fall_sub = df[df["cause"] == "fall_from_height"]
    fall_match = int(fall_sub["_event_label"].str.contains("fall", case=False, na=False).sum())

    struck_sub = df[df["cause"] == "struck_by"]
    struck_match = int(struck_sub["_event_label"].str.contains("struck", case=False, na=False).sum())

    caught_sub = df[df["cause"] == "caught_in_or_between"]
    caught_match = int(caught_sub["_event_label"].str.contains("caught", case=False, na=False).sum())

    elec_sub = df[df["cause"] == "electrocution"]
    elec_match = int(elec_sub["_event_label"].str.contains("shock|electro", case=False, na=False).sum())

    saw_sub = df[df["equipment_category"] == "power_tool_saw_drill"]
    saw_hand_finger = int(saw_sub["_part_label"].str.contains("finger|hand|thumb|wrist|arm", case=False, na=False).sum())

    scaff_sub = df[df["equipment_category"] == "scaffold_ladder_elevated"]
    scaff_fall = int(scaff_sub["_event_label"].str.contains("fall", case=False, na=False).sum())

    report = {
        "corpus_source": "data/splits/train_pool.csv",
        "total_rows": int(len(df)),
        "coded_columns_checked": [part_col, end_use_col, event_col],
        "consistency_sanity_metrics": {
            "fall_from_height_vs_osha_fall_event": {
                "extracted_count": int(len(fall_sub)),
                "matching_osha_event_count": fall_match,
                "agreement_rate": round(fall_match / len(fall_sub), 4) if len(fall_sub) else 0.0,
            },
            "struck_by_vs_osha_struck_event": {
                "extracted_count": int(len(struck_sub)),
                "matching_osha_event_count": struck_match,
                "agreement_rate": round(struck_match / len(struck_sub), 4) if len(struck_sub) else 0.0,
            },
            "caught_in_or_between_vs_osha_caught_event": {
                "extracted_count": int(len(caught_sub)),
                "matching_osha_event_count": caught_match,
                "agreement_rate": round(caught_match / len(caught_sub), 4) if len(caught_sub) else 0.0,
            },
            "electrocution_vs_osha_shock_event": {
                "extracted_count": int(len(elec_sub)),
                "matching_osha_event_count": elec_match,
                "agreement_rate": round(elec_match / len(elec_sub), 4) if len(elec_sub) else 0.0,
            },
            "power_tool_saw_drill_vs_upper_extremity_body_part": {
                "extracted_count": int(len(saw_sub)),
                "hand_finger_arm_count": saw_hand_finger,
                "share": round(saw_hand_finger / len(saw_sub), 4) if len(saw_sub) else 0.0,
            },
            "scaffold_ladder_elevated_vs_osha_fall_event": {
                "extracted_count": int(len(scaff_sub)),
                "matching_osha_fall_count": scaff_fall,
                "share": round(scaff_fall / len(scaff_sub), 4) if len(scaff_sub) else 0.0,
            },
        },
        "cause_vs_part_of_body_top20": _top_crosstab("cause", "_part_label", top_n=20),
        "cause_vs_event_type_top20": _top_crosstab("cause", "_event_label", top_n=20),
        "equipment_vs_construction_end_use_top20": _top_crosstab("equipment_category", "_end_use_label", top_n=20),
        "equipment_vs_part_of_body_top20": _top_crosstab("equipment_category", "_part_label", top_n=20),
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_20_query_pretask_benchmark(
    config: dict[str, Any],
    train_df: pd.DataFrame,
    narr_col: str,
    use_llm: bool = False,
    top_k: int = 3,
    output_json: Path = Path("outputs/reports/pretask_20_queries.json"),
) -> dict[str, Any]:
    """Task 4: Run 20 pre-task queries over train_pool.csv and verify record_id citations."""
    retriever = HybridIncidentRetriever.from_train_pool(config)
    valid_records = {
        str(r["record_id"]).strip(): str(r[narr_col])
        for _, r in train_df.iterrows()
    }

    base_url, model_name, api_key = resolve_llm_env() if use_llm else ("", "", "")

    results: list[dict[str, Any]] = []
    verified_citations_total = 0
    total_matches = 0
    top1_cause_hits = 0
    top3_cause_hits = 0
    extracted_cause_hits = 0
    extracted_activity_hits = 0

    for spec in BENCHMARK_QUERIES_20:
        out = build_pretask_warning(
            task_description=spec["query"],
            config=config,
            top_k=top_k,
            llm_base_url=base_url,
            llm_model=model_name,
            llm_api_key=api_key,
            retriever=retriever,
        )
        matches = out["top_historical_matches"]
        all_grounded = True
        for m in matches:
            total_matches += 1
            rec_id = str(m["record_id"])
            excerpt_prefix = str(m["narrative_excerpt"]).rstrip(".")
            if rec_id in valid_records and excerpt_prefix[:80] in valid_records[rec_id]:
                verified_citations_total += 1
            else:
                all_grounded = False

        prof = out["extracted_profile"]
        match_causes = [m["cause"] for m in matches]
        exp_cause = spec["expected_cause"]
        exp_act = spec["expected_activity"]

        top1_hit = bool(match_causes and match_causes[0] == exp_cause)
        top3_hit = exp_cause in match_causes
        ext_cause_hit = prof["cause"] == exp_cause
        ext_act_hit = prof["activity_category"] == exp_act

        top1_cause_hits += int(top1_hit)
        top3_cause_hits += int(top3_hit)
        extracted_cause_hits += int(ext_cause_hit)
        extracted_activity_hits += int(ext_act_hit)

        results.append(
            {
                "query_id": spec["id"],
                "query": spec["query"],
                "expected_cause": exp_cause,
                "expected_activity": exp_act,
                "extraction_source": out["extraction_source"],
                "extracted_profile": {
                    "cause": prof["cause"],
                    "activity_category": prof["activity_category"],
                    "equipment_category": prof["equipment_category"],
                    "missing_control_category": prof["missing_control_category"],
                },
                "dominant_causes": out["dominant_causes"],
                "equipment_risks": out["equipment_risks"],
                "missing_controls": out["missing_controls"],
                "recommended_checklist": out["recommended_checklist"],
                "top_historical_matches": matches,
                "audit": {
                    "all_citations_grounded_in_train_pool": all_grounded,
                    "top1_cause_matches_expected": top1_hit,
                    "any_top3_cause_matches_expected": top3_hit,
                    "extracted_cause_matches_expected": ext_cause_hit,
                    "extracted_activity_matches_expected": ext_act_hit,
                    "human_relevance_rating_1_to_5": None,
                    "reviewer_notes": "",
                },
            }
        )

    summary = {
        "corpus_source": "data/splits/train_pool.csv",
        "retrieval_method": "hybrid_bm25_tfidf_rrf",
        "total_queries": len(results),
        "top_k": top_k,
        "total_returned_citations": total_matches,
        "verified_train_pool_citations": verified_citations_total,
        "citation_grounding_rate": round(verified_citations_total / total_matches, 4) if total_matches else 0.0,
        "top1_expected_cause_hit_rate": round(top1_cause_hits / len(results), 4),
        "top3_expected_cause_hit_rate": round(top3_cause_hits / len(results), 4),
        "extracted_cause_match_rate": round(extracted_cause_hits / len(results), 4),
        "extracted_activity_match_rate": round(extracted_activity_hits / len(results), 4),
        "queries": results,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_all(config_path: str = "configs/config.yaml", use_llm: bool = False) -> dict[str, Any]:
    """Run all Case 5 offline analyses strictly over train_pool.csv."""
    cfg = load_config(config_path)
    train_df, narr_col, train_path = _load_train_pool_only(cfg)
    enriched_df = _extract_train_pool(train_df, narr_col)

    severity_res = run_severity_analysis(enriched_df, narr_col)
    consistency_res = run_coded_consistency_check(enriched_df)
    benchmark_res = run_20_query_pretask_benchmark(cfg, train_df, narr_col, use_llm=use_llm, top_k=3)

    return {
        "train_pool_path": str(train_path),
        "train_rows": int(len(train_df)),
        "severity_top3": severity_res["top_fatal_or_hospitalized_pairs"][:3],
        "consistency_metrics": consistency_res["consistency_sanity_metrics"],
        "pretask_20_summary": {
            "total_queries": benchmark_res["total_queries"],
            "citation_grounding_rate": benchmark_res["citation_grounding_rate"],
            "top1_expected_cause_hit_rate": benchmark_res["top1_expected_cause_hit_rate"],
            "top3_expected_cause_hit_rate": benchmark_res["top3_expected_cause_hit_rate"],
            "extracted_activity_match_rate": benchmark_res["extracted_activity_match_rate"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SiteShield Case 5 offline analyses over train_pool.csv.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--use-llm", action="store_true", help="Optionally use configured LLM for the 20 pre-task queries.")
    args = parser.parse_args()

    summary = run_all(config_path=args.config, use_llm=args.use_llm)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
