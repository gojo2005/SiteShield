"""Structured schema extraction and pre-task warning helper for SiteShield."""

from __future__ import annotations

import argparse
from enum import Enum
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

import pandas as pd

from siteshield.baselines import (
    classify_activity_rule,
    classify_cause_rule,
    classify_equipment_rule,
    classify_missing_control_rule,
)
from siteshield.eda import detect_narrative_column
from siteshield.env_loader import load_project_env
from siteshield.retrieval import HybridIncidentRetriever, build_actionable_checklist
from siteshield.schema import (
    AccidentExtraction,
    ActivityCategory,
    CauseCategory,
    EquipmentCategory,
    MissingControlCategory,
)
from siteshield.split import load_config


_CAUSE_ALIASES: dict[str, str] = {
    "fall": CauseCategory.FALL_FROM_HEIGHT.value,
    "falls": CauseCategory.FALL_FROM_HEIGHT.value,
    "fall_to_lower_level": CauseCategory.FALL_FROM_HEIGHT.value,
    "falls_from_height": CauseCategory.FALL_FROM_HEIGHT.value,
    "fall_from_elevation": CauseCategory.FALL_FROM_HEIGHT.value,
    "slip_trip_fall": CauseCategory.FALL_FROM_HEIGHT.value,
    "struck": CauseCategory.STRUCK_BY.value,
    "struck_by_object": CauseCategory.STRUCK_BY.value,
    "hit_by": CauseCategory.STRUCK_BY.value,
    "caught_in": CauseCategory.CAUGHT_IN_OR_BETWEEN.value,
    "caught_between": CauseCategory.CAUGHT_IN_OR_BETWEEN.value,
    "caught_in_between": CauseCategory.CAUGHT_IN_OR_BETWEEN.value,
    "caught_in_or_between": CauseCategory.CAUGHT_IN_OR_BETWEEN.value,
    "pinched": CauseCategory.CAUGHT_IN_OR_BETWEEN.value,
    "crushed": CauseCategory.CAUGHT_IN_OR_BETWEEN.value,
    "electrical": CauseCategory.ELECTROCUTION.value,
    "electric_shock": CauseCategory.ELECTROCUTION.value,
    "electrical_shock": CauseCategory.ELECTROCUTION.value,
    "arc_flash": CauseCategory.ELECTROCUTION.value,
}

_ACTIVITY_ALIASES: dict[str, str] = {
    "working_at_heights": ActivityCategory.WORKING_AT_HEIGHT.value,
    "work_at_height": ActivityCategory.WORKING_AT_HEIGHT.value,
    "roofing": ActivityCategory.WORKING_AT_HEIGHT.value,
    "scaffolding": ActivityCategory.WORKING_AT_HEIGHT.value,
    "lifting_crane_ops": ActivityCategory.LIFTING_AND_CRANE_OPS.value,
    "crane_ops": ActivityCategory.LIFTING_AND_CRANE_OPS.value,
    "crane_operations": ActivityCategory.LIFTING_AND_CRANE_OPS.value,
    "rigging": ActivityCategory.LIFTING_AND_CRANE_OPS.value,
    "excavation_trenching": ActivityCategory.EXCAVATION_AND_TRENCHING.value,
    "trenching": ActivityCategory.EXCAVATION_AND_TRENCHING.value,
    "excavation": ActivityCategory.EXCAVATION_AND_TRENCHING.value,
    "formwork_concrete": ActivityCategory.FORMWORK_AND_CONCRETE.value,
    "concrete": ActivityCategory.FORMWORK_AND_CONCRETE.value,
    "electrical_utilities": ActivityCategory.ELECTRICAL_AND_UTILITIES.value,
    "electrical_work": ActivityCategory.ELECTRICAL_AND_UTILITIES.value,
    "demolition_site_prep": ActivityCategory.DEMOLITION_AND_SITE_PREP.value,
    "demolition": ActivityCategory.DEMOLITION_AND_SITE_PREP.value,
    "site_prep": ActivityCategory.DEMOLITION_AND_SITE_PREP.value,
    "material_handling_hauling": ActivityCategory.MATERIAL_HANDLING_AND_HAULING.value,
    "material_handling": ActivityCategory.MATERIAL_HANDLING_AND_HAULING.value,
    "hauling": ActivityCategory.MATERIAL_HANDLING_AND_HAULING.value,
}

_EQUIPMENT_ALIASES: dict[str, str] = {
    "scaffold": EquipmentCategory.SCAFFOLD_LADDER_ELEVATED.value,
    "ladder": EquipmentCategory.SCAFFOLD_LADDER_ELEVATED.value,
    "aerial_lift": EquipmentCategory.SCAFFOLD_LADDER_ELEVATED.value,
    "scaffold_ladder": EquipmentCategory.SCAFFOLD_LADDER_ELEVATED.value,
    "crane": EquipmentCategory.CRANE_HOIST_RIGGING.value,
    "hoist": EquipmentCategory.CRANE_HOIST_RIGGING.value,
    "rigging": EquipmentCategory.CRANE_HOIST_RIGGING.value,
    "excavator": EquipmentCategory.EXCAVATOR_HEAVY_MACHINERY.value,
    "heavy_machinery": EquipmentCategory.EXCAVATOR_HEAVY_MACHINERY.value,
    "backhoe": EquipmentCategory.EXCAVATOR_HEAVY_MACHINERY.value,
    "power_tool": EquipmentCategory.POWER_TOOL_SAW_DRILL.value,
    "saw": EquipmentCategory.POWER_TOOL_SAW_DRILL.value,
    "drill": EquipmentCategory.POWER_TOOL_SAW_DRILL.value,
    "electrical_panel": EquipmentCategory.ELECTRICAL_WIRING_PANEL.value,
    "electrical_wiring": EquipmentCategory.ELECTRICAL_WIRING_PANEL.value,
    "wiring": EquipmentCategory.ELECTRICAL_WIRING_PANEL.value,
    "forklift": EquipmentCategory.VEHICLE_FORKLIFT_TRUCK.value,
    "truck": EquipmentCategory.VEHICLE_FORKLIFT_TRUCK.value,
    "vehicle": EquipmentCategory.VEHICLE_FORKLIFT_TRUCK.value,
    "none": EquipmentCategory.NONE_OR_UNSPECIFIED.value,
    "unspecified": EquipmentCategory.NONE_OR_UNSPECIFIED.value,
    "na": EquipmentCategory.NONE_OR_UNSPECIFIED.value,
    "n_a": EquipmentCategory.NONE_OR_UNSPECIFIED.value,
    "null": EquipmentCategory.NONE_OR_UNSPECIFIED.value,
}

_CONTROL_ALIASES: dict[str, str] = {
    "fall_protection": MissingControlCategory.FALL_PROTECTION_GUARDRAIL_HARNESS.value,
    "guardrail": MissingControlCategory.FALL_PROTECTION_GUARDRAIL_HARNESS.value,
    "harness": MissingControlCategory.FALL_PROTECTION_GUARDRAIL_HARNESS.value,
    "lockout_tagout": MissingControlCategory.LOCKOUT_TAGOUT_DEENERGIZATION.value,
    "loto": MissingControlCategory.LOCKOUT_TAGOUT_DEENERGIZATION.value,
    "deenergization": MissingControlCategory.LOCKOUT_TAGOUT_DEENERGIZATION.value,
    "trench_shoring": MissingControlCategory.TRENCH_SHORING_SLOPING_PROTECTIVE.value,
    "shoring": MissingControlCategory.TRENCH_SHORING_SLOPING_PROTECTIVE.value,
    "sloping": MissingControlCategory.TRENCH_SHORING_SLOPING_PROTECTIVE.value,
    "machine_guarding": MissingControlCategory.MACHINE_GUARDING_SAFE_DISTANCE.value,
    "safe_distance": MissingControlCategory.MACHINE_GUARDING_SAFE_DISTANCE.value,
    "rigging_inspection": MissingControlCategory.RIGGING_LOAD_INSPECTION_EXCLUSION.value,
    "load_inspection": MissingControlCategory.RIGGING_LOAD_INSPECTION_EXCLUSION.value,
    "ppe_training": MissingControlCategory.PPE_TRAINING_SITE_PROCEDURE.value,
    "ppe": MissingControlCategory.PPE_TRAINING_SITE_PROCEDURE.value,
    "training": MissingControlCategory.PPE_TRAINING_SITE_PROCEDURE.value,
    "unspecified": MissingControlCategory.UNSPECIFIED_IN_TEXT.value,
    "none": MissingControlCategory.UNSPECIFIED_IN_TEXT.value,
    "na": MissingControlCategory.UNSPECIFIED_IN_TEXT.value,
    "n_a": MissingControlCategory.UNSPECIFIED_IN_TEXT.value,
    "null": MissingControlCategory.UNSPECIFIED_IN_TEXT.value,
}


def resolve_llm_env() -> tuple[str, str, str]:
    """Load project .env (overriding stale placeholders) and read LLM settings."""
    load_project_env(override=True)
    base_url = (os.getenv("SITESHILD_LLM_BASE_URL") or os.getenv("SITESHIELD_LLM_BASE_URL") or "").strip()
    model = (os.getenv("SITESHILD_LLM_MODEL") or os.getenv("SITESHIELD_LLM_MODEL") or "").strip()
    api_key = (os.getenv("SITESHILD_LLM_API_KEY") or os.getenv("SITESHIELD_LLM_API_KEY") or "").strip()
    return base_url, model, api_key


def _split_sentences_clean(text: str) -> list[str]:
    normalized = " ".join(text.strip().split())
    if not normalized:
        return []
    protected = re.sub(r"\b([ap])\.m\.", r"\1m", normalized, flags=re.IGNORECASE)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]
    return parts if parts else [normalized]


def _extract_evidence_quote(text: str, max_len: int = 180) -> str:
    sentences = _split_sentences_clean(text)
    if not sentences:
        return ""
    return sentences[0][:max_len]


def _extract_detail_phrase(text: str, default: str, max_len: int = 140) -> str:
    sentences = _split_sentences_clean(text)
    if not sentences:
        return default
    chosen = sentences[1] if len(sentences) > 1 else sentences[0]
    return chosen[:max_len]


def _normalize_enum_value(
    raw_val: Any,
    enum_cls: type[Enum],
    default_val: str,
    aliases: dict[str, str],
) -> str:
    """Map enum names, case-insensitive strings, and space/hyphen variants to exact .value."""
    if isinstance(raw_val, enum_cls):
        return str(raw_val.value)

    raw_str = str(raw_val or "").strip()
    if not raw_str:
        return default_val

    by_value = {str(e.value).lower(): str(e.value) for e in enum_cls}
    by_name = {str(e.name).lower(): str(e.value) for e in enum_cls}

    lower = raw_str.lower()
    if lower in by_value:
        return by_value[lower]
    if lower in by_name:
        return by_name[lower]

    snake = re.sub(r"[^a-z0-9]+", "_", lower).strip("_")
    if snake in by_value:
        return by_value[snake]
    if snake in by_name:
        return by_name[snake]
    if snake in aliases:
        return aliases[snake]

    # Token-overlap fallback for minor paraphrases containing exact enum keywords
    snake_tokens = set(snake.split("_"))
    for val in by_value.values():
        val_tokens = set(val.split("_")) - {"and", "or", "in", "from"}
        if val_tokens and val_tokens.issubset(snake_tokens):
            return val

    return default_val


def _normalize_llm_payload(
    raw_obj: dict[str, Any],
    record_id: str,
    narrative: str,
) -> dict[str, Any]:
    """Normalize raw LLM JSON into schema-exact AccidentExtraction fields before validation."""
    cause = _normalize_enum_value(
        raw_obj.get("cause"),
        CauseCategory,
        CauseCategory.OTHER.value,
        _CAUSE_ALIASES,
    )
    activity_category = _normalize_enum_value(
        raw_obj.get("activity_category"),
        ActivityCategory,
        ActivityCategory.OTHER.value,
        _ACTIVITY_ALIASES,
    )
    equipment_category = _normalize_enum_value(
        raw_obj.get("equipment_category"),
        EquipmentCategory,
        EquipmentCategory.NONE_OR_UNSPECIFIED.value,
        _EQUIPMENT_ALIASES,
    )
    missing_control_category = _normalize_enum_value(
        raw_obj.get("missing_control_category"),
        MissingControlCategory,
        MissingControlCategory.UNSPECIFIED_IN_TEXT.value,
        _CONTROL_ALIASES,
    )

    raw_sec = raw_obj.get("secondary_causes", [])
    if isinstance(raw_sec, str):
        sec_items = [s.strip() for s in raw_sec.split(",") if s.strip()]
    elif isinstance(raw_sec, list):
        sec_items = raw_sec
    else:
        sec_items = []
    secondary_causes = [
        _normalize_enum_value(item, CauseCategory, CauseCategory.OTHER.value, _CAUSE_ALIASES)
        for item in sec_items
        if str(item or "").strip()
    ]

    rec_id = str(raw_obj.get("record_id") or record_id or "UNKNOWN").strip() or "UNKNOWN"

    act_detail = " ".join(str(raw_obj.get("activity_detail") or "").split())
    if not act_detail:
        act_detail = _extract_detail_phrase(narrative, default=activity_category.replace("_", " "), max_len=240)
    act_detail = act_detail[:240]

    eq_detail = " ".join(str(raw_obj.get("equipment_detail") or "").split()) or equipment_category
    eq_detail = eq_detail[:240]

    ctrl_detail = " ".join(str(raw_obj.get("missing_control_detail") or "").split()) or missing_control_category
    ctrl_detail = ctrl_detail[:300]

    evidence_quote = " ".join(str(raw_obj.get("evidence_quote") or "").split())
    if not evidence_quote:
        evidence_quote = _extract_evidence_quote(narrative, max_len=180)
    evidence_quote = evidence_quote[:400]

    conf = str(raw_obj.get("confidence") or "medium").strip().lower()
    if conf not in {"high", "medium", "low"}:
        conf = "medium"

    return {
        "record_id": rec_id,
        "cause": cause,
        "secondary_causes": secondary_causes,
        "activity_category": activity_category,
        "activity_detail": act_detail,
        "equipment_category": equipment_category,
        "equipment_detail": eq_detail,
        "missing_control_category": missing_control_category,
        "missing_control_detail": ctrl_detail,
        "evidence_quote": evidence_quote,
        "confidence": conf,
    }


def _build_llm_messages(record_id: str, narrative: str) -> list[dict[str, str]]:
    """Build compact prompt with explicit allowed enum values and 2 OSHA few-shot examples."""
    cause_vals = "|".join(e.value for e in CauseCategory)
    activity_vals = "|".join(e.value for e in ActivityCategory)
    equipment_vals = "|".join(e.value for e in EquipmentCategory)
    control_vals = "|".join(e.value for e in MissingControlCategory)

    system_msg = (
        "Extract OSHA construction accident JSON. Use ONLY exact snake_case values; never invent facts.\n"
        f"cause: {cause_vals}\n"
        f"secondary_causes: list of [{cause_vals}]\n"
        f"activity_category: {activity_vals}\n"
        f"equipment_category: {equipment_vals}\n"
        f"missing_control_category: {control_vals}\n"
        "confidence: high|medium|low\n"
        "Also include: record_id, activity_detail, equipment_detail, missing_control_detail, evidence_quote."
    )

    ex1_out = json.dumps(
        {
            "record_id": "EX-1",
            "cause": "fall_from_height",
            "secondary_causes": [],
            "activity_category": "working_at_height",
            "activity_detail": "installing roof decking from extension ladder",
            "equipment_category": "scaffold_ladder_elevated",
            "equipment_detail": "extension ladder",
            "missing_control_category": "fall_protection_guardrail_harness",
            "missing_control_detail": "no fall protection or tie-off",
            "evidence_quote": "installing roof decking from an extension ladder without fall protection",
            "confidence": "high",
        },
        separators=(",", ":"),
    )
    ex2_out = json.dumps(
        {
            "record_id": "EX-2",
            "cause": "electrocution",
            "secondary_causes": [],
            "activity_category": "electrical_and_utilities",
            "activity_detail": "opening energized 480V panel",
            "equipment_category": "electrical_wiring_panel",
            "equipment_detail": "480V distribution panel",
            "missing_control_category": "lockout_tagout_deenergization",
            "missing_control_detail": "no lockout/tagout",
            "evidence_quote": "opened an energized 480V panel without lockout/tagout",
            "confidence": "high",
        },
        separators=(",", ":"),
    )

    user_msg = (
        'Ex1: "Worker installing roof decking from an extension ladder without fall protection fell 18 ft." -> '
        f"{ex1_out}\n"
        'Ex2: "Electrician opened an energized 480V panel without lockout/tagout and was shocked." -> '
        f"{ex2_out}\n\n"
        f'Extract JSON for record_id="{record_id}":\n{narrative}'
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _strip_json_fences(content: str) -> str:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_json_object(content: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(content)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Response content does not contain a JSON object")


def extract_record_rule_fallback(
    record_id: str,
    narrative: str,
    confidence: str = "medium",
) -> AccidentExtraction:
    """Deterministic schema-valid extractor used when no LLM endpoint is configured."""
    text = (narrative or "").strip()
    cause_val = classify_cause_rule(text)
    activity_val = classify_activity_rule(text)
    equip_val = classify_equipment_rule(text)
    control_val = classify_missing_control_rule(text)

    secondary: list[CauseCategory] = []
    lower = text.lower()
    for cat in CauseCategory:
        if cat.value == cause_val:
            continue
        token = cat.value.replace("_", " ")
        if token in lower:
            secondary.append(cat)

    return AccidentExtraction(
        record_id=record_id or "UNKNOWN",
        cause=CauseCategory(cause_val),
        secondary_causes=secondary,
        activity_category=ActivityCategory(activity_val),
        activity_detail=_extract_detail_phrase(text, default=activity_val.replace("_", " ")),
        equipment_category=EquipmentCategory(equip_val),
        equipment_detail=_extract_detail_phrase(text, default=equip_val.replace("_", " ")),
        missing_control_category=MissingControlCategory(control_val),
        missing_control_detail=_extract_detail_phrase(text, default=control_val.replace("_", " ")),
        evidence_quote=_extract_evidence_quote(text),
        confidence=confidence if confidence in {"high", "medium", "low"} else "medium",
    )


def _parse_duration_seconds(raw: str | None) -> float | None:
    if not raw:
        return None
    text = raw.strip().lower()
    try:
        return float(text)
    except ValueError:
        pass
    total = 0.0
    matched = False
    for amount, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", text):
        matched = True
        val = float(amount)
        if unit == "ms":
            total += val / 1000.0
        elif unit == "s":
            total += val
        elif unit == "m":
            total += val * 60.0
        elif unit == "h":
            total += val * 3600.0
    return total if matched else None


def _call_openai_compatible_llm_with_status(
    messages: list[dict[str, str]],
    base_url: str,
    model: str,
    api_key: str,
    timeout_s: int = 30,
) -> tuple[dict[str, Any] | None, str | None]:
    """Call OpenAI-compatible chat completions endpoint and return (json_dict, error_reason)."""
    if not base_url or not model:
        return None, "llm_not_configured"

    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": messages,
    }
    if "gpt-oss" in model.lower():
        payload["reasoning_effort"] = "low"

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SiteShield/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    data_bytes = json.dumps(payload).encode("utf-8")
    max_attempts = 5
    for attempt in range(max_attempts):
        req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return _parse_json_object(content), None
        except urllib.error.HTTPError as exc:
            if exc.code in {429, 503} and attempt < max_attempts - 1:
                delay = 2.0 * (2**attempt)
                if exc.headers:
                    for hdr_name in ("Retry-After", "x-ratelimit-reset-tokens"):
                        parsed_delay = _parse_duration_seconds(exc.headers.get(hdr_name))
                        if parsed_delay is not None:
                            delay = max(delay, parsed_delay + 0.5)
                time.sleep(min(delay, 45.0))
                continue
            return None, f"http_{exc.code}"
        except TimeoutError as exc:
            if attempt < 1:
                time.sleep(1.0)
                continue
            return None, f"network_error:{type(exc).__name__}"
        except urllib.error.URLError as exc:
            return None, f"network_error:{type(exc).__name__}"
        except (KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
            return None, f"json_parse_error:{type(exc).__name__}"
    return None, "http_retry_exhausted"


def _call_openai_compatible_llm(
    prompt: str,
    base_url: str,
    model: str,
    api_key: str,
    timeout_s: int = 30,
) -> dict[str, Any] | None:
    """Backwards-compatible JSON extraction call to an OpenAI-compatible endpoint."""
    messages = [
        {
            "role": "system",
            "content": (
                "Extract a valid JSON object matching the AccidentExtraction schema "
                "for OSHA construction accident narratives. Never invent facts not in text."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    parsed, _ = _call_openai_compatible_llm_with_status(
        messages=messages,
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_s=timeout_s,
    )
    return parsed


def extract_record_with_meta(
    record_id: str,
    narrative: str,
    llm_base_url: str = "",
    llm_model: str = "",
    llm_api_key: str = "",
) -> tuple[AccidentExtraction, str, str | None]:
    """Extract AccidentExtraction and return (model, extraction_source, error_reason)."""
    if not llm_base_url or not llm_model:
        return (
            extract_record_rule_fallback(record_id=record_id, narrative=narrative),
            "rule_fallback",
            "llm_not_configured",
        )

    messages = _build_llm_messages(record_id=record_id, narrative=narrative)
    raw_obj, err = _call_openai_compatible_llm_with_status(
        messages=messages,
        base_url=llm_base_url,
        model=llm_model,
        api_key=llm_api_key,
    )
    if isinstance(raw_obj, dict):
        normalized = _normalize_llm_payload(raw_obj, record_id=record_id, narrative=narrative)
        try:
            return AccidentExtraction.model_validate(normalized), "llm", None
        except Exception as exc:
            err = f"validation_error:{type(exc).__name__}"

    return (
        extract_record_rule_fallback(record_id=record_id, narrative=narrative),
        "rule_fallback",
        err or "unknown_fallback",
    )


def extract_record(
    record_id: str,
    narrative: str,
    llm_base_url: str = "",
    llm_model: str = "",
    llm_api_key: str = "",
) -> AccidentExtraction:
    """Extract AccidentExtraction using optional LLM endpoint with rule fallback."""
    extraction, _, _ = extract_record_with_meta(
        record_id=record_id,
        narrative=narrative,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
    )
    return extraction


def build_pretask_warning(
    task_description: str,
    config: dict[str, Any],
    top_k: int = 5,
    llm_base_url: str = "",
    llm_model: str = "",
    llm_api_key: str = "",
    retriever: HybridIncidentRetriever | None = None,
) -> dict[str, Any]:
    """Run hybrid retrieval (BM25 + TF-IDF RRF) over train_pool.csv and produce pre-task warning."""
    active_retriever = retriever or HybridIncidentRetriever.from_train_pool(config)
    retrieval_out = active_retriever.search(task_description, top_k=top_k)

    extraction, source, err = extract_record_with_meta(
        record_id="PRETASK-QUERY",
        narrative=task_description,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
    )
    profile = extraction.model_dump()
    checklist = build_actionable_checklist(
        extracted_profile=profile,
        dominant_causes=retrieval_out["dominant_causes"],
        equipment_risks=retrieval_out["equipment_risks"],
        missing_controls=retrieval_out["missing_controls"],
    )

    return {
        "task_description": task_description,
        "retrieval_method": retrieval_out["retrieval_method"],
        "corpus_source": retrieval_out["corpus_source"],
        "corpus_size": retrieval_out["corpus_size"],
        "extraction_source": source,
        "extraction_error": err,
        "extracted_profile": profile,
        "dominant_causes": retrieval_out["dominant_causes"],
        "equipment_risks": retrieval_out["equipment_risks"],
        "missing_controls": retrieval_out["missing_controls"],
        "recommended_checklist": checklist,
        "top_historical_matches": retrieval_out["top_historical_matches"],
    }


def run_batch_extraction(
    config: dict[str, Any],
    input_csv: str | Path = "data/labels/test_150_labels_a.csv",
    limit: int = 10,
    output_jsonl: str | Path = "outputs/reports/extractions_sample.jsonl",
) -> dict[str, Any]:
    """Run schema-validated extraction on a subset of blind test narratives."""
    in_path = Path(input_csv)
    if not in_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {in_path}")
    if ".test_coded_vault" in str(in_path):
        raise RuntimeError("Leakage guard triggered: .test_coded_vault.csv is forbidden.")

    df = pd.read_csv(in_path, dtype=str).fillna("")
    narr_col = "abstract_text" if "abstract_text" in df.columns else detect_narrative_column(df)
    id_col = "record_id" if "record_id" in df.columns else ""

    base_url, model_name, api_key = resolve_llm_env()

    subset = df.head(limit)
    records: list[dict[str, Any]] = []
    llm_ok = 0
    fallback_cnt = 0
    error_counts: dict[str, int] = {}

    for i, (_, row) in enumerate(subset.iterrows()):
        rec_id = str(row[id_col]).strip() if id_col and str(row[id_col]).strip() else f"IDX-{i}"
        narr = str(row[narr_col]).strip()
        item, source, err = extract_record_with_meta(
            record_id=rec_id,
            narrative=narr,
            llm_base_url=base_url,
            llm_model=model_name,
            llm_api_key=api_key,
        )
        dumped = item.model_dump()
        dumped["extraction_source"] = source
        if err:
            dumped["fallback_reason"] = err
            error_counts[err] = error_counts.get(err, 0) + 1
        if source == "llm":
            llm_ok += 1
        else:
            fallback_cnt += 1
        records.append(dumped)

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    total = len(records)
    return {
        "records_extracted": total,
        "backend_mode": "llm_with_rule_fallback" if (base_url and model_name) else "rule_fallback_only",
        "llm_success_count": llm_ok,
        "rule_fallback_count": fallback_cnt,
        "llm_fallback_rate": round(fallback_cnt / total, 4) if total else 0.0,
        "error_reasons": error_counts,
        "output_jsonl": str(out_path),
        "sample": records[0] if records else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SiteShield structured extraction and pre-task warning.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--input-csv", default="data/labels/test_150_labels_a.csv", help="Input blind test CSV.")
    parser.add_argument("--limit", type=int, default=10, help="Number of records to extract.")
    parser.add_argument("--out", default="outputs/reports/extractions_sample.jsonl", help="Output JSONL path.")
    parser.add_argument("--task", default="", help="Optional pre-task description for historical warning lookup.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    batch_res = run_batch_extraction(cfg, input_csv=args.input_csv, limit=args.limit, output_jsonl=args.out)
    print("Batch extraction:", json.dumps(batch_res, indent=2))

    if args.task:
        base_url, model_name, api_key = resolve_llm_env()
        warn_res = build_pretask_warning(
            args.task,
            cfg,
            llm_base_url=base_url,
            llm_model=model_name,
            llm_api_key=api_key,
        )
        print("Pre-task warning:", json.dumps(warn_res, indent=2))


if __name__ == "__main__":
    main()
