"""Structured extraction schema for SiteShield accident narratives."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class CauseCategory(str, Enum):
    """Primary hazard cause aligned with OSHA Focus Four plus 'other'."""

    FALL_FROM_HEIGHT = "fall_from_height"
    STRUCK_BY = "struck_by"
    CAUGHT_IN_OR_BETWEEN = "caught_in_or_between"
    ELECTROCUTION = "electrocution"
    OTHER = "other"


class ActivityCategory(str, Enum):
    """High-level construction/site activity buckets for stable evaluation."""

    WORKING_AT_HEIGHT = "working_at_height"
    LIFTING_AND_CRANE_OPS = "lifting_and_crane_ops"
    EXCAVATION_AND_TRENCHING = "excavation_and_trenching"
    FORMWORK_AND_CONCRETE = "formwork_and_concrete"
    ELECTRICAL_AND_UTILITIES = "electrical_and_utilities"
    DEMOLITION_AND_SITE_PREP = "demolition_and_site_prep"
    MATERIAL_HANDLING_AND_HAULING = "material_handling_and_hauling"
    OTHER = "other"


class EquipmentCategory(str, Enum):
    """Broad equipment/asset groups involved in the incident."""

    SCAFFOLD_LADDER_ELEVATED = "scaffold_ladder_elevated"
    CRANE_HOIST_RIGGING = "crane_hoist_rigging"
    EXCAVATOR_HEAVY_MACHINERY = "excavator_heavy_machinery"
    POWER_TOOL_SAW_DRILL = "power_tool_saw_drill"
    ELECTRICAL_WIRING_PANEL = "electrical_wiring_panel"
    VEHICLE_FORKLIFT_TRUCK = "vehicle_forklift_truck"
    NONE_OR_UNSPECIFIED = "none_or_unspecified"
    OTHER = "other"


class MissingControlCategory(str, Enum):
    """Preventive safeguard/control that was absent, bypassed, or inadequate."""

    FALL_PROTECTION_GUARDRAIL_HARNESS = "fall_protection_guardrail_harness"
    LOCKOUT_TAGOUT_DEENERGIZATION = "lockout_tagout_deenergization"
    TRENCH_SHORING_SLOPING_PROTECTIVE = "trench_shoring_sloping_protective"
    MACHINE_GUARDING_SAFE_DISTANCE = "machine_guarding_safe_distance"
    RIGGING_LOAD_INSPECTION_EXCLUSION = "rigging_load_inspection_exclusion"
    PPE_TRAINING_SITE_PROCEDURE = "ppe_training_site_procedure"
    UNSPECIFIED_IN_TEXT = "unspecified_in_text"
    OTHER = "other"


class AccidentExtraction(BaseModel):
    """Structured fields extracted from a single accident narrative."""

    record_id: str = Field(..., min_length=1, description="Unique record identifier.")
    cause: CauseCategory = Field(..., description="Primary hazard cause (Focus Four + other).")
    secondary_causes: list[CauseCategory] = Field(
        default_factory=list,
        description="Optional additional causes if multiple distinct hazards occurred.",
    )
    activity_category: ActivityCategory = Field(..., description="Normalized site activity group.")
    activity_detail: str = Field(
        ...,
        min_length=1,
        max_length=240,
        description="Concise phrase describing what the worker was doing.",
    )
    equipment_category: EquipmentCategory = Field(..., description="Broad equipment group.")
    equipment_detail: str = Field(
        default="none_or_unspecified",
        max_length=240,
        description="Specific equipment/tool/structure mentioned in the narrative.",
    )
    missing_control_category: MissingControlCategory = Field(
        ...,
        description="Primary missing/failed preventive control.",
    )
    missing_control_detail: str = Field(
        default="unspecified_in_text",
        max_length=300,
        description="Preventive control stated or directly implied by the narrative.",
    )
    evidence_quote: str = Field(
        default="",
        max_length=400,
        description="Short verbatim snippet from the narrative supporting the extraction.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Annotator or extractor confidence given narrative clarity.",
    )

    @field_validator("secondary_causes")
    @classmethod
    def deduplicate_secondary(cls, v: list[CauseCategory], info) -> list[CauseCategory]:
        primary = info.data.get("cause")
        seen: list[CauseCategory] = []
        for item in v:
            if item != primary and item not in seen:
                seen.append(item)
        return seen


def export_schema_spec(output_path: str | Path = "configs/schema_spec.json") -> Path:
    """Export enum vocabularies and JSON schema to disk for reference."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "cause_categories": [e.value for e in CauseCategory],
        "activity_categories": [e.value for e in ActivityCategory],
        "equipment_categories": [e.value for e in EquipmentCategory],
        "missing_control_categories": [e.value for e in MissingControlCategory],
        "json_schema": AccidentExtraction.model_json_schema(),
    }
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    out = export_schema_spec()
    print(f"Exported schema spec to {out}")
