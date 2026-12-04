"""Leak-free hybrid retrieval (Okapi BM25 + TF-IDF cosine via RRF) over train_pool.csv."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from siteshield.baselines import derive_weak_labels
from siteshield.eda import detect_narrative_column


_FORBIDDEN_FILENAMES = {
    ".test_coded_vault.csv",
    "test_blind.csv",
    "dev_pool.csv",
}

_CHECKLIST_BY_CAUSE: dict[str, list[str]] = {
    "fall_from_height": [
        "Verify 100% tie-off / personal fall arrest system or compliant guardrails before elevation.",
        "Inspect floor openings, skylights, and roof edges for covers or perimeter barriers.",
    ],
    "struck_by": [
        "Establish marked exclusion zones around overhead work, swinging loads, and moving equipment.",
        "Require high-visibility vests, hard hats, and eye/face protection in active work zones.",
    ],
    "caught_in_or_between": [
        "Verify lockout/tagout (LOTO) and machine guarding before servicing or clearing jams.",
        "Never place body parts between moving equipment, suspended loads, or pinch points.",
    ],
    "electrocution": [
        "Confirm de-energization, lockout/tagout, and zero-energy verification (test-before-touch).",
        "Maintain minimum approach distances from overhead power lines and energized panels.",
    ],
    "other": [
        "Conduct a pre-task Job Hazard Analysis (JHA) covering environmental, thermal, and chemical exposures.",
    ],
}

_CHECKLIST_BY_EQUIPMENT: dict[str, list[str]] = {
    "scaffold_ladder_elevated": [
        "Inspect scaffold planking, guardrails, and base plates; verify ladder angle (4:1) and 3-point contact.",
    ],
    "crane_hoist_rigging": [
        "Inspect slings, shackles, and rigging hardware; confirm crane load chart capacity and ground outriggers.",
    ],
    "excavator_heavy_machinery": [
        "Confirm spotter assignments, backup alarms, and swing-radius clearance around heavy machinery.",
    ],
    "power_tool_saw_drill": [
        "Verify blade/point-of-operation guards are intact and use appropriate PPE (eye, face, hearing).",
    ],
    "electrical_wiring_panel": [
        "Use insulated tools, arc-flash PPE, and verified LOTO locks/tags on panels and circuits.",
    ],
    "vehicle_forklift_truck": [
        "Enforce pedestrian/vehicle separation, wheel chocks, seatbelts, and speed limits.",
    ],
}

_CHECKLIST_BY_CONTROL: dict[str, list[str]] = {
    "fall_protection_guardrail_harness": [
        "Inspect full-body harnesses, lanyards, anchor points, and guardrail mid/top rails prior to task start.",
    ],
    "lockout_tagout_deenergization": [
        "Apply personal locks/tags to all energy isolation devices and verify zero stored energy.",
    ],
    "trench_shoring_sloping_protective": [
        "Inspect trench boxes, shoring, or sloping (>=5 ft depth) and verify competent-person sign-off.",
    ],
    "machine_guarding_safe_distance": [
        "Confirm fixed/interlocked machine guards are secured and maintain safe standoff distances.",
    ],
    "rigging_load_inspection_exclusion": [
        "Perform pre-lift rigging inspection and clear all personnel from under suspended loads.",
    ],
    "ppe_training_site_procedure": [
        "Hold toolbox talk confirming task-specific training, permit-to-work, and mandatory PPE.",
    ],
}


def _load_train_pool_strict(config: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Load train_pool.csv only, enforcing strict anti-leakage boundaries."""
    splits_dir = Path(config["paths"]["splits_dir"])
    train_path = splits_dir / "train_pool.csv"

    if train_path.name in _FORBIDDEN_FILENAMES or ".test_coded_vault" in str(train_path):
        raise RuntimeError(f"Leakage guard triggered: forbidden path {train_path}")
    if not train_path.exists():
        raise FileNotFoundError(f"Training pool not found at {train_path}")

    train_df = pd.read_csv(train_path, low_memory=False)
    narr_col = detect_narrative_column(train_df)

    coded_cols = set(config.get("splits", {}).get("coded_columns", []))
    if narr_col in coded_cols:
        raise RuntimeError(f"Leakage guard: narrative column '{narr_col}' is in coded_columns.")

    labeled_df = derive_weak_labels(train_df, narr_col)
    return labeled_df, narr_col


def _rank_summary(values: list[str]) -> list[dict[str, Any]]:
    """Aggregate category counts and shares in descending order."""
    if not values:
        return []
    total = len(values)
    counts = Counter(values)
    return [
        {
            "category": cat,
            "count": int(cnt),
            "share": round(cnt / total, 4),
        }
        for cat, cnt in counts.most_common()
    ]


def build_actionable_checklist(
    extracted_profile: dict[str, Any] | None,
    dominant_causes: list[dict[str, Any]],
    equipment_risks: list[dict[str, Any]],
    missing_controls: list[dict[str, Any]],
) -> list[str]:
    """Synthesize a deduplicated pre-task safety checklist from extracted + retrieved signals."""
    items: list[str] = []

    def _add(lines: list[str]) -> None:
        for line in lines:
            if line not in items:
                items.append(line)

    if extracted_profile:
        cause = str(extracted_profile.get("cause", ""))
        equip = str(extracted_profile.get("equipment_category", ""))
        ctrl = str(extracted_profile.get("missing_control_category", ""))
        _add(_CHECKLIST_BY_CAUSE.get(cause, []))
        _add(_CHECKLIST_BY_EQUIPMENT.get(equip, []))
        _add(_CHECKLIST_BY_CONTROL.get(ctrl, []))

    for entry in dominant_causes[:2]:
        _add(_CHECKLIST_BY_CAUSE.get(str(entry["category"]), []))
    for entry in equipment_risks[:2]:
        _add(_CHECKLIST_BY_EQUIPMENT.get(str(entry["category"]), []))
    for entry in missing_controls[:2]:
        _add(_CHECKLIST_BY_CONTROL.get(str(entry["category"]), []))

    if not items:
        _add(_CHECKLIST_BY_CAUSE["other"])
    return items[:8]


@dataclass
class HybridIncidentRetriever:
    """Hybrid Okapi BM25 + TF-IDF Cosine retriever fused with Reciprocal Rank Fusion (RRF)."""

    corpus_df: pd.DataFrame
    narrative_col: str
    count_vectorizer: CountVectorizer
    tf_matrix: csr_matrix
    doc_lens: np.ndarray
    avgdl: float
    bm25_idf: np.ndarray
    tfidf_vectorizer: TfidfVectorizer
    tfidf_matrix: csr_matrix
    k1: float = 1.5
    b: float = 0.75
    rrf_k: int = 60

    @classmethod
    def from_train_pool(
        cls,
        config: dict[str, Any],
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
    ) -> "HybridIncidentRetriever":
        """Build BM25 + TF-IDF indices strictly from train_pool.csv."""
        labeled_df, narr_col = _load_train_pool_strict(config)
        corpus = labeled_df[narr_col].fillna("").astype(str).tolist()

        count_vec = CountVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
            max_features=30000,
        )
        tf_matrix = count_vec.fit_transform(corpus).tocsr()
        doc_lens = np.asarray(tf_matrix.sum(axis=1)).ravel().astype(np.float64)
        avgdl = float(doc_lens.mean()) if len(doc_lens) > 0 else 1.0
        avgdl = max(avgdl, 1.0)

        n_docs = len(corpus)
        df_counts = np.asarray((tf_matrix > 0).sum(axis=0)).ravel().astype(np.float64)
        bm25_idf = np.log((n_docs - df_counts + 0.5) / (df_counts + 0.5) + 1.0)

        tfidf_vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_features=25000,
            sublinear_tf=True,
        )
        tfidf_matrix = tfidf_vec.fit_transform(corpus)

        return cls(
            corpus_df=labeled_df.reset_index(drop=True),
            narrative_col=narr_col,
            count_vectorizer=count_vec,
            tf_matrix=tf_matrix,
            doc_lens=doc_lens,
            avgdl=avgdl,
            bm25_idf=bm25_idf,
            tfidf_vectorizer=tfidf_vec,
            tfidf_matrix=tfidf_matrix,
            k1=k1,
            b=b,
            rrf_k=rrf_k,
        )

    def _score_bm25(self, query: str) -> np.ndarray:
        n_docs = len(self.corpus_df)
        if n_docs == 0:
            return np.zeros(0, dtype=np.float64)

        q_vec = self.count_vectorizer.transform([query])
        cols = q_vec.indices
        if len(cols) == 0:
            return np.zeros(n_docs, dtype=np.float64)

        q_weights = q_vec.data.astype(np.float64)
        sub = self.tf_matrix[:, cols].toarray().astype(np.float64)
        norm_len = 1.0 - self.b + self.b * (self.doc_lens[:, None] / self.avgdl)
        denom = sub + self.k1 * norm_len
        tf_part = (sub * (self.k1 + 1.0)) / np.maximum(denom, 1e-12)
        scores = (tf_part * (self.bm25_idf[cols] * q_weights)).sum(axis=1)
        return scores

    def _score_tfidf(self, query: str) -> np.ndarray:
        if len(self.corpus_df) == 0:
            return np.zeros(0, dtype=np.float64)
        q_vec = self.tfidf_vectorizer.transform([query])
        return cosine_similarity(q_vec, self.tfidf_matrix).ravel().astype(np.float64)

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Retrieve top-k incidents using BM25 + TF-IDF Reciprocal Rank Fusion."""
        clean_query = (query or "").strip()
        n_docs = len(self.corpus_df)
        if n_docs == 0 or not clean_query:
            return {
                "retrieval_method": "hybrid_bm25_tfidf_rrf",
                "corpus_source": "train_pool.csv",
                "corpus_size": int(n_docs),
                "top_historical_matches": [],
                "dominant_causes": [],
                "equipment_risks": [],
                "missing_controls": [],
            }

        bm25_scores = self._score_bm25(clean_query)
        tfidf_scores = self._score_tfidf(clean_query)

        # Compute 1-based dense/ordinal ranks cleanly; docs with 0 score share bottom rank penalty
        bm25_order = np.argsort(-bm25_scores, kind="mergesort")
        tfidf_order = np.argsort(-tfidf_scores, kind="mergesort")

        bm25_ranks = np.empty(n_docs, dtype=np.float64)
        tfidf_ranks = np.empty(n_docs, dtype=np.float64)
        bm25_ranks[bm25_order] = np.arange(1, n_docs + 1, dtype=np.float64)
        tfidf_ranks[tfidf_order] = np.arange(1, n_docs + 1, dtype=np.float64)

        rrf_scores = np.where(bm25_scores > 0.0, 1.0 / (self.rrf_k + bm25_ranks), 0.0) + np.where(
            tfidf_scores > 0.0, 1.0 / (self.rrf_k + tfidf_ranks), 0.0
        )

        # Normalize RRF relative to theoretical maximum 2 / (rrf_k + 1) for intuitive [0, 1] display
        max_possible_rrf = 2.0 / (self.rrf_k + 1.0)
        rrf_norm = rrf_scores / max_possible_rrf

        # Tie-break by raw TF-IDF + normalized BM25
        bm25_max = float(bm25_scores.max()) if float(bm25_scores.max()) > 0 else 1.0
        tie_score = rrf_scores + 1e-6 * (tfidf_scores + (bm25_scores / bm25_max))
        top_idx = np.argsort(-tie_score, kind="mergesort")[: max(1, int(top_k))]

        matches: list[dict[str, Any]] = []
        for idx in top_idx:
            i = int(idx)
            row = self.corpus_df.iloc[i]
            rec_id = str(row["record_id"]) if "record_id" in self.corpus_df.columns else f"ROW-{i}"
            narr = str(row[self.narrative_col])
            matches.append(
                {
                    "record_id": rec_id,
                    "similarity": round(float(rrf_norm[i]), 4),
                    "rrf_score": round(float(rrf_scores[i]), 6),
                    "bm25_score": round(float(bm25_scores[i]), 4),
                    "tfidf_score": round(float(tfidf_scores[i]), 4),
                    "cause": str(row["cause"]),
                    "activity_category": str(row["activity_category"]),
                    "equipment_category": str(row["equipment_category"]),
                    "missing_control_category": str(row["missing_control_category"]),
                    "narrative_excerpt": narr[:260] + ("..." if len(narr) > 260 else ""),
                }
            )

        return {
            "retrieval_method": "hybrid_bm25_tfidf_rrf",
            "corpus_source": "train_pool.csv",
            "corpus_size": int(n_docs),
            "top_historical_matches": matches,
            "dominant_causes": _rank_summary([m["cause"] for m in matches]),
            "equipment_risks": _rank_summary([m["equipment_category"] for m in matches]),
            "missing_controls": _rank_summary([m["missing_control_category"] for m in matches]),
        }
