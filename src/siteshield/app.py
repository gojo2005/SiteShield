"""Streamlit pre-task safety warning and model audit UI for SiteShield."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from siteshield.env_loader import load_project_env
from siteshield.extract import build_pretask_warning, resolve_llm_env
from siteshield.retrieval import HybridIncidentRetriever
from siteshield.split import load_config


_DEFAULT_TASK = "Installing roof decking from extension ladder without tie-off"
_PRESET_TASKS = [
    "Installing roof decking from extension ladder without tie-off",
    "Trenching 8 feet deep for storm sewer pipe installation without shoring",
    "Troubleshooting energized 480V electrical switchgear panel without lockout/tagout",
    "Rigging and hoisting steel I-beams with mobile crane near overhead power lines",
]


@st.cache_resource(show_spinner="Indexing train_pool.csv for hybrid BM25 + TF-IDF retrieval...")
def get_cached_retriever(config_path: str = "configs/config.yaml") -> tuple[dict[str, Any], HybridIncidentRetriever]:
    """Load config and build train-only hybrid retriever once per server session."""
    cfg = load_config(config_path)
    retriever = HybridIncidentRetriever.from_train_pool(cfg)
    return cfg, retriever


@st.cache_data(ttl="30s")
def load_json_report(path_str: str) -> dict[str, Any] | None:
    """Load a JSON report from disk if it exists."""
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl="30s")
def load_markdown_text(path_str: str) -> str | None:
    """Load a Markdown document from disk if it exists."""
    path = Path(path_str)
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


@st.cache_data(ttl="60s")
def verify_anti_leakage_status(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    """Verify split isolation without ever loading .test_coded_vault.csv."""
    cfg = load_config(config_path)
    splits_dir = Path(cfg["paths"]["splits_dir"])
    coded_cols = set(cfg.get("splits", {}).get("coded_columns", []))

    train_path = splits_dir / "train_pool.csv"
    test_blind_path = splits_dir / "test_blind.csv"

    train_rows = len(pd.read_csv(train_path, usecols=[0])) if train_path.exists() else 0
    blind_cols: set[str] = set()
    if test_blind_path.exists():
        blind_cols = set(pd.read_csv(test_blind_path, nrows=1).columns)

    leaked_in_blind = sorted(list(coded_cols & blind_cols))
    return {
        "train_pool_exists": train_path.exists(),
        "train_pool_rows": int(train_rows),
        "test_blind_exists": test_blind_path.exists(),
        "coded_columns_in_test_blind": leaked_in_blind,
        "test_blind_clean": len(leaked_in_blind) == 0,
        "retrieval_corpus": "data/splits/train_pool.csv ONLY",
    }


def _fmt_label(val: str) -> str:
    return val.replace("_", " ").capitalize()


def _render_risk_card(col: Any, label: str, raw_value: str) -> None:
    """Render a wrapped risk profile card without ellipsis truncation."""
    with col:
        with st.container(border=True, height="stretch"):
            st.caption(label)
            display_val = _fmt_label(raw_value)
            st.html(
                '<div style="font-size: clamp(1.05rem, 1.4vw, 1.35rem); '
                "font-weight: 600; line-height: 1.3; white-space: normal; "
                'overflow-wrap: anywhere; margin: 0.15rem 0 0.25rem 0;">'
                f"{html.escape(display_val)}</div>"
            )
            st.caption(f"`{raw_value}`")


def _get_full_narrative(record_id: str, fallback_excerpt: str) -> str:
    """Look up complete unclipped narrative text from cached train_pool.csv retriever."""
    _, retriever = get_cached_retriever("configs/config.yaml")
    corpus_df = retriever.corpus_df
    if "record_id" in corpus_df.columns:
        hit = corpus_df[corpus_df["record_id"].astype(str).str.strip() == str(record_id).strip()]
        if not hit.empty:
            val = hit.iloc[0][retriever.narrative_col]
            if pd.notna(val) and str(val).strip():
                return str(val).strip()
    return fallback_excerpt


def _sync_preset_to_textarea() -> None:
    choice = st.session_state.get("preset_task_select", "Custom task")
    if choice != "Custom task":
        st.session_state["task_text_area"] = choice


st.set_page_config(
    page_title="SiteShield pre-task safety warning & audit",
    page_icon=":material/shield:",
    layout="wide",
)

load_project_env(override=True)

base_url, model_name, api_key = resolve_llm_env()
llm_configured = bool(base_url and model_name)

st.title(":material/shield: SiteShield construction safety assistant")
st.caption(
    "Leak-free pre-task hazard warnings powered by hybrid BM25 + TF-IDF retrieval over "
    "`data/splits/train_pool.csv` (4,497 OSHA narratives) and schema-validated extraction."
)

with st.container(horizontal=True, vertical_alignment="center"):
    if llm_configured:
        st.badge(
            f"LLM configured: {model_name}",
            icon=":material/smart_toy:",
            color="green",
            help=f"OpenAI-compatible endpoint loaded from .env ({base_url}).",
        )
    else:
        st.badge(
            "LLM unconfigured — rule fallback active",
            icon=":material/rule:",
            color="orange",
            help="Copy .env.example to .env and set SITESHILD_LLM_BASE_URL, SITESHILD_LLM_MODEL, and SITESHILD_LLM_API_KEY.",
        )
    st.badge(
        "Retrieval corpus: train_pool.csv only",
        icon=":material/verified_user:",
        color="blue",
        help="Strict anti-leakage boundary: .test_coded_vault.csv is never read or indexed.",
    )

with st.expander(":material/help: How to use SiteShield (3-step quickstart)", expanded=False):
    st.markdown(
        """
1. **Describe your planned task (Step 1):** In the **Pre-task hazard warning** tab, pick an example from **Sample construction task presets** or select **Custom task** and enter your work plan in **Planned construction task description** (include activity, tools/equipment, height, and site conditions). Choose how many historical matches to inspect with **Historical matches to retrieve (top-k)** (`3–10`) and whether to enable **Use configured LLM endpoint when available**.
2. **Run hazard analysis (Step 2):** Click **Analyze pre-task hazards**. SiteShield extracts a schema-validated risk profile (`cause`, `activity_category`, `equipment_category`, `missing_control_category`) and retrieves the top similar OSHA incidents from `data/splits/train_pool.csv`.
3. **Review warnings & audit metrics (Step 3):** Check the 4 **Extracted task risk profile** cards, verify the **Pre-task safety checklist** and **Dominant historical risk signals**, inspect the **Top similar historical OSHA incidents** table (`RRF score`, `BM25`, `TF-IDF`), or open the **Model & baseline audit** tab to verify anti-leakage checks and benchmark scores.
        """.strip()
    )

tab_warning, tab_audit, tab_severity = st.tabs(
    [
        ":material/warning: Pre-task hazard warning",
        ":material/analytics: Model & baseline audit",
        ":material/health_and_safety: Severity & data limitations",
    ],
    key="main_tabs",
    on_change="rerun",
)

# Default to showing the first tab on initial load (all .open are False before interaction)
if tab_warning.open or (not tab_audit.open and not tab_severity.open):
    with tab_warning:
        st.session_state.setdefault("task_description", _DEFAULT_TASK)
        st.session_state.setdefault("task_text_area", _DEFAULT_TASK)

        preset_choice = st.selectbox(
            "Sample construction task presets",
            options=["Custom task"] + _PRESET_TASKS,
            index=1,
            key="preset_task_select",
            on_change=_sync_preset_to_textarea,
        )

        with st.form("pretask_warning_form", border=True):
            task_text = st.text_area(
                "Planned construction task description",
                height=96,
                key="task_text_area",
                help="Describe the planned activity, tools/equipment, elevation, and site conditions.",
            )
            with st.container(horizontal=True, vertical_alignment="bottom"):
                top_k = st.slider(
                    "Historical matches to retrieve (top-k)",
                    min_value=3,
                    max_value=10,
                    value=5,
                    key="top_k_slider",
                )
                use_llm = st.toggle(
                    "Use configured LLM endpoint when available",
                    value=llm_configured,
                    disabled=not llm_configured,
                    key="use_llm_toggle",
                )
                submitted = st.form_submit_button(
                    "Analyze pre-task hazards",
                    type="primary",
                    icon=":material/search:",
                )

        if llm_configured:
            st.caption(f"Endpoint loaded from `.env`: `{model_name}` (`{base_url}`)")
        else:
            st.info(
                "Copy `.env.example` to `.env` and set `SITESHILD_LLM_BASE_URL`, `SITESHILD_LLM_MODEL`, and "
                "`SITESHILD_LLM_API_KEY` to enable live LLM extraction. Until configured, SiteShield uses the "
                "deterministic rule-fallback extractor (`extract_record_rule_fallback`) alongside hybrid retrieval.",
                title="LLM setup hint (optional)",
            )

        if submitted or "last_warning_result" not in st.session_state:
            active_query = (task_text or "").strip() or _DEFAULT_TASK
            st.session_state["task_description"] = active_query
            cfg, retriever = get_cached_retriever("configs/config.yaml")
            warning_res = build_pretask_warning(
                task_description=active_query,
                config=cfg,
                top_k=int(top_k),
                llm_base_url=base_url if (use_llm and llm_configured) else "",
                llm_model=model_name if (use_llm and llm_configured) else "",
                llm_api_key=api_key if (use_llm and llm_configured) else "",
                retriever=retriever,
            )
            st.session_state["last_warning_result"] = warning_res

        res = st.session_state.get("last_warning_result")
        if res:
            profile = res["extracted_profile"]
            st.subheader("Extracted task risk profile")
            with st.container(horizontal=True, vertical_alignment="center"):
                if res["extraction_source"] == "llm":
                    st.badge(
                        f"Active run: Live LLM ({model_name})",
                        icon=":material/smart_toy:",
                        color="green",
                    )
                else:
                    st.badge(
                        "Active run: Deterministic rule fallback",
                        icon=":material/rule:",
                        color="orange",
                    )
                st.badge(
                    f"Hybrid retrieval: {res['corpus_source']} ({res['corpus_size']} rows)",
                    icon=":material/search:",
                    color="blue",
                )
            if res["extraction_source"] != "llm" and res.get("extraction_error") not in (None, "llm_not_configured"):
                st.caption(f"LLM fallback reason for this run: `{res['extraction_error']}`")

            c1, c2, c3, c4 = st.columns(4)
            _render_risk_card(c1, "Primary cause", profile["cause"])
            _render_risk_card(c2, "Activity", profile["activity_category"])
            _render_risk_card(c3, "Equipment group", profile["equipment_category"])
            _render_risk_card(c4, "Critical / missing control", profile["missing_control_category"])

            left_col, right_col = st.columns([1.15, 1.0])
            with left_col:
                with st.container(border=True, height="stretch"):
                    st.subheader(":material/checklist: Pre-task safety checklist")
                    for item in res["recommended_checklist"]:
                        st.markdown(f"- :material/check_circle: {item}")

            with right_col:
                with st.container(border=True, height="stretch"):
                    st.subheader(":material/summarize: Dominant historical risk signals")
                    summary_rows = []
                    for item in res["dominant_causes"][:3]:
                        summary_rows.append(
                            {
                                "Signal type": "Hazard cause",
                                "Category": _fmt_label(item["category"]),
                                "Matches": item["count"],
                                "Share": f"{item['share']:.0%}",
                            }
                        )
                    for item in res["equipment_risks"][:2]:
                        summary_rows.append(
                            {
                                "Signal type": "Equipment",
                                "Category": _fmt_label(item["category"]),
                                "Matches": item["count"],
                                "Share": f"{item['share']:.0%}",
                            }
                        )
                    for item in res["missing_controls"][:2]:
                        summary_rows.append(
                            {
                                "Signal type": "Missing control",
                                "Category": _fmt_label(item["category"]),
                                "Matches": item["count"],
                                "Share": f"{item['share']:.0%}",
                            }
                        )
                    st.table(
                        pd.DataFrame(summary_rows),
                        alt="Dominant hazard causes, equipment groups, and missing controls among retrieved OSHA matches",
                    )

            st.subheader("Top similar historical OSHA incidents (train_pool.csv)")
            matches = res["top_historical_matches"]
            if matches:
                matches_df = pd.DataFrame(matches)[
                    [
                        "record_id",
                        "similarity",
                        "bm25_score",
                        "tfidf_score",
                        "cause",
                        "activity_category",
                        "equipment_category",
                        "missing_control_category",
                        "narrative_excerpt",
                    ]
                ]
                st.dataframe(
                    matches_df,
                    hide_index=True,
                    column_config={
                        "record_id": st.column_config.TextColumn("Record ID", width="small", pinned=True),
                        "similarity": st.column_config.NumberColumn("RRF score", format="%.4f", width="small"),
                        "bm25_score": st.column_config.NumberColumn("BM25", format="%.2f", width="small"),
                        "tfidf_score": st.column_config.NumberColumn("TF-IDF", format="%.4f", width="small"),
                        "cause": st.column_config.TextColumn("Cause", width="medium"),
                        "activity_category": st.column_config.TextColumn("Activity", width="medium"),
                        "equipment_category": st.column_config.TextColumn("Equipment", width="large"),
                        "missing_control_category": st.column_config.TextColumn("Missing control", width="large"),
                        "narrative_excerpt": st.column_config.TextColumn("Narrative excerpt", width=520),
                    },
                    alt="Top historical OSHA incidents retrieved via hybrid BM25 and TF-IDF Reciprocal Rank Fusion",
                )

                with st.expander(":material/article: Selected incident full narrative", expanded=True):
                    option_labels = [
                        f"#{i + 1} — {m['record_id']} (RRF {m['similarity']:.4f} | {m['cause']})"
                        for i, m in enumerate(matches)
                    ]
                    selected_idx = st.selectbox(
                        "Inspect full OSHA narrative for match",
                        options=list(range(len(matches))),
                        index=0,
                        format_func=lambda idx: option_labels[idx],
                        key="selected_incident_select",
                    )
                    sel = matches[int(selected_idx)]
                    full_narrative = _get_full_narrative(
                        sel["record_id"],
                        sel.get("narrative_excerpt", ""),
                    )
                    with st.container(border=True):
                        st.markdown(
                            f"**Record ID:** `{sel['record_id']}` &nbsp;|&nbsp; "
                            f"**RRF:** `{sel['similarity']:.4f}` &nbsp;|&nbsp; "
                            f"**BM25:** `{sel['bm25_score']:.2f}` &nbsp;|&nbsp; "
                            f"**TF-IDF:** `{sel['tfidf_score']:.4f}`"
                        )
                        st.markdown(
                            f"**Cause:** `{sel['cause']}` &nbsp;|&nbsp; "
                            f"**Activity:** `{sel['activity_category']}` &nbsp;|&nbsp; "
                            f"**Equipment:** `{sel['equipment_category']}` &nbsp;|&nbsp; "
                            f"**Missing control:** `{sel['missing_control_category']}`"
                        )
                        st.write(full_narrative)
            else:
                st.info("No matching historical incidents were retrieved for this query.")

            with st.expander(":material/architecture: How this works under the hood", expanded=False):
                st.markdown(
                    """
1. **`.env` loading & schema-validated extraction (`env_loader.py` -> `extract.py`):** `load_project_env(override=True)` loads `SITESHILD_LLM_*` from `.env` (ignoring placeholders and never printing keys). `build_pretask_warning` calls `extract_record_with_meta`: if an OpenAI-compatible/Groq endpoint is enabled (such as `openai/gpt-oss-20b`), it injects exact allowed enum values and two OSHA few-shot examples, normalizes enum variants via `_normalize_llm_payload`, and validates against `AccidentExtraction` (`schema.py`). If the endpoint is disabled or errors, it automatically falls back to `extract_record_rule_fallback`.
2. **Train-only hybrid retrieval (`retrieval.py` -> `HybridIncidentRetriever`):** Cached per session via `get_cached_retriever`, the retriever indexes **only** `data/splits/train_pool.csv` (`4,497` historical OSHA abstracts), computing vectorized Okapi BM25 ($k_1=1.5, b=0.75$) and TF-IDF cosine similarity (1–2 n-grams), then combining ranks with Reciprocal Rank Fusion ($\\text{RRF}(d) = \\frac{1}{60 + r_{\\text{BM25}}(d)} + \\frac{1}{60 + r_{\\text{TFIDF}}(d)}$).
3. **Risk aggregation & checklist (`build_actionable_checklist`):** Dominant causes, equipment risks, and missing controls are aggregated across the top-$k$ retrieved incidents and combined with the extracted risk profile to generate the pre-task safety checklist.
                    """.strip()
                )

if tab_audit.open:
    with tab_audit:
        st.subheader("Anti-leakage & dataset split verification")
        leak_status = verify_anti_leakage_status("configs/config.yaml")
        m1, m2, m3 = st.columns(3)
        m1.metric("Training pool rows", str(leak_status["train_pool_rows"]), border=True, height="stretch")
        m2.metric(
            "Coded columns in test_blind.csv",
            str(len(leak_status["coded_columns_in_test_blind"])),
            border=True,
            height="stretch",
        )
        m3.metric(
            "Test isolation status",
            "Verified clean" if leak_status["test_blind_clean"] else "Check required",
            border=True,
            height="stretch",
        )
        st.info(
            "`.test_coded_vault.csv` is strictly quarantined and never read, indexed, or evaluated. "
            "Retrieval and baseline models use `data/splits/train_pool.csv` exclusively.",
            title="Anti-leakage guarantee",
        )

        baselines_report = load_json_report("outputs/reports/baselines_report.json")
        final_eval_report = load_json_report("outputs/reports/final_eval_report.json")

        st.subheader("Side-by-side baseline vs extractor evaluation")
        if final_eval_report:
            st.caption(final_eval_report.get("anti_leakage_note", ""))
            comp = final_eval_report.get("baseline_comparison", {})
            rows: list[dict[str, Any]] = []
            for field, info in comp.items():
                lr = info.get("logreg") or {}
                sv = info.get("svc") or {}
                rf = info.get("rule_fallback") or {}
                lm = info.get("llm") or {}
                rows.append(
                    {
                        "Field": field,
                        "Labelled rows": info.get("labelled_rows"),
                        "LogReg acc": lr.get("accuracy"),
                        "LogReg macro-F1": lr.get("macro_f1"),
                        "LinearSVC acc": sv.get("accuracy"),
                        "LinearSVC macro-F1": sv.get("macro_f1"),
                        "Rule fallback acc": rf.get("accuracy"),
                        "Rule fallback macro-F1": rf.get("macro_f1"),
                        "LLM acc": lm.get("accuracy") if lm else None,
                        "LLM macro-F1": lm.get("macro_f1") if lm else None,
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                alt="Comparison of TF-IDF LogisticRegression, LinearSVC, rule-fallback, and LLM extraction metrics",
            )

            st.info(
                "- **Small manual annotation count (`n=26` for `cause`, `n=27` for `activity_category`):** "
                "With only 26–27 manually annotated rows, each single prediction disagreement shifts accuracy by ~3.7%–3.8%.\n"
                "- **Prefilled defaults vs. annotated slice (`n=150` vs `n=27`):** `equipment_category` and "
                "`missing_control_category` (`n=150`) include 123 unannotated rows prefilled with schema defaults "
                "(`none_or_unspecified` / `unspecified_in_text`), whereas the `n=27` slice below isolates manually annotated rows.\n"
                "- **Zero-shot/prompted LLM vs. weak-label TF-IDF baselines:** `openai/gpt-oss-20b` ran across all 150 rows "
                "with a `0.0%` fallback rate (`150/150` LLM-parsed), while `LogReg` and `LinearSVC` baselines were trained "
                "on heuristic rule weak labels from `train_pool.csv` rather than human labels.\n"
                "- **Next improvement steps:** Expand manual blind-test annotations beyond 26–27 rows, record the 50-row "
                "second-annotator pass for inter-annotator agreement (`cohens_kappa`), and add domain-specific few-shot "
                "examples—while keeping `.test_coded_vault.csv` strictly quarantined.",
                title="Why accuracy and macro-F1 on the manually annotated subset are low",
            )

            llm_eval = final_eval_report.get("llm_eval", {})
            rf_eval = final_eval_report.get("rule_fallback_eval", {})
            col_a, col_b = st.columns(2)
            with col_a:
                with st.container(border=True, height="stretch"):
                    st.markdown("**Rule-fallback summary**")
                    st.write(f"Rows evaluated: `{rf_eval.get('rows_evaluated', 0)}`")
                    st.write(f"Fallback rate: `{rf_eval.get('llm_fallback_rate', 1.0):.1%}`")
            with col_b:
                with st.container(border=True, height="stretch"):
                    st.markdown("**LLM evaluation summary**")
                    st.write(f"Status: `{llm_eval.get('status', 'unknown')}`")
                    if llm_eval.get("status") == "evaluated":
                        st.write(f"Model: `{llm_eval.get('model')}`")
                        st.write(f"LLM fallback rate: `{llm_eval.get('llm_fallback_rate', 0.0):.1%}`")
                    else:
                        st.caption(llm_eval.get("reason", "LLM endpoint not configured."))

            subset_fields = rf_eval.get("manually_annotated_subset_fields", {})
            llm_subset_fields = llm_eval.get("manually_annotated_subset_fields", {}) if llm_eval.get("status") == "evaluated" else {}
            if subset_fields:
                st.subheader("Manually annotated subset only (n=26/27)")
                sub_rows = []
                for field, vals in subset_fields.items():
                    lm_vals = llm_subset_fields.get(field, {})
                    sub_rows.append(
                        {
                            "Field": field,
                            "Labelled rows": vals.get("labelled_rows"),
                            "Rule fallback acc": vals.get("accuracy"),
                            "Rule fallback macro-F1": vals.get("macro_f1"),
                            "LLM acc": lm_vals.get("accuracy") if lm_vals else None,
                            "LLM macro-F1": lm_vals.get("macro_f1") if lm_vals else None,
                        }
                    )
                st.dataframe(
                    pd.DataFrame(sub_rows),
                    hide_index=True,
                    alt="Rule-fallback and LLM metrics restricted to the 26-27 manually annotated blind test rows",
                )
        elif baselines_report:
            st.warning(
                "Run `python -m siteshield.evaluate` to generate `outputs/reports/final_eval_report.json`.",
                title="Evaluation report missing",
            )
        else:
            st.error("Neither `baselines_report.json` nor `final_eval_report.json` was found.")

        ai_usage_md = load_markdown_text("AI_USAGE.md")
        if ai_usage_md:
            st.subheader("AI usage & methodology transparency")
            with st.container(border=True):
                st.markdown(ai_usage_md)

        with st.expander(":material/architecture: How this works under the hood (metrics & anti-leakage)", expanded=False):
            st.markdown(
                """
- **Metric definitions:**
  - `accuracy`: exact-match fraction between predicted and annotated category labels.
  - `macro_f1`: unweighted mean F1 across all classes (gives equal weight to rare OSHA hazard categories).
  - `weighted_f1`: support-weighted mean F1 across classes.
  - `llm_fallback_rate`: fraction of rows that fell back from the LLM to `extract_record_rule_fallback` (`0.0%` means all records were parsed and schema-validated from the LLM).
- **Why sample sizes differ (`n=26/27` vs `n=150`):** In `data/labels/test_150_labels_a.csv`, `cause` (`n=26`) and `activity_category` (`n=27`) reflect manual annotations on the first 27 rows, whereas `equipment_category` (`n=150`) and `missing_control_category` (`n=150`) include schema defaults (`none_or_unspecified` / `unspecified_in_text`) prefilled by `labelling.py` on the remaining 123 unannotated rows. Inspect the **Manually annotated subset only (n=26/27)** table above to evaluate performance without those 123 prefilled defaults.
- **Anti-leakage enforcement:** `verify_anti_leakage_status` confirms `data/splits/train_pool.csv` (`4,497` rows) is the sole retrieval/training corpus and `data/splits/test_blind.csv` has zero `coded_columns` from `configs/config.yaml`. `data/splits/.test_coded_vault.csv` is strictly quarantined and never read, indexed, or evaluated anywhere in `src/siteshield/`.
                """.strip()
            )

if tab_severity.open:
    with tab_severity:
        st.subheader("Severity & risk analysis (train_pool.csv only)")
        severity_report = load_json_report("outputs/reports/severity_analysis.json")
        consistency_report = load_json_report("outputs/reports/coded_consistency_check.json")

        if severity_report:
            buckets = severity_report.get("severity_bucket_counts", {})
            s1, s2, s3, s4 = st.columns(4)
            s1.metric(
                "Total incidents analyzed",
                str(severity_report.get("total_incidents", 0)),
                border=True,
                height="stretch",
            )
            s2.metric(
                "Fatal (coded)",
                str(buckets.get("Fatal", 0)),
                border=True,
                height="stretch",
            )
            s3.metric(
                "Nonfatal (hospitalized)",
                str(buckets.get("Nonfatal (Hospitalized)", 0)),
                border=True,
                height="stretch",
            )
            s4.metric(
                "Nonfatal (other / unspecified)",
                str(buckets.get("Nonfatal (Other / Unspecified)", 0)),
                border=True,
                height="stretch",
            )

            st.subheader("Top activity-cause pairs ending in death or hospitalization")
            top_pairs = severity_report.get("top_fatal_or_hospitalized_pairs", [])
            if top_pairs:
                st.dataframe(
                    pd.DataFrame(top_pairs),
                    hide_index=True,
                    column_config={
                        "activity_category": st.column_config.TextColumn("Activity category", pinned=True),
                        "cause": st.column_config.TextColumn("Cause"),
                        "total_incidents": st.column_config.NumberColumn("Total incidents", format="%d"),
                        "fatal_count": st.column_config.NumberColumn("Fatal", format="%d"),
                        "hospitalized_count": st.column_config.NumberColumn("Hospitalized", format="%d"),
                        "fatal_or_hospitalized_count": st.column_config.NumberColumn(
                            "Fatal + hospitalized", format="%d"
                        ),
                        "nonfatal_other_count": st.column_config.NumberColumn("Other nonfatal", format="%d"),
                        "fatality_share_in_incidents": st.column_config.NumberColumn(
                            "Fatal share", format="percent"
                        ),
                        "fatal_or_hosp_share_in_incidents": st.column_config.NumberColumn(
                            "Fatal/hosp share", format="percent"
                        ),
                    },
                    alt="Top activity and cause pairs in train_pool.csv ranked by fatalities and hospitalizations",
                )

            st.subheader("What this data can and cannot say")
            limits = severity_report.get("what_this_data_can_and_cannot_say", {})
            st.warning(
                limits.get(
                    "summary",
                    "Incident-only OSHA data lacks exposure denominators (worker-hours) and omits minor near-misses.",
                ),
                title="Exposure-denominator & reporting-bias caveat",
            )
            col_cannot, col_can = st.columns(2)
            with col_cannot:
                with st.container(border=True, height="stretch"):
                    st.markdown("**What this data CANNOT measure**")
                    for item in limits.get("cannot_measure", []):
                        st.markdown(f"- :material/cancel: {item}")
            with col_can:
                with st.container(border=True, height="stretch"):
                    st.markdown("**What this data CAN measure**")
                    for item in limits.get("can_measure", []):
                        st.markdown(f"- :material/check_circle: {item}")

            if consistency_report:
                with st.expander(":material/fact_check: Coded-field consistency sanity checks (train_pool.csv)", expanded=False):
                    sanity = consistency_report.get("consistency_sanity_metrics", {})
                    sanity_rows = [
                        {
                            "Consistency check": check_name,
                            "Extracted count": vals.get("extracted_count"),
                            "Matching OSHA coded count": vals.get(
                                "matching_osha_event_count",
                                vals.get("hand_finger_arm_count", vals.get("matching_osha_fall_count")),
                            ),
                            "Agreement / share": vals.get("agreement_rate", vals.get("share")),
                        }
                        for check_name, vals in sanity.items()
                    ]
                    st.dataframe(
                        pd.DataFrame(sanity_rows),
                        hide_index=True,
                        column_config={
                            "Agreement / share": st.column_config.NumberColumn("Agreement / share", format="percent"),
                        },
                        alt="Consistency agreement between rule-extracted fields and OSHA coded columns on train_pool.csv",
                    )
        else:
            st.warning(
                "Run `python -m siteshield.case5_analysis` to generate `outputs/reports/severity_analysis.json`.",
                title="Severity report missing",
            )
