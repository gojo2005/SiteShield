# SiteShield

**SiteShield** is a leak-free construction safety extraction and pre-task hazard warning system built over OSHA accident abstract narratives. It combines deterministic schema-validated extraction (with optional OpenAI-compatible LLM support and enum normalization), train-only hybrid retrieval (**Okapi BM25 + TF-IDF Cosine via Reciprocal Rank Fusion**), reproducible CLI evaluation, and an interactive Streamlit UI.

---

## Architecture Overview

```text
Planned Task / Blind Narrative
        │
        ├──► Structured Extractor (src/siteshield/extract.py)
        │       ├─ Optional LLM (OpenAI-compatible / Groq via env vars)
        │       ├─ _normalize_llm_payload -> AccidentExtraction (Pydantic)
        │       └─ Deterministic rule fallback (tracks extraction_source)
        │
        └──► Hybrid Retriever (src/siteshield/retrieval.py)
                ├─ Corpus: data/splits/train_pool.csv ONLY (4,497 rows)
                ├─ Okapi BM25 + TF-IDF Cosine -> Reciprocal Rank Fusion (k=60)
                └─ Dominant causes, equipment risks, missing controls, checklist
```

---

## `src/siteshield/` Module Map

| Module | Responsibility |
| --- | --- |
| `src/siteshield/env_loader.py` | Zero-dependency `.env` loader (`load_project_env`) that reads project `.env` (UTF-8 / UTF-8 BOM safe) and overrides stale placeholders without printing secrets. |
| `src/siteshield/schema.py` | Pydantic `AccidentExtraction` model and canonical enums (`CauseCategory`, `ActivityCategory`, `EquipmentCategory`, `MissingControlCategory`). |
| `src/siteshield/split.py` | Deterministic dataset splitting into `train_pool.csv` (4,497), `dev_pool.csv` (200), `test_blind.csv` (150), and quarantined `.test_coded_vault.csv`. |
| `src/siteshield/eda.py` | Exploratory data analysis restricted to `dev_pool.csv` and `train_pool.csv`. |
| `src/siteshield/labelling.py` | Blind annotation sheet generation (`data/labels/test_150_labels_a.csv`) and Cohen's kappa calculation. |
| `src/siteshield/label_app.py` | Streamlit annotation UI for blind test labelling. |
| `src/siteshield/baselines.py` | Leak-free TF-IDF + `LogisticRegression` / `LinearSVC` baselines trained on rule weak labels over `train_pool.csv`. |
| `src/siteshield/retrieval.py` | Hybrid Okapi BM25 + TF-IDF Cosine retriever (RRF) over `train_pool.csv` and pre-task safety checklist builder. |
| `src/siteshield/extract.py` | Schema-validated extractor with prompt enum injection, 2 OSHA few-shot examples, `_normalize_llm_payload`, `extraction_source` tracking, and `build_pretask_warning`. |
| `src/siteshield/evaluate.py` | Evaluation CLI comparing `rule_fallback` (and optional `llm`) against `outputs/reports/baselines_report.json`. |
| `src/siteshield/case5_analysis.py` | Train-only (`train_pool.csv`) Case 5 analyses: severity & denominator bias, coded-field consistency checks, and 20-query pre-task benchmark. |
| `src/siteshield/app.py` | Three-tab Streamlit application: **Pre-task hazard warning**, **Model & baseline audit**, and **Severity & data limitations**. |
| `streamlit_app.py` | Root Streamlit Cloud / deployment entrypoint delegating to `src/siteshield/app.py`. |

---

## Anti-Leakage Guarantees

1. **Strict split quarantine:** `data/splits/.test_coded_vault.csv` is never read, loaded, indexed, or evaluated in any script, retriever, evaluator, or UI.
2. **Train-only indexing & training:** `baselines.py` and `retrieval.py` read `data/splits/train_pool.csv` (4,497 rows) exclusively and verify that the narrative column is not in `configs/config.yaml` `coded_columns`.
3. **Blind test evaluation:** `evaluate.py` evaluates strictly against `data/labels/test_150_labels_a.csv` (derived from `test_blind.csv` with coded columns removed).

---

## PowerShell Setup & Run Commands

Run all commands from `D:\SiteShield` using the project virtual environment (`D:\SiteShield\venv\python.exe`):

```powershell
$env:PYTHONPATH = "src"

# 1. Run leak-free TF-IDF baselines (updates outputs/reports/baselines_report.json)
D:\SiteShield\venv\python.exe -m siteshield.baselines

# 2. Run batch extraction + pre-task warning check (rule-fallback mode)
D:\SiteShield\venv\python.exe -m siteshield.extract --limit 5 --task "Installing roof decking from extension ladder without tie-off"

# 3. Evaluate rule-fallback (and LLM if configured) vs baselines -> outputs/reports/final_eval_report.json
D:\SiteShield\venv\python.exe -m siteshield.evaluate

# 5. Run Case 5 offline analyses (severity, coded consistency, 20-query benchmark)
D:\SiteShield\venv\python.exe -m siteshield.case5_analysis

# 6. Launch the Pre-Task Safety Warning, Audit & Severity Streamlit app
D:\SiteShield\venv\Scripts\streamlit.exe run streamlit_app.py
```

### Optional OpenAI-Compatible / Groq LLM Configuration

Never hardcode API keys in code or commit `.env`. Copy `.env.example` to `.env` (already listed in `.gitignore`) and fill in your credentials (`env_loader.py` loads `.env` automatically with `override=True`):

```dotenv
SITESHILD_LLM_BASE_URL=https://api.groq.com/openai/v1
SITESHILD_LLM_MODEL=openai/gpt-oss-20b
SITESHILD_LLM_API_KEY=<your-api-key>
```

Then run `evaluate.py`:

```powershell
$env:PYTHONPATH = "src"
D:\SiteShield\venv\python.exe -m siteshield.evaluate
```

---

## Streamlit Operator & Architecture Guide

### 1. Launch Commands

```powershell
cd D:\SiteShield
$env:PYTHONPATH = "src"
D:\SiteShield\venv\Scripts\streamlit.exe run src/siteshield/app.py
```

*(Note: `src/siteshield/app.py` also adds `src/` to `sys.path` automatically and calls `load_project_env(override=True)` at startup, so `.env` credentials are picked up even if `SITESHILD_LLM_*` is not exported in the shell.)*

### 2. Step-by-Step UI Walkthrough

1. **Header Badges & Quickstart:**
   - Top status badges immediately indicate whether `.env` is configured (`LLM configured: <model>` vs `LLM unconfigured — rule fallback active`) and confirm the train-only corpus boundary (`Retrieval corpus: train_pool.csv only`).
   - Expand **How to use SiteShield (3-step quickstart)** for an inline 3-step guide.
2. **Tab 1 — `Pre-task hazard warning`:**
   - Select a preset from **Sample construction task presets** (or choose **Custom task**) to populate **Planned construction task description**.
   - Adjust **Historical matches to retrieve (top-k)** (`3–10`) and toggle **Use configured LLM endpoint when available** (enabled automatically when `.env` is configured).
   - Click **Analyze pre-task hazards** to inspect:
     - **Extracted task risk profile:** Status badges showing whether the active run used `Live LLM` or `Deterministic rule fallback`, plus 4 metric cards (`Primary cause`, `Activity`, `Equipment group`, `Critical / missing control`).
     - **Pre-task safety checklist** & **Dominant historical risk signals:** Synthesized safeguards paired with cause/equipment/control shares from the top-$k$ matches.
     - **Top similar historical OSHA incidents (train_pool.csv):** Ranked table showing `Record ID`, `RRF score`, `BM25`, `TF-IDF`, extracted labels, and `Narrative excerpt`.
     - **How this works under the hood:** Expandable trace of extraction, BM25 + TF-IDF RRF fusion, and checklist synthesis.
3. **Tab 2 — `Model & baseline audit`:**
   - Inspect **Anti-leakage & dataset split verification** (`Training pool rows`, `Coded columns in test_blind.csv`, `Test isolation status`).
   - Review **Side-by-side baseline vs extractor evaluation**, **Rule-fallback summary**, **LLM evaluation summary**, and **Manually annotated subset only (n=26/27)**.
   - Read **AI usage & methodology transparency** (`AI_USAGE.md`) and expand **How this works under the hood (metrics & anti-leakage)** for metric definitions and sample-size explanations.

### 3. Sample Test Prompts to Try

- `"Installing roof decking from extension ladder without tie-off"`
- `"Trenching 8 feet deep for storm sewer pipe installation without shoring"`
- `"Troubleshooting energized 480V electrical switchgear panel without lockout/tagout"`
- `"Rigging and hoisting steel I-beams with mobile crane near overhead power lines"`
- Custom prompt: `"Cutting concrete slab with handheld gas saw in enclosed basement without dust control or guard"`

### 4. UI-to-Backend Data-Flow Trace

| UI Action / Section | Exact Python Function & Module | Input / Output |
| --- | --- | --- |
| App startup & `.env` detection | `load_project_env(override=True)` in `src/siteshield/env_loader.py` + `resolve_llm_env()` in `src/siteshield/extract.py` | Reads `.env` into `os.environ` without logging keys; sets LLM status badges. |
| First-run / cached index build | `get_cached_retriever()` in `src/siteshield/app.py` -> `HybridIncidentRetriever.from_train_pool()` in `src/siteshield/retrieval.py` | Indexes `data/splits/train_pool.csv` (`4,497` rows) with `CountVectorizer` (BM25) and `TfidfVectorizer`. |
| Click **Analyze pre-task hazards** | `build_pretask_warning()` in `src/siteshield/extract.py` -> `extract_record_with_meta()` + `HybridIncidentRetriever.search()` + `build_actionable_checklist()` | Calls LLM (with `_normalize_llm_payload` -> `AccidentExtraction`) or `extract_record_rule_fallback()`; fuses BM25 + TF-IDF via RRF; builds checklist. |
| Open **Model & baseline audit** tab | `verify_anti_leakage_status()`, `load_json_report()`, `load_markdown_text()` in `src/siteshield/app.py` | Verifies `train_pool.csv` & `test_blind.csv` (`0` coded columns); loads `baselines_report.json`, `final_eval_report.json`, and `AI_USAGE.md`. |

---

## Reported Evaluation Metrics (`test_150_labels_a.csv`)

Metrics below come directly from `outputs/reports/baselines_report.json` and `outputs/reports/final_eval_report.json` (evaluated with Groq `openai/gpt-oss-20b`, `150/150` LLM calls succeeded, `llm_fallback_rate = 0.0`).

| Field | Labelled Rows | LogReg Acc / Macro-F1 | LinearSVC Acc / Macro-F1 | Rule Fallback Acc / Macro-F1 | Groq LLM Acc / Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cause` | 26 | 0.1923 / 0.1162 | 0.1923 / 0.1162 | 0.1538 / 0.0964 | 0.1538 / **0.1423** |
| `activity_category` | 27 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | **0.0370** / **0.0357** |
| `equipment_category` | 150 | 0.5800 / 0.1254 | 0.5067 / 0.1157 | 0.4400 / 0.1392 | 0.3000 / 0.0898 |
| `missing_control_category` | 150 | 0.8400 / 0.1304 | 0.8200 / 0.1292 | 0.7733 / 0.1260 | 0.5800 / **0.1359** |

> **Sample-size & label caveat:** Only the first 26–27 rows of `test_150_labels_a.csv` contain manual `cause` (`n=26`) and `activity_category` (`n=27`) entries, and those entries contain noisy human annotations (several narratives do not match their dropdown labels). Meanwhile, `equipment_category` and `missing_control_category` (`n=150`) include prefilled schema defaults (`none_or_unspecified` / `unspecified_in_text`) on the 123 unannotated rows — which explains why models predicting defaults frequently score higher raw accuracy on `n=150` while the LLM achieves higher macro-F1 on `cause` (`0.1423`) and `missing_control_category` (`0.1359`). On the `n=27` annotated subset alone, `llm` scores `0.0741` acc / `0.0500` macro-F1 on `equipment_category` and `0.1111` acc / `0.0617` macro-F1 on `missing_control_category`. See `AI_USAGE.md` for full details.

---

## Case 5 Engineering Deliverables (Tasks 1–5)

### Task 1: Schema, Labelling Guide, Annotation Status, & Inter-Annotator Agreement

- **Schema & Labelling Guide:** Canonical categories are enforced via Pydantic in `src/siteshield/schema.py` (`CauseCategory`, `ActivityCategory`, `EquipmentCategory`, `MissingControlCategory`) and documented in `docs/labelling_guide.md`.
- **Current Annotation Status (`data/labels/test_150_labels_a.csv`):** `cause` has `26` manually annotated rows, `activity_category` has `27` manually annotated rows, and `equipment_category` / `missing_control_category` contain `150` non-empty rows (`27` annotated-block rows + `123` prefilled schema defaults from `labelling.py`).
- **50-Row Inter-Annotator Agreement Workflow:** `python -m siteshield.labelling --prepare` generates `test_150_labels_a.csv` and a `50`-row overlap subset `data/labels/test_50_labels_b.csv` (seed `42`). Running `python -m siteshield.labelling --kappa` writes `outputs/reports/inter_annotator_kappa.json`: currently `overlapping_records=50`, with `cause=null` and `activity_category=null` (because `test_50_labels_b.csv` is unannotated for those fields) and `raw_agreement=1.0` / `cohens_kappa=NaN` on the constant prefilled defaults for `equipment_category` and `missing_control_category`.

### Task 2: Local On-Premise Deployment (`Ollama` / `vLLM`), Groq Evaluation, & Coded Consistency

- **On-Premise Open-Weight Deployment:** Because `src/siteshield/extract.py` uses a standard OpenAI-compatible `/chat/completions` client configured via `SITESHILD_LLM_BASE_URL` and `SITESHILD_LLM_MODEL` in `.env`, switching between Groq cloud and air-gapped on-premise inference requires only changing `.env`:
  - **Ollama (local):** `SITESHILD_LLM_BASE_URL=http://localhost:11434/v1`, `SITESHILD_LLM_MODEL=qwen2.5:14b-instruct` (or `llama3.1:8b-instruct`).
  - **vLLM (on-prem GPU server):** `SITESHILD_LLM_BASE_URL=http://localhost:8000/v1`, `SITESHILD_LLM_MODEL=Qwen/Qwen2.5-14B-Instruct`.
  - **Groq (verified benchmark):** `openai/gpt-oss-20b` achieved `150/150` schema-valid extractions (`llm_fallback_rate=0.0`).
- **Coded-Field Consistency Check (`outputs/reports/coded_consistency_check.json`):** Sanity-checking rule-extracted fields against OSHA's built-in coded columns (`part_of_body.1`, `event_type.1`, `construction_end_use`) on `train_pool.csv` (`4,497` rows) shows strong alignment:
  - `fall_from_height` vs OSHA `Fall` event: **69.29%** (`1,110 / 1,602`)
  - `struck_by` vs OSHA `Struck` event: **84.55%** (`186 / 220`)
  - `caught_in_or_between` vs OSHA `Caught` event: **84.76%** (`306 / 361`)
  - `electrocution` vs OSHA `Shock` event: **71.71%** (`147 / 205`)
  - `power_tool_saw_drill` vs upper-extremity (`Fingers`/`Hand`/`Arm`/`Wrist`/`Thumb`): **53.02%** (`123 / 232`)
  - `scaffold_ladder_elevated` vs OSHA `Fall` event: **77.98%** (`432 / 554`)

### Task 3: Severity & Risk Analysis + Exposure/Denominator Bias (`outputs/reports/severity_analysis.json`)

Cross-tabulating `(activity_category, cause)` against OSHA `degree_of_injury` + narrative-stated hospitalizations across `train_pool.csv` (`4,497` incidents: `2,753` Fatal, `1,128` Nonfatal Hospitalized, `616` Nonfatal Other):

| Activity Category | Cause | Total Incidents | Fatal | Hospitalized | Fatal + Hospitalized | Fatal/Hosp Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `other` | `other` | 1,351 | 716 | 355 | 1,071 | 79.27% |
| `working_at_height` | `fall_from_height` | 504 | 296 | 158 | 454 | 90.08% |
| `other` | `fall_from_height` | 484 | 303 | 123 | 426 | 88.02% |
| `material_handling_and_hauling` | `other` | 364 | 274 | 65 | 339 | 93.13% |
| `formwork_and_concrete` | `fall_from_height` | 291 | 201 | 64 | 265 | 91.07% |
| `excavation_and_trenching` | `other` | 97 | 78 | 16 | 94 | 96.91% |

- **Why Incident-Only Data Cannot Measure True Activity Risk:**
  1. **Missing exposure denominators:** `train_pool.csv` has no worker-hours, headcount, or task-frequency denominators per activity. High counts reflect both hazard and total industry exposure hours—not per-hour incidence rate.
  2. **Severe-outcome & reporting bias:** OSHA reportable abstracts disproportionately capture fatalities (~61% of `train_pool.csv`) and in-patient hospitalizations, omitting near-misses and minor first-aid injuries.
  3. **What it CAN support:** Prioritizing high-consequence hazard pathways (`fall_from_height` at height/formwork, excavation collapses, rigging/crane hazards) and surfacing concrete controls for pre-task briefings.

### Task 4: 20-Query Pre-Task Benchmark (`outputs/reports/pretask_20_queries.json`)

- Evaluated 20 diverse one-sentence construction task queries (including `Q01`: `"Shuttering for a bridge pier at 8 m height with a crane working nearby"`) with `build_pretask_warning(..., top_k=3)` over `train_pool.csv`.
- **Citation Grounding:** **100.0%** (`60 / 60` returned historical quotes and controls trace directly to verified `record_id` rows in `train_pool.csv`).
- **Benchmark Alignment:** `extracted_activity_match_rate = 0.80` (`16/20`), `top3_expected_cause_hit_rate = 0.60` (`12/20`), `top1_expected_cause_hit_rate = 0.35` (`7/20`), with per-query `human_relevance_rating_1_to_5` audit fields ready for EHS reviewer scoring.

### Task 5: System Design — Multilingual Adaptation (English, Hindi, Marathi; Few Hundred Records)

To adapt **SiteShield** for Indian construction sites reporting near-misses and incident logs in **English, Hindi, and Marathi** (including Devanagari script and code-mixed Romanized Hinglish/Marathi) with only **~300–500 labelled records**:

1. **Unicode & Code-Mixed Normalization Layer:**
   - Apply Unicode NFC normalization for Devanagari (`\u0900-\u097F`) alongside punctuation/numeral normalization.
   - Maintain a lightweight construction safety lexicon mapping frequent Hindi/Marathi & Romanized terms to canonical English anchors before lexical scoring (e.g., `सीढ़ी` / `seedi` -> `ladder`, `मचान` / `parat` / `jhoola` -> `scaffold`, `खुदाई` / `khadda` -> `trench excavation`, `करंट` / `bijli` / `jhatka` -> `electrocution`, `बेल्ट` / `harness` -> `fall protection`).
2. **Multilingual Hybrid Retrieval:**
   - Replace monolingual TF-IDF with **dense multilingual embeddings** (`BAAI/bge-m3` or `intfloat/multilingual-e5-large`) indexed in FAISS/Qdrant, fused via **Reciprocal Rank Fusion (RRF)** with character/word n-gram BM25 over normalized text so cross-lingual queries (e.g., a Marathi supervisor query retrieving an English or Hindi historical incident) work out of the box.
3. **Low-Resource Classification (300–500 Labelled Records):**
   - **Stage 1 (Zero/Few-Shot LLM Weak Labelling + Human Audit):** Use an instruction-tuned multilingual LLM to generate draft labels + evidence quotes on unlabelled site logs, reviewed in `label_app.py` with dual-annotator Cohen's kappa ($\kappa$) tracking.
   - **Stage 2 (SetFit / QLoRA Fine-Tuning):** Train **SetFit** (contrastive sentence-transformer fine-tuning on `bge-m3` or `paraphrase-multilingual-mpnet-base-v2`, which performs strongly with 20–50 examples per class) or a **LoRA/QLoRA** adapter on a compact multilingual open-weight model (`Qwen2.5-7B-Instruct` or `Gemma-2-9B-IT`) augmented with controlled back-translation (EN $\leftrightarrow$ HI/MR) and code-mixed paraphrasing while holding out a stratified multilingual test split.
4. **On-Premise Privacy-Preserving Deployment:**
   - Host the embedding service and fine-tuned `vLLM`/`Ollama` extraction model on-premise behind `SITESHILD_LLM_BASE_URL` so sensitive near-miss reports never leave the contractor's VPC/site server, preserving SiteShield's deterministic rule/lexicon fallback if the model endpoint is unavailable.
