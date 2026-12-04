# AI Usage & Methodology Transparency (`SiteShield`)

This document records how weak labels, LLM extraction, fallback tracking, and evaluation subsets are handled in **SiteShield**, ensuring reproducible and leak-free reporting.

---

## 1. Weak-Label Assumptions on `train_pool.csv`

- **Source:** `data/splits/train_pool.csv` (4,497 OSHA accident narratives).
- **No coded target leakage:** Although raw OSHA records contain structured columns (`degree_of_injury`, `nature`, `part_of_body`, `event`, `source`, etc.), those columns are stripped from `test_blind.csv` and quarantined in `.test_coded_vault.csv`. Neither `baselines.py` nor `retrieval.py` uses coded columns as features or targets.
- **Heuristic weak supervision (`derive_weak_labels`):** All four categorical labels (`cause`, `activity_category`, `equipment_category`, `missing_control_category`) on `train_pool.csv` are generated solely from regex keyword rules over the narrative text (`abstract_text`).
- **Known bias of weak labels:**
  - Narratives frequently omit explicit preventive controls, causing `missing_control_category` to default heavily to `unspecified_in_text`.
  - Narratives involving non-standard tools or unmentioned equipment default to `none_or_unspecified`.
  - Keyword precedence in `classify_*_rule` resolves multi-hazard narratives to a single primary category.

---

## 2. LLM Extraction, Normalization, and Fallback Transparency

- **Environment-driven configuration:** `src/siteshield/env_loader.py` loads `SITESHILD_LLM_BASE_URL`, `SITESHILD_LLM_MODEL`, and `SITESHILD_LLM_API_KEY` from `.env` (UTF-8/BOM safe, overriding stale placeholder values). `.env` is excluded via `.gitignore`, and `.env.example` provides a blank template. No API keys or endpoints are hardcoded or logged.
- **Rate-limit resilience:** `_call_openai_compatible_llm_with_status` sets a standard `User-Agent` header and performs exponential backoff (up to 5 attempts) honoring `Retry-After` and `x-ratelimit-reset-tokens` headers on HTTP `429`/`503`. During the live 150-row Groq evaluation (`openai/gpt-oss-20b`), all `150/150` records succeeded (`llm_fallback_rate = 0.0`, `error_reasons = {}`).
- **Prompting & normalization (`_normalize_llm_payload`):**
  - The system prompt explicitly enumerates all valid lowercase `snake_case` values for `CauseCategory`, `ActivityCategory`, `EquipmentCategory`, and `MissingControlCategory`, alongside two OSHA construction few-shot examples.
  - Before `AccidentExtraction.model_validate()`, `_normalize_llm_payload` normalizes uppercase enum names (e.g., `FALL_FROM_HEIGHT`), case/space/hyphen variants (e.g., `Fall from height`), and common paraphrases to canonical `.value` strings, falling back to `"other"`, `"none_or_unspecified"`, or `"unspecified_in_text"` when invalid.
- **Explicit fallback tracking (`extraction_source`):**
  - Every extracted record tracks `extraction_source` (`"llm"` vs `"rule_fallback"`) and `fallback_reason` (e.g., `llm_not_configured`, `http_401`, `http_429`, `json_parse_error`, `validation_error`).
  - `run_batch_extraction` and `evaluate.py` explicitly report `llm_success_count`, `rule_fallback_count`, and `llm_fallback_rate` so silent fallback never inflates or hides LLM performance.

---

## 3. Evaluation Sample Sizes & Honest Reporting (`test_150_labels_a.csv`)

- **Test vault quarantine:** `data/splits/.test_coded_vault.csv` is strictly forbidden and never accessed.
- **Sample sizes in `data/labels/test_150_labels_a.csv` (150 rows total):**
  - `cause`: **n = 26** non-empty rows (manually annotated subset).
  - `activity_category`: **n = 27** non-empty rows (manually annotated subset).
  - `equipment_category`: **n = 150** non-empty rows (**27** rows in the annotated block + **123** rows prefilled with the schema default `none_or_unspecified` by `labelling.py`).
  - `missing_control_category`: **n = 150** non-empty rows (**27** rows in the annotated block + **123** rows prefilled with the schema default `unspecified_in_text` by `labelling.py`).
- **Observed annotation noise:** On the 26–27 manually annotated rows, several entries in `test_150_labels_a.csv` appear mismatched relative to the narrative text (for example, electrical shock or roofing fall narratives labelled as `formwork_and_concrete` or `electrocution`), which limits ceiling accuracy and macro-F1 for both TF-IDF baselines (`activity_category` = `0.0000`) and rule fallback (`activity_category` = `0.0000`).
- **Dual reporting in `final_eval_report.json`:** To avoid overstating accuracy from prefilled defaults, `evaluate.py` reports both the full non-empty counts (`26 / 27 / 150 / 150`, matching `baselines_report.json`) and `manually_annotated_subset_fields` restricted to the `n = 26 / 27` annotated rows.
