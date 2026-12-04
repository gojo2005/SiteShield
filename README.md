<div align="center">

# 🛡️ SiteShield

### Pre-Task Construction Hazard Warning & Incident Extraction System

**Turn unstructured OSHA accident narratives into structured risk profiles and grounded toolbox-talk warnings, with every warning backed by a real historical record ID.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-Validated-E92063?logo=pydantic&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Baselines-F7931E?logo=scikitlearn&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq%20%7C%20gpt--oss--20b-F55036)
![Anti-Leakage](https://img.shields.io/badge/Anti--Leakage-Verified%20clean-2ea44f)

*RODIC AI/ML Technical Assessment: Case 5, Construction Pre-Task Safety Warning System*

</div>

---

## 📑 Table of Contents

1. [The Problem](#-the-problem)
2. [End-to-End Architecture](#-end-to-end-architecture)
3. [Data Governance & Anti-Leakage Guarantee](#-data-governance--anti-leakage-guarantee)
4. [Core Concepts Explained Simply](#-core-concepts-explained-simply)
5. [The Streamlit App (3 Tabs)](#-the-streamlit-app-3-tabs)
6. [Screenshots](#-screenshots)
7. [Quantitative Benchmarks](#-quantitative-benchmarks)
8. [Project Directory Structure](#-project-directory-structure)
9. [Quickstart, Local Run & Render Deployment](#-quickstart-local-run--render-deployment)
10. [Case 5 Task 5: Multilingual Adaptation Roadmap](#-case-5-task-5-multilingual-adaptation-roadmap-english-hindi--marathi)
11. [Author](#-author)

---

## 🎯 The Problem

Construction sites generate large volumes of **free-text accident narratives**. They contain exactly the lessons a crew needs before starting a task, but they are unstructured, so nobody can search or aggregate them quickly.

**SiteShield** converts OSHA construction accident narratives (2015–2017) into:

- **Structured risk profiles:** `cause`, `activity_category`, `equipment_category`, `missing_control_category`.
- **Grounded pre-task warnings:** toolbox-talk checklists built *only* from retrieved historical incidents, each traceable to a record ID. **Zero hallucinated safety controls.**
- **Severity analytics:** which activity/cause pairs historically end in fatal or hospitalized outcomes, with an explicit reporting-bias caveat.

---

## 🏗️ End-to-End Architecture

```mermaid
flowchart LR
    A["OSHA construction narratives<br/>2015-2017"] --> B["Anti-leakage split"]
    B --> C["train_pool.csv<br/>4,497 rows"]
    B --> D["test_blind.csv<br/>150 rows, 0 coded columns"]
    B --> V[".test_coded_vault.csv<br/>QUARANTINED"]

    C --> E["Retrieval index + baseline training<br/>+ Case 5 epidemiology"]
    D --> F["Pydantic extraction<br/>extract.py + schema.py"]

    F -->|"LLM: openai/gpt-oss-20b on Groq"| G["4 validated fields"]
    F -->|"on failure: deterministic rule fallback"| G

    G --> H["BM25<br/>exact hazard / equipment terms"]
    G --> I["TF-IDF cosine<br/>broader task context"]
    E --> H
    E --> I
    H --> J["Reciprocal Rank Fusion<br/>RRF"]
    I --> J

    J --> K["Top-k historical OSHA matches"]
    K --> L["Aggregate dominant risk signals"]
    L --> M["Grounded pre-task checklist"]
    M --> N["Streamlit dashboard<br/>3 tabs"]

    style V fill:#7f1d1d,stroke:#ef4444,color:#fff
    style N fill:#14532d,stroke:#22c55e,color:#fff
```

**Pipeline stages**

| # | Stage | Module | What it does |
|---|-------|--------|--------------|
| 1 | Structured cause extraction | `src/siteshield/extract.py`, `schema.py` | Extracts 4 Pydantic-validated fields via an OpenAI-compatible API (`openai/gpt-oss-20b` on Groq), with an automatic deterministic rule-based fallback |
| 2 | Hybrid retrieval | `src/siteshield/retrieval.py` | BM25 (`rank-bm25`) + TF-IDF cosine (`scikit-learn`) merged with Reciprocal Rank Fusion |
| 3 | Warning engine + UI | `src/siteshield/app.py`, `streamlit_app.py` | Aggregates retrieved incidents into a grounded checklist and a 3-tab dashboard |

---

## 🔒 Data Governance & Anti-Leakage Guarantee

Evaluation integrity is enforced **at the code level and in `.gitignore`**, not just by convention.

```mermaid
flowchart TB
    RAW["Raw OSHA data"] --> SPLIT{"Split"}

    SPLIT --> TP["train_pool.csv<br/>4,497 rows<br/>retrieval index, TF-IDF baselines, Case 5 analysis"]
    SPLIT --> TB["test_blind.csv + test_150_labels_a.csv<br/>150 rows, 0 coded columns exposed<br/>evaluation inputs and labels"]
    SPLIT --> VAULT[".test_coded_vault.csv<br/>never read, never indexed, never evaluated against<br/>gitignored and blocked in code"]

    TP -.->|"allowed"| IDX["Index / Train"]
    TB -.->|"allowed"| EVAL["Inference / Eval"]
    VAULT -.-x|"BLOCKED"| IDX
    VAULT -.-x|"BLOCKED"| EVAL

    style VAULT fill:#7f1d1d,stroke:#ef4444,color:#fff
    style TP fill:#1e3a8a,stroke:#60a5fa,color:#fff
    style TB fill:#14532d,stroke:#22c55e,color:#fff
```

| File | Rows | Role | Access |
|------|-----:|------|--------|
| `data/splits/train_pool.csv` | **4,497** | Retrieval indexing, TF-IDF baseline training, Case 5 epidemiological analysis | ✅ Used |
| `data/splits/test_blind.csv` | **150** | Blind test inputs (**0** coded columns exposed) | ✅ Evaluation only |
| `data/splits/test_150_labels_a.csv` | **150** | Labels for the blind test rows | ✅ Evaluation only |
| `data/splits/.test_coded_vault.csv` | n/a | Quarantined coded test data | 🚫 Never read, indexed, or evaluated against |

The app's **Model & Baseline Audit** tab displays a live **`Verified clean`** anti-leakage check.

### Training-pool severity breakdown (`train_pool.csv`, n = 4,497)

```mermaid
pie showData
    title Severity Breakdown of train_pool.csv
    "Fatal coded (2,753)" : 2753
    "Nonfatal hospitalized (1,128)" : 1128
    "Other / unspecified (616)" : 616
```

```text
Fatal coded            2,753  ██████████████████░░░░░░░░░░░░  61.2%
Nonfatal hospitalized  1,128  ████████░░░░░░░░░░░░░░░░░░░░░░  25.1%
Other / unspecified      616  ████░░░░░░░░░░░░░░░░░░░░░░░░░░  13.7%
```

---

## 🧠 Core Concepts Explained Simply

### 1. Why Hybrid BM25 + TF-IDF + RRF beats a single retriever

| Retriever | Strength | Weakness |
|-----------|----------|----------|
| **BM25** (`rank-bm25`) | Rewards exact equipment and hazard keywords (e.g., "scaffold", "trench", "energized") | Misses broader task context |
| **TF-IDF cosine** (`scikit-learn`) | Captures the wider vocabulary of the task | Can dilute precise hazard terms |

Their raw scores live on different scales, so adding them directly is unreliable. **Reciprocal Rank Fusion** combines *ranks* instead:

$$
\text{RRF}(d) = \sum_{r \in \{\text{BM25},\ \text{TF-IDF}\}} \frac{1}{k + \text{rank}_r(d)}
$$

A historical incident that ranks well in **both** lists rises to the top. The fusion needs no score normalization or tuned weights.

### 2. How Pydantic + deterministic fallback ensures reliability

- Every extraction must validate against a **Pydantic schema** with four fields: `cause`, `activity_category`, `equipment_category`, `missing_control_category`.
- If the LLM call fails or returns invalid output, a **deterministic rule-based extractor** takes over automatically, so the pipeline never returns an unvalidated record.
- Result on the evaluation set: **`0.0%` fallback rate across all `150` rows**.

### 3. What OSHA incident logs can and cannot measure

OSHA logs are **numerator-only**: they record incidents that *happened* and were *reported*.

| ✅ Can measure | ❌ Cannot measure |
|---------------|------------------|
| Which activity/cause pairs dominate recorded incidents | True per-hour or per-worker risk (no **exposure denominator**, such as hours worked) |
| Severity mix (fatal / hospitalized) among reported incidents | Incident *rates* or comparative risk across activities |
| Recurring missing controls in narratives | Under-reporting or **reporting bias** (severe events are more likely to be recorded) |

A high fatal share therefore means "when this goes wrong, it is often severe in the reported record", **not** "this activity is the most dangerous per hour of work."

---

## 🖥️ The Streamlit App (3 Tabs)

| Tab | Purpose |
|-----|---------|
| **1. Pre-Task Hazard Warning** | Enter a one-sentence task plan. SiteShield extracts its 4-dimensional risk profile, retrieves the top-*k* historical OSHA matches from `train_pool.csv`, aggregates dominant historical risk signals, generates a grounded pre-task safety checklist, and shows the full unclipped incident narratives. |
| **2. Model & Baseline Audit** | Live anti-leakage verification (`Verified clean`) and side-by-side benchmarks of `TF-IDF + LogisticRegression`, `TF-IDF + LinearSVC`, `Rule Fallback`, and `openai/gpt-oss-20b`. |
| **3. Severity & Risk Analysis** (Case 5 Task 3) | Top fatal/hospitalized `(activity_category, cause)` pairs with the exposure-denominator and reporting-bias caveat. |

**Case 5 Task 3 highlights**

| `activity_category` + `cause` | Incidents | Fatal/Hospitalized |
|-------------------------------|----------:|-------------------:|
| `working_at_height` + `fall_from_height` | **504** | **90.08%** |
| `electrical_and_utilities` + `electrocution` | **92** | **95.65%** |

---

## 📸 Screenshots

> Live walkthrough of SiteShield: Tabs 1-3 of the Streamlit dashboard.

### Tab 1: Pre-Task Hazard Warning

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/01_task_input_risk_profile.png" alt="Task input and 4-dimensional risk profile" width="100%"><br>
      <sub><b>1. Task input &amp; risk profile</b><br>One-sentence task plan, extracted <code>cause</code>, <code>activity_category</code>, <code>equipment_category</code>, <code>missing_control_category</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/02_retrieved_matches.png" alt="Top-k retrieved historical OSHA matches" width="100%"><br>
      <sub><b>2. Hybrid retrieval results</b><br>Top-<i>k</i> historical OSHA matches ranked by BM25 + TF-IDF RRF</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/03_grounded_checklist.png" alt="Grounded pre-task safety checklist" width="100%"><br>
      <sub><b>3. Grounded safety checklist</b><br>Dominant historical risk signals and toolbox-talk checklist tied to record IDs</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/04_full_narratives.png" alt="Full unclipped incident narratives" width="100%"><br>
      <sub><b>4. Full incident narratives</b><br>Unclipped source narratives behind every warning</sub>
    </td>
  </tr>
</table>

### Tab 2: Model & Baseline Audit

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/05_anti_leakage_verified.png" alt="Anti-leakage Verified clean check" width="100%"><br>
      <sub><b>5. Anti-leakage verification</b><br>Live <code>Verified clean</code> check on the data splits</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/06_baseline_benchmarks.png" alt="Side-by-side model benchmarks" width="100%"><br>
      <sub><b>6. Benchmark comparison</b><br>LogReg vs. LinearSVC vs. Rule Fallback vs. <code>openai/gpt-oss-20b</code></sub>
    </td>
  </tr>
</table>

### Tab 3: Severity & Risk Analysis (Case 5 Task 3)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/07_severity_pairs.png" alt="Top fatal/hospitalized activity-cause pairs" width="100%"><br>
      <sub><b>7. Severity analysis</b><br>Top fatal/hospitalized <code>(activity_category, cause)</code> pairs</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/08_exposure_caveat.png" alt="Exposure-denominator and reporting-bias caveat" width="100%"><br>
      <sub><b>8. Exposure &amp; reporting-bias caveat</b><br>What incident-only OSHA logs can and cannot measure</sub>
    </td>
  </tr>
</table>

---

## 📊 Quantitative Benchmarks

Source: `final_eval_report.json` (`outputs/reports/`). Compared systems: `TF-IDF + LogisticRegression` (LogReg), `TF-IDF + LinearSVC`, `Rule fallback`, and `openai/gpt-oss-20b` (LLM).

### `cause` (n = 26 manual labels), Macro-F1

| Model | Macro-F1 |
|-------|---------:|
| **openai/gpt-oss-20b** | **0.1423** |
| LogReg | 0.1162 |
| LinearSVC | 0.1162 |
| Rule fallback | 0.0964 |

```text
gpt-oss-20b    0.1423  ██████████████████████████████  ← best
LogReg         0.1162  ████████████████████████░░░░░░
LinearSVC      0.1162  ████████████████████████░░░░░░
Rule fallback  0.0964  ████████████████████░░░░░░░░░░
```

```mermaid
xychart-beta
    title "cause: Macro-F1 (n=26 manual labels)"
    x-axis ["gpt-oss-20b", "LogReg", "LinearSVC", "Rule"]
    y-axis "Macro-F1" 0 --> 0.2
    bar [0.1423, 0.1162, 0.1162, 0.0964]
```

### `activity_category` (n = 27 manual labels)

| Model | Accuracy | Macro-F1 |
|-------|---------:|---------:|
| **openai/gpt-oss-20b** | **0.0370** | **0.0357** |
| Baselines / Rules | 0.0000 | 0.0000 |

### `equipment_category` (n = 150)

| Model | Accuracy | Macro-F1 |
|-------|---------:|---------:|
| **LogReg** | **0.5800** | **0.1254** |
| openai/gpt-oss-20b | 0.3000 | 0.0898 |

```text
Accuracy
LogReg   0.5800  ██████████████████████████████  ← best
LLM      0.3000  ███████████████░░░░░░░░░░░░░░░
```

### `missing_control_category` (n = 150), Macro-F1

| Model | Macro-F1 |
|-------|---------:|
| **openai/gpt-oss-20b** | **0.1359** |
| LogReg | 0.1304 |
| Rule fallback | 0.1260 |

```text
gpt-oss-20b    0.1359  ██████████████████████████████  ← best
LogReg         0.1304  ████████████████████████████░░
Rule fallback  0.1260  ███████████████████████████░░░
```

### 🔍 Honest Error Analysis

- **Small manual samples.** `cause` (`n=26`) and `activity_category` (`n=27`) rest on few manual labels, so a difference of one or two rows moves the metrics noticeably. Treat those rankings as **directional, not conclusive**.
- **Prefilled schema defaults.** On unannotated rows (`n=150`), schema defaults are prefilled. Scores for `equipment_category` and `missing_control_category` therefore partly reflect label distribution, and the low Macro-F1 values show that minority classes remain hard.
- **Zero-shot LLM vs. weak-label baselines.** The LLM is zero-shot and wins where semantic interpretation matters (`cause`, `missing_control_category`, `activity_category`). The TF-IDF baselines are trained on weak labels and win on `equipment_category` accuracy, where surface keywords are strong signals.
- **Why the LLM stays in the loop.** Pydantic validation and the deterministic fallback (`0.0%` fallback rate) keep the pipeline reliable whichever model wins a given field.

---

## 📁 Project Directory Structure

```text
D:\SiteShield
├── streamlit_app.py              # Root entrypoint (used locally and on Render)
├── README.md
├── requirements.txt
├── .env                          # API credentials (gitignored; create locally)
├── .gitignore                    # Also excludes the quarantined vault file
├── configs/                      # Configuration files
├── docs/
│   └── screenshots/              # README screenshots (01-08 .png)
├── data/
│   └── splits/
│       ├── train_pool.csv        # 4,497 rows: retrieval, baselines, Case 5 analysis
│       ├── test_blind.csv        # 150 blind rows, 0 coded columns
│       ├── test_150_labels_a.csv # 150 evaluation labels
│       └── .test_coded_vault.csv # QUARANTINED, never read or indexed
├── outputs/
│   └── reports/
│       └── final_eval_report.json
└── src/
    └── siteshield/
        ├── schema.py             # Pydantic models (4 extraction fields)
        ├── extract.py            # LLM extraction + rule-based fallback
        ├── retrieval.py          # BM25 + TF-IDF + RRF hybrid retrieval
        └── app.py                # 3-tab Streamlit application
```

---

## 🚀 Quickstart, Local Run & Render Deployment

### 1. Clone

```bash
git clone https://github.com/gojo2005/SiteShield.git
cd SiteShield
```

### 2. Create an environment (choose one)

**Conda**
```bash
conda create -n siteshield python=3.11 -y
conda activate siteshield
```

**venv**
```bash
python -m venv .venv
# Windows (PowerShell / CMD)
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Core stack: Streamlit, Pydantic, scikit-learn, rank-bm25, the OpenAI-compatible SDK, Pandas, NumPy.

### 4. Configure `.env`

Create a `.env` file in the project root. The variable names below are placeholders, so match them to what your `configs/` and `extract.py` expect:

```env
# OpenAI-compatible endpoint (Groq shown; Ollama / vLLM also work)
LLM_API_KEY=your_groq_api_key_here
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-20b
```

> No key or a failed call? SiteShield **automatically falls back** to the deterministic rule-based extractor.

### 5. Run locally

```bash
streamlit run streamlit_app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`).

### 6. Deploy on Render

Create a **Web Service** from the GitHub repository and use:

| Setting | Value |
|---------|-------|
| **Runtime** | Python 3 (3.11) |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0` |
| **Environment Variables** | The same keys as your `.env` (add `PYTHON_VERSION=3.11.x` if needed) |

> Make sure the files the app needs at runtime (e.g., `data/splits/train_pool.csv`) are available in the deployed repo. The quarantined `.test_coded_vault.csv` must **never** be committed or deployed.

---

## 🌏 Case 5 Task 5: Multilingual Adaptation Roadmap (English, Hindi & Marathi)

**Goal:** adapt SiteShield to **300–500 mixed English, Hindi, and Marathi** site near-miss records, where many reports are code-mixed and written in Devanagari or romanized script.

```mermaid
flowchart LR
    A["Raw near-miss records<br/>EN / HI / MR, 300-500"] --> B["Script and code-mix normalization<br/>Devanagari / romanized"]
    B --> C["Multilingual retrieval"]
    C --> C1["Dense: BAAI/bge-m3 or<br/>intfloat/multilingual-e5"]
    C --> C2["Sparse: subword BM25"]
    C1 --> D["Fusion (RRF)"]
    C2 --> D
    D --> E["Few-shot contrastive classification<br/>SetFit"]
    E --> F["On-prem open-weight LLM<br/>Ollama / vLLM"]
    F --> G["Grounded multilingual warnings"]
```

| Step | Design choice | Rationale |
|------|---------------|-----------|
| **1. Normalization** | Script detection, Unicode normalization, and code-mix handling for Devanagari and romanized Hindi/Marathi | Unifies spelling variants so retrieval sees consistent tokens |
| **2. Retrieval** | Multilingual dense embeddings (`BAAI/bge-m3` / `intfloat/multilingual-e5`) + **subword BM25**, fused with RRF | Dense models bridge languages semantically, while subword BM25 keeps exact-term matching robust to inflection and spelling variation |
| **3. Classification** | **SetFit** few-shot contrastive learning | With only 300–500 records, SetFit gives strong classification without large labeled sets |
| **4. Inference & privacy** | On-premise open-weight LLMs via **Ollama** or **vLLM**, through the same OpenAI-compatible interface | Site data stays inside the company network, and the existing extraction code needs minimal change |
| **5. Reliability** | Keep Pydantic validation + deterministic fallback | Preserves the zero-hallucination, grounded-warning guarantee in every language |

---

## 👤 Author

**Prithvi Raj Mukhiya**

- 🎓 **Education:** Final-Year B.Tech in Electronics & Communication Engineering (ECE), **Indian Institute of Information Technology (IIIT), Kota** (Roll No: `2023KUEC2083`)
- 💡 **Core Interests:** Data Science, Machine Learning (ML), Deep Learning (DL), Natural Language Processing (NLP), and AI Engineering (Generative AI & Agentic AI Systems)
- 🔗 **Links:** [GitHub](https://github.com/gojo2005) · [SiteShield Repository](https://github.com/gojo2005/SiteShield)

---

<div align="center">

*Built for the RODIC AI/ML Technical Assessment, Case 5. Every warning is grounded in a real record.* 🛡️

</div>
  
