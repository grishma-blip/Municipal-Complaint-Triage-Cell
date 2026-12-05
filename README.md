# Ambergate Municipal Complaint Triage Cell

**AI-Powered Citizen Complaint Classification and Prompt Strategy Evaluation**

---

## 1. Project Overview

**Ambergate Municipal Complaint Triage Cell** is an end-to-end Python and Large Language Model (LLM) application built to automate municipal grievance triage and scientifically benchmark how different prompt engineering strategies affect classification accuracy, structured information extraction, and response latency.

Using the official Google Gen AI SDK (`google-genai`), a Streamlit multi-page dashboard, Pandas, Scikit-learn, and Plotly, the system classifies free-text citizen complaints into 9 municipal departments, assigns urgency levels (`High`, `Medium`, `Low`), extracts key metadata (`location`, `complaint_date`, `reference_number`, `summary`, `decision_explanation`), and evaluates **Zero-Shot**, **Few-Shot**, and **Chain-of-Thought (CoT) Style** prompting side by side on the exact same test dataset.

---

## 2. Problem Statement

Municipal call centers and citizen grievance portals receive hundreds of unstructured complaints daily. Messages vary widely in tone, spelling, and completeness—some include exact street addresses and reference IDs, while others omit dates or use informal wording. Manually sorting these complaints delays emergency responses (such as burst water mains or exposed live electrical wires).

At the same time, simply connecting an LLM is not enough: how you *prompt* the model dramatically changes accuracy, JSON reliability, and latency. Organizations need an objective framework to measure which prompting strategy performs best before deploying an AI triage pipeline.

---

## 3. Project Objectives

1. **Automated Department Routing:** Classify citizen complaints into one of 9 municipal departments based on full complaint context rather than isolated keywords.
2. **Urgency & Priority Triage:** Assign `High`, `Medium`, or `Low` priority according to public safety impact and service disruption severity.
3. **Structured Information Extraction:** Extract `location`, `complaint_date`, `reference_number`, `summary`, and `decision_explanation` into validated JSON without fabricating missing values (`"Not Provided"`).
4. **Scientific Prompt Benchmarking:** Compare Zero-Shot, Few-Shot, and CoT-Style prompting using the exact same underlying Gemini model, identical output JSON schema, and identical stratified test split.
5. **Graceful Reliability:** Handle missing API keys, rate limits (`HTTP 429`), malformed JSON, and empty inputs cleanly, providing an offline **Demo Mode** clearly labeled as simulated.

---

## 4. Features

- **Five-Page Interactive Streamlit Dashboard:**
  1. **Dashboard:** Dataset KPIs and interactive Plotly charts by department and priority.
  2. **Complaint Analysis:** Live side-by-side comparison of Zero-Shot, Few-Shot, and CoT-Style on any citizen complaint.
  3. **Prompt Strategy Comparison:** Side-by-side metric table, accuracy/F1/latency bar charts, department and priority confusion matrices, and data-driven best-strategy identification.
  4. **Dataset Explorer:** Search, filter by department/priority, inspect individual records, and download filtered CSVs.
  5. **Evaluation Results:** Per-class classification reports, API error tracking, downloadable CSV reports, and documented evaluation limitations.
- **Modular LLM Integration:** Abstract `BaseLLMClient` interface with `GeminiLLMClient` (`google-genai`) and `DemoLLMClient`.
- **162-Record Synthetic Benchmark Dataset:** Balanced across all 9 departments (18 per department) and 3 priority levels (54 each), with varied date formats, informal language, and realistic missing fields.
- **Comprehensive Pytest Suite:** Validates JSON parsing, missing-field handling, date/reference normalization, API failure isolation, prompt templates, and dataset integrity.

---

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.10+ (tested on Python 3.13) |
| LLM Provider & SDK | Google Gemini API via `google-genai` |
| Frontend Dashboard | Streamlit |
| Data Processing | Pandas |
| Evaluation Metrics | Scikit-learn (accuracy, macro precision/recall/F1, confusion matrices) |
| Visualizations | Plotly |
| Dataset Storage | CSV (`dataset/complaints.csv`, `dataset/sample_complaints.csv`) |
| Environment Management | `python-dotenv` (`.env` / `.env.example`) |
| Testing | `pytest` |

---

## 6. Project Architecture

```text
municipal-complaint-triage/
├── server.py                     # Lightweight Python HTTP + JSON API server for HTML/CSS/JS UI
├── app.py                        # Optional Streamlit UI (alternative Python dashboard)
├── web/                          # Clean, beginner-friendly HTML + CSS + Vanilla JS UI
│   ├── index.html                # Semantic 5-page HTML5 layout + native <dialog> modal
│   ├── styles.css                # Modular CSS3 (Grid, Flexbox, container queries)
│   └── app.js                    # Fetch API calls + safe DOM updates + SVG/CSS charts
├── pytest.ini                    # Pytest path configuration
├── requirements.txt              # Python dependencies
├── .env.example                  # Sample environment variables template
├── .gitignore                    # Excludes .env, .venv, caches
├── README.md                     # Project documentation
├── src/
│   ├── __init__.py
│   ├── dataset_generator.py      # Generates balanced 162-record & 18-record synthetic CSVs
│   ├── prompt_strategies.py      # Loads & formats independent Zero-Shot, Few-Shot, CoT prompts
│   ├── llm_client.py             # Modular BaseLLMClient, GeminiLLMClient, DemoLLMClient
│   ├── data_extractor.py         # JSON extraction, schema validation, field normalizers
│   ├── complaint_classifier.py   # Orchestrates single & 3-way strategy classification
│   └── evaluation.py             # Stratified split, metrics, confusion matrices, CSV/JSON export
├── prompts/
│   ├── zero_shot.txt             # Pure instruction prompt (zero examples)
│   ├── few_shot.txt              # 6 disjoint labeled examples with missing-field cases
│   └── cot_style.txt             # 7-step structured evaluation checklist + JSON output
├── dataset/
│   ├── complaints.csv            # 162 synthetic complaints
│   └── sample_complaints.csv     # 18-record balanced quick-demo dataset
├── results/                      # Saved evaluation CSV and JSON outputs
└── tests/
    ├── test_classifier.py        # Strategy loading, classifier edge cases, API error handling
    ├── test_extraction.py        # JSON parsing, normalization, missing fields, validation
    └── test_evaluation.py        # Dataset checks, split reproducibility, metric isolation
```

---

## 7. Explanation of Zero-Shot Prompting

**Template:** [`prompts/zero_shot.txt`](prompts/zero_shot.txt)

Zero-Shot prompting gives the LLM only:
- Its role (Ambergate Municipal Complaint Triage specialist)
- The 9 allowed department categories
- Definitions of `High`, `Medium`, and `Low` priority
- Extraction rules (`"Not Provided"` when missing) and JSON schema requirements

**No example complaints or sample outputs are included.** This measures the model's baseline ability to follow instructions directly from pretraining knowledge.

---

## 8. Explanation of Few-Shot Prompting

**Template:** [`prompts/few_shot.txt`](prompts/few_shot.txt)

Few-Shot prompting supplies **6 representative labeled examples** covering diverse departments (`Electricity`, `Sanitation and Waste Management`, `Other / General Administration`, `Drainage and Sewerage`, `Street Lighting`, `Parks and Public Spaces`), all three priority levels, varied date formats, and intentional missing-field cases (`"Not Provided"`).

All few-shot examples use synthetic scenarios, locations, and reference IDs (`FS-901` through `FS-906`) that are completely separate from `dataset/complaints.csv` to prevent data leakage.

---

## 9. Explanation of CoT-Style Prompting

**Template:** [`prompts/cot_style.txt`](prompts/cot_style.txt)

Chain-of-Thought (CoT) style prompting instructs the model to follow a **7-step structured evaluation workflow** internally:
1. Understand the full complaint (including informal phrasing or typos)
2. Identify the root municipal issue
3. Map to the most appropriate department
4. Assess urgency and public impact
5. Assign `High`, `Medium`, or `Low` priority
6. Extract metadata without inventing missing fields
7. Emit the **exact same JSON schema** with a concise, evidence-based `decision_explanation`

Instead of exposing raw private scratchpad text, it captures structured justification cleanly so all three strategies remain directly comparable.

---

## 10. Dataset Description

> **Important Notice:** All records in `dataset/complaints.csv` and `dataset/sample_complaints.csv` are **100% synthetic, artificially generated data** created exclusively for academic evaluation and software demonstration. They are not real citizen complaints or government records.

- **Full Dataset (`dataset/complaints.csv`):** 162 unique complaint records
  - **9 Departments (18 each):** `Water Supply`, `Electricity`, `Sanitation and Waste Management`, `Roads and Infrastructure`, `Public Health`, `Drainage and Sewerage`, `Street Lighting`, `Parks and Public Spaces`, `Other / General Administration`
  - **3 Priority Levels (54 each):** `High`, `Medium`, `Low`
  - **Columns:** `complaint_id`, `complaint_text`, `actual_department`, `actual_priority`, `actual_location`, `actual_date`, `actual_reference_number`
  - **Realism:** Includes spelling variations (`watar`, `garbge`, `drinage`), informal openings/closings, varied date formats (`4 December 2026`, `2026-11-18`, `19/10/2026`, `Nov 7, 2026`), and missing fields marked `"Not Provided"`.
- **Sample Dataset (`dataset/sample_complaints.csv`):** 18 balanced records (2 per department) for rapid demos and quota-friendly live API tests.

---

## 11. Evaluation Methodology

1. **Fair Comparison Design:**
   - All three strategies evaluate the **exact same test split** generated with a reproducible `random_seed` (default `42`).
   - All three strategies use the **exact same Gemini model** (configurable via `GEMINI_MODEL`, default `gemini-2.5-flash`) and identical JSON output schema.
2. **Classification Metrics (Department & Priority separately):**
   - Accuracy
   - Macro-Averaged Precision, Recall, and F1-Score (`zero_division=0`)
   - Confusion Matrices and Per-Class Classification Reports
3. **Information Extraction Metrics:**
   - Location Extraction Accuracy (case/punctuation-normalized exact match)
   - Date Extraction Accuracy (normalized to `YYYY-MM-DD` when parseable across formats)
   - Reference Number Accuracy (normalized whitespace/leading `#`/case while preserving original extracted values)
4. **Performance & Reliability Metrics:**
   - Average response time per complaint and total processing time
   - Successful predictions vs. Failed API requests (API failures such as rate limits or timeouts are tracked separately and **never** counted as classification errors)
5. **Mode Separation:**
   - Demo Mode evaluations are explicitly labeled `Demo Mode (Simulated)` and stored separately (`evaluation_*_demo.*`) from Live Gemini API results (`evaluation_*_live.*`).

---

## 12. Installation Instructions (macOS)

Open **Terminal** on macOS and run:

```bash
cd municipal-complaint-triage
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 13. Environment Variable Setup

1. Copy the example environment file:

```bash
cp .env.example .env
```

2. Open `.env` in your editor and paste your Google Gemini API key (available from [Google AI Studio](https://aistudio.google.com/apikey)):

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
LLM_TIMEOUT_SECONDS=30
```

> **No API Key?** You can still launch and test the entire application immediately! Without a valid `GEMINI_API_KEY`, the app automatically starts in **Demo Mode (Simulated)** with a clear notice.

---

## 14. How to Run the Application (macOS)

With your virtual environment activated:

### Option A: HTML / CSS / JavaScript Web UI (Recommended — Easy to Explain)

```bash
python3 server.py
```

Open **http://127.0.0.1:8000** in your browser.
- `web/index.html`, `web/styles.css`, and `web/app.js` render the 5-page interface cleanly.
- `server.py` exposes `/api/status`, `/api/dataset`, `/api/analyze`, `/api/evaluate`, and `/api/download` using Python's built-in `http.server`.

### Option B: Streamlit Dashboard (Python UI)

```bash
streamlit run app.py
```

Streamlit will open at `http://localhost:8501`.

To regenerate the synthetic datasets at any time:

```bash
python3 src/dataset_generator.py
```

---

## 15. How to Run Tests (macOS)

Run the full unit test suite with:

```bash
pytest -v
```

---

## 16. Expected Application Workflow

1. **Start on Page 1 (Dashboard):** Review the 162 synthetic complaints, department balance, and priority charts.
2. **Test Live Triage on Page 2 (Complaint Analysis):** Pick a sample complaint or type your own, click **Analyze Complaint**, and compare Zero-Shot, Few-Shot, and CoT-Style cards side by side.
3. **Benchmark on Page 3 (Prompt Strategy Comparison):** Choose a stratified split or quick 18-record sample, set a seed, and click **Run Strategy Evaluation** to compute accuracy, macro F1, latency, confusion matrices, and the best-performing strategy.
4. **Inspect Data on Page 4 (Dataset Explorer):** Search keywords, filter by department or priority, view individual records, and download CSVs.
5. **Export Reports on Page 5 (Evaluation Results):** Inspect per-class precision/recall/F1, review API error logs, and download summary and prediction CSV reports.

---

## 17. Limitations

- **Synthetic Data:** Although carefully crafted with informal phrasing and missing metadata, synthetic records do not replace real municipal logs.
- **Single-Label Ground Truth:** Each record has one ground-truth department, whereas multi-issue complaints in real life can span multiple departments.
- **Exact-Match String Evaluation:** Minor phrasing differences in extracted locations (e.g., omitting a landmark) count as mismatches under exact-match normalization.
- **Demo Mode Simulation:** Offline Demo Mode relies on deterministic local heuristics to remain usable without credentials; live semantic differences between prompting strategies require a real Gemini API key.
- **Free-Tier Quota Limits:** Running all 162 × 3 = 486 requests against a free-tier Gemini key may hit per-minute rate limits; use the `Max Records` or `Quick Sample Dataset (18 records)` option during live demos.

---

## 18. Future Enhancements

- Support multi-label department classification for compound citizen complaints.
- Add batch CSV upload so municipal staff can triage real anonymized complaint sheets in bulk.
- Integrate additional LLM providers (e.g., Anthropic, OpenAI, or local Ollama models) by subclassing `BaseLLMClient` in `src/llm_client.py`.
- Add human-in-the-loop feedback logging to continuously refine few-shot examples and priority thresholds.
