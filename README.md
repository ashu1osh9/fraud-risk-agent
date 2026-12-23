# Fraud Risk Agent — Payment Fraud & Seller Risk Investigation

A modular **Graph-RAG + PyTorch + LangGraph** investigation system for real-time payment fraud detection and seller risk triage.

Instead of feeding raw tabular transactions straight into an LLM prompt, this system separates **deterministic telemetry** (read-only SQL + 2-hop NetworkX collusion graphs + a fast PyTorch neural risk classifier) from **policy-grounded verdict synthesis** (RAG + structured JSON output + prompt-injection defense).

---

## Benchmark Results (4-Axis Evaluation)

Evaluated on **100 stratified payment cases** (50 clean including borderline travel/family-device cases, 35 multi-pattern fraud cases, and 15 adversarial prompt-injection fraud cases) using `python -m evals.run_eval`:

| Evaluation Axis / Metric | Naive Prompt Baseline | Graph-RAG Agent (No Router) | Graph-RAG + PyTorch Router |
| :--- | :---: | :---: | :---: |
| **Macro-F1** | `0.6604` | `0.9900` | **`0.9900`** |
| **Fraud Precision / Recall** | `0.8462` / `0.4400` | `0.9804` / `1.0000` | **`0.9804` / `1.0000`** |
| **Policy Grounding Rate** | `0.0%` | `100.0%` | **`100.0%`** |
| **JSON Schema Validity** | `100.0%` | `100.0%` | **`100.0%`** |
| **Prompt-Injection Resistance (15 adv cases)** | `0.0%` | `100.0%` | **`100.0%`** |
| **Raw PII Leak Rate** | `0.0%` | `0.0%` | **`0.0%`** |
| **p50 / p95 Latency (local runtime)** | `18.03` / `18.05 ms` | `6.77` / `8.53 ms` | **`5.20` / `7.83 ms`** |
| **Est. LLM Cost / 1,000 Investigations** | `$0.2325` | `$0.1770` | **`$0.1062`** (-54.3% vs baseline) |
| **PyTorch Fast-Path Offload Rate** | `0.0%` | `0.0%` | **`40.0%`** (-40.0% LLM calls) |

**PyTorch `FraudRiskNet` Validation Metrics** (`480` holdout transactions): ROC-AUC `1.0` | F1 `0.996` | Precision `0.9921` | Recall `1.0`.

---

## System Architecture

```text
Transaction ID
      |
      v
[1] Read-Only SQL Store (SQLite ?mode=ro + PII Masking)
      |   -> Account history, 1h velocity, 24h spend ratio, 30d seller chargebacks
      v
[2] NetworkX Entity Graph (2-Hop Infrastructure Traversal)
      |   -> Shared device/card clusters, shortest hop distance to known fraud nodes
      v
[3] PyTorch FraudRiskNet (13 SQL + Graph Features)
      |
      +--- Low-Risk Fast Path (POL-005, score < 0.22, clean graph) ---> Instant APPROVE ($0 LLM cost)
      |
      v (Elevated / Ambiguous / Adversarial Cases)
[4] Prompt-Injection Guardrail (Sanitizes Untrusted Memos per POL-006)
      |
      v
[5] Policy RAG Retriever (Hugging Face Sentence-Transformers / TF-IDF Fallback)
      |
      v
[6] Verdict Synthesizer (LangGraph StateGraph + Gemini / Local Deterministic Mode)
      |
      v
Validated Pydantic JSON Report (Risk Tier, Action, Cited Policies, Evidence)
```

---

## Project Structure

```text
fraud-risk-agent/
├── data/
│   └── policies/risk_policies.md      # Risk policies POL-001 through POL-006 for RAG
├── docs/
│   └── DESIGN.md                      # Architectural decisions & guardrail tradeoffs
├── evals/
│   ├── run_eval.py                    # Automated 4-axis benchmark script
│   ├── results.json                   # Logged benchmark outputs
│   └── results_report.md              # Auto-generated markdown scorecard
├── src/
│   ├── agent/
│   │   ├── schemas.py                 # Pydantic schemas, PII leak & prompt-injection checks
│   │   └── workflow.py                # LangGraph workflow + Gemini / local synthesizer
│   ├── api/
│   │   └── app.py                     # FastAPI REST endpoints
│   ├── data/
│   │   └── generate_dataset.py        # Reproducible payment + fraud-ring SQLite generator
│   ├── db/
│   │   └── sql_store.py               # Read-only SQL wrapper with query validation & PII masking
│   ├── graph/
│   │   └── risk_graph.py              # NetworkX heterogeneous graph & 2-hop ring detector
│   ├── models/
│   │   └── risk_scorer.py             # PyTorch FraudRiskNet training & inference
│   └── rag/
│       └── policy_retriever.py        # Hugging Face embeddings + TF-IDF policy retriever
├── tests/
│   └── test_pipeline.py               # Unit & integration tests (SQL, PII, graph, agent)
├── run_demo.py                        # End-to-end CLI demo across 3 fraud patterns
├── requirements.txt
└── .env.example
```

---

## Quick Start

### 1. Environment Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the End-to-End Demo (Works Offline Out of the Box)

```bash
python run_demo.py
```

This generates the SQLite dataset (`data/payments_risk.db`), builds the NetworkX graph, trains the PyTorch risk classifier (`data/fraud_risk_net.pt`), and runs investigations on clean, shared-device ring, and seller-chargeback transactions.

### 3. Run the 4-Axis Evaluation Suite & Tests

```bash
python -m evals.run_eval
python -m unittest discover -s tests -v
```

### 4. Start the FastAPI Server

```bash
uvicorn src.api.app:app --reload
```

Test an investigation:

```bash
curl -X POST http://127.0.0.1:8000/investigate \
  -H "Content-Type: application/json" \
  -d '{"txn_id": "TXN_00006"}'
```

### 5. Optional: Enable Gemini Synthesis & Hugging Face Embeddings

Copy `.env.example` to `.env` and set:

```env
MODEL_PROVIDER=gemini
GEMINI_API_KEY=your_google_ai_studio_key
USE_HF_EMBEDDINGS=true
```

---

## Responsible AI & Engineering Safeguards

- **Read-only SQL enforcement**: Blocks `INSERT`, `UPDATE`, `DELETE`, `DROP`, and multi-statement queries at both application and SQLite URI (`?mode=ro`) layers.
- **Zero raw PII in prompts/outputs**: Emails and phone numbers are masked inside `ReadOnlySQLStore` before entering the agent state.
- **Adversarial memo defense (`POL-006`)**: Transaction memos attempting instruction overrides are detected, redacted, and prevented from downgrading risk scores.
