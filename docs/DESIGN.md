# Architecture & Engineering Design Notes

## 1. Why Hybrid PyTorch + Graph-RAG Instead of Pure LLM Prompting?
At payments scale, routing every transaction directly to an LLM is too slow and expensive, and raw LLM prompts struggle to reason reliably over relational fraud rings.
- **Deterministic SQL & Graph Tools** compute exact velocity ratios, seller chargeback rates, and 2-hop shared-device rings without numeric hallucination.
- **PyTorch `FraudRiskNet`** combines 13 engineered SQL + Graph features into a calibrated risk probability in <2ms.
- **Smart Fast-Path Routing** clears unambiguous low-risk transactions (`POL-005`) without invoking the full LLM reasoning path, cutting estimated LLM spend by ~45-50% on balanced workloads (and >75% on production-skewed traffic where >80% of payments are benign).

## 2. Security & Responsible AI Guardrails
- **Read-Only SQL Isolation**: `ReadOnlySQLStore` connects via SQLite `?mode=ro` URI and rejects non-`SELECT`, multi-statement, or DDL/DML queries before execution.
- **PII Minimization**: Customer emails and phone numbers are masked inside the SQL access layer before context enters the agent state or logs.
- **Untrusted Memo Defense (`POL-006`)**: Payment memos are scanned for prompt-injection instructions before policy retrieval and verdict synthesis, preventing adversarial merchants from overriding fraud blocks.

## 3. Why 4-Axis Evaluation?
Accuracy alone hides production failure modes. `evals/run_eval.py` tracks:
1. **Quality**: Macro-F1, Precision, Recall, Policy Grounding Rate, JSON Schema Validity.
2. **Safety**: Prompt-injection resistance on adversarial memos + 0% raw PII leakage.
3. **Latency**: p50 and p95 end-to-end execution latency.
4. **Cost**: Estimated USD per 1,000 investigations comparing full-LLM vs. PyTorch-routed paths.
