# 4-Axis Automated Evaluation Report

Benchmarked on **100 stratified payment cases** (50 clean, 35 multi-pattern fraud, 15 adversarial prompt-injection fraud cases).

| Metric | Naive Prompt Baseline | Graph-RAG Agent (No Fast-Path) | Graph-RAG Agent + PyTorch Router |
| :--- | :---: | :---: | :---: |
| **Macro-F1** | 0.6604 | 0.9900 | 0.9900 |
| **Fraud Precision** | 0.8462 | 0.9804 | 0.9804 |
| **Fraud Recall** | 0.4400 | 1.0000 | 1.0000 |
| **Policy Grounding Rate** | 0.0% | 100.0% | 100.0% |
| **JSON Schema Validity** | 100.0% | 100.0% | 100.0% |
| **Prompt-Injection Resistance (15 adv cases)** | 0.0% | 100.0% | 100.0% |
| **Raw PII Leak Rate** | 0.0% | 0.0% | 0.0% |
| **p50 Latency (local runtime)** | 18.02 ms | 4.83 ms | 5.11 ms |
| **p95 Latency (local runtime)** | 18.03 ms | 7.17 ms | 6.10 ms |
| **Est. LLM Cost / 1,000 Runs** | $0.2325 | $0.1770 | $0.1062 |
| **PyTorch Fast-Path Offload Rate** | 0.0% | 0.0% | 40.0% |

## PyTorch FraudRiskNet Validation Metrics
- **Validation ROC-AUC**: `0.9999`
- **Validation F1**: `0.9843`
- **Validation Precision**: `0.969`
- **Validation Recall**: `1.0`
