"""Quick CLI script to initialize data, train PyTorch model, and investigate sample transactions."""

from __future__ import annotations

import json

from src.agent.workflow import FraudInvestigationAgent
from src.data.generate_dataset import DEFAULT_DB_PATH, generate_database
from src.db.sql_store import ReadOnlySQLStore
from src.graph.risk_graph import PaymentRiskGraph
from src.models.risk_scorer import DEFAULT_MODEL_PATH, RiskScorerService
from src.rag.policy_retriever import PolicyRetriever


def main() -> None:
    if not DEFAULT_DB_PATH.exists():
        print("[1/4] Generating synthetic payment & fraud-ring SQLite database...")
        generate_database(DEFAULT_DB_PATH)

    store = ReadOnlySQLStore(DEFAULT_DB_PATH)
    records = store.get_all_transactions_for_modeling()

    print("[2/4] Building NetworkX heterogeneous payment risk graph...")
    graph = PaymentRiskGraph()
    graph.build_from_records(records)

    print("[3/4] Loading/training PyTorch FraudRiskNet classifier...")
    scorer = RiskScorerService(DEFAULT_MODEL_PATH)
    if not DEFAULT_MODEL_PATH.exists():
        metrics = scorer.train(records, graph)
        print(f"      Validation ROC-AUC: {metrics['val_roc_auc']} | F1: {metrics['val_f1']}")
    else:
        scorer.load()

    retriever = PolicyRetriever()
    agent = FraudInvestigationAgent(store, graph, scorer, retriever)

    print("[4/4] Investigating 3 representative transactions:\n")
    patterns = ["clean", "device_ring", "seller_chargeback"]
    for pat in patterns:
        sample = next(r for r in records if r["fraud_pattern"] == pat)
        report = agent.investigate(sample["txn_id"])
        print(f"--- Pattern: {pat.upper()} ({sample['txn_id']}) ---")
        print(json.dumps(report.model_dump(), indent=2))
        print()


if __name__ == "__main__":
    main()
