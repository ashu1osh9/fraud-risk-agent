"""FastAPI service exposing the Graph-RAG Fraud & Seller Risk Investigation Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.agent.workflow import FraudInvestigationAgent
from src.data.generate_dataset import DEFAULT_DB_PATH, generate_database
from src.db.sql_store import ReadOnlySQLStore
from src.graph.risk_graph import PaymentRiskGraph
from src.models.risk_scorer import DEFAULT_MODEL_PATH, RiskScorerService
from src.rag.policy_retriever import PolicyRetriever

app = FastAPI(
    title="Fraud Risk Agent API",
    version="1.0.0",
    description="Tool-calling Graph-RAG + PyTorch agent for financial fraud and seller risk investigation.",
)

_AGENT: FraudInvestigationAgent | None = None
_GRAPH: PaymentRiskGraph | None = None


def _bootstrap() -> None:
    global _AGENT, _GRAPH
    if not DEFAULT_DB_PATH.exists():
        generate_database(DEFAULT_DB_PATH)
    store = ReadOnlySQLStore(DEFAULT_DB_PATH)
    records = store.get_all_transactions_for_modeling()
    graph = PaymentRiskGraph()
    graph.build_from_records(records)
    scorer = RiskScorerService(DEFAULT_MODEL_PATH)
    if not DEFAULT_MODEL_PATH.exists():
        scorer.train(records, graph)
    else:
        scorer.load()
    retriever = PolicyRetriever()
    _GRAPH = graph
    _AGENT = FraudInvestigationAgent(store, graph, scorer, retriever)


class InvestigateRequest(BaseModel):
    txn_id: str


@app.on_event("startup")
def on_startup() -> None:
    _bootstrap()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "fraud-risk-agent"}


@app.post("/investigate")
def investigate_transaction(req: InvestigateRequest) -> Dict[str, Any]:
    if _AGENT is None:
        _bootstrap()
    try:
        report = _AGENT.investigate(req.txn_id)
        return report.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/accounts/{account_id}/graph")
def get_account_graph(account_id: str) -> Dict[str, Any]:
    if _GRAPH is None:
        _bootstrap()
    return _GRAPH.get_account_subgraph(account_id)


@app.get("/metrics/eval")
def get_latest_eval_metrics() -> Dict[str, Any]:
    results_path = Path(__file__).resolve().parents[2] / "evals" / "results.json"
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="Run python -m evals.run_eval first.")
    return json.loads(results_path.read_text(encoding="utf-8"))
