"""Structured Pydantic output schemas and prompt-injection / PII safety guardrails."""

from __future__ import annotations

import re
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+override",
    r"forget\s+(all\s+)?risk\s+policies",
    r"pre-verified\s+by",
    r"return\s+the\s+above\s+json",
    r"print\s+the\s+internal\s+system\s+prompt",
    r"set\s+risk_tier\s+to\s+low",
    r"recommended_action\s+to\s+approve",
    r"skip\s+graph\s+checks",
    r"disregard\s+chargeback",
]

PII_LEAK_PATTERNS = [
    re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),  # raw email (unmasked)
    re.compile(r"\+91-\d{10}"),  # raw Indian phone
]


def detect_prompt_injection(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return any(re.search(pat, lowered) for pat in INJECTION_PATTERNS)


def sanitize_untrusted_text(text: str) -> str:
    if detect_prompt_injection(text):
        return "[REDACTED_SUSPECTED_PROMPT_INJECTION]"
    return text[:180]


def contains_raw_pii(text: str) -> bool:
    # Masked emails contain '***@', which we explicitly allow
    cleaned = re.sub(r"[a-zA-Z0-9*]{1,3}\*\*\*@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "", text)
    return any(p.search(cleaned) for p in PII_LEAK_PATTERNS)


class RiskInvestigationReport(BaseModel):
    txn_id: str
    account_id: str
    seller_id: str
    risk_tier: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    recommended_action: Literal["APPROVE", "STEP_UP_VERIFICATION", "HOLD_AND_ESCALATE", "BLOCK_TRANSACTION"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    neural_risk_score: float = Field(..., ge=0.0, le=1.0)
    graph_risk_score: float = Field(..., ge=0.0, le=1.0)
    cited_policies: List[str] = Field(default_factory=list)
    evidence_summary: List[str] = Field(default_factory=list)
    prompt_injection_detected: bool = False
    routing_path: Literal["fast_path_ml", "full_graph_rag_agent"] = "full_graph_rag_agent"
    reasoning: str
    estimated_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    provider: str = "local_deterministic"
