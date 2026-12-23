"""PyTorch MLP risk scorer trained on combined SQL + NetworkX graph features.

Acts as a fast (<2ms) pre-triage & scoring signal alongside the LangGraph agent so
obvious low-risk cases don't waste expensive frontier LLM tokens.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURE_NAMES = [
    "log_amount",
    "amount_to_avg_ratio",
    "txns_last_1h",
    "spend_24h_ratio",
    "geo_mismatch",
    "account_age_days_norm",
    "prior_chargebacks",
    "seller_tenure_norm",
    "seller_chargeback_rate",
    "seller_payout_spike",
    "shared_device_count",
    "linked_known_fraud_count",
    "graph_risk_score",
]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "fraud_risk_net.pt"


class FraudRiskNet(nn.Module):
    def __init__(self, input_dim: int = len(FEATURE_NAMES)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def extract_feature_vector(txn_ctx: Dict[str, Any], graph_ctx: Dict[str, Any]) -> np.ndarray:
    amount = float(txn_ctx.get("amount", 0.0))
    avg_amt = max(1.0, float(txn_ctx.get("avg_txn_amount", 100.0)))
    return np.array(
        [
            np.log1p(max(0.0, amount)),
            min(20.0, amount / avg_amt),
            float(txn_ctx.get("txns_last_1h", 1)),
            float(txn_ctx.get("spend_24h_ratio", 1.0)),
            float(txn_ctx.get("geo_mismatch", 0)),
            min(1.0, float(txn_ctx.get("account_age_days", 100)) / 365.0),
            float(txn_ctx.get("prior_chargebacks", 0)),
            min(1.0, float(txn_ctx.get("seller_tenure_days", 100)) / 365.0),
            float(txn_ctx.get("chargeback_rate", 0.0)) * 100.0,
            float(txn_ctx.get("payout_spike_ratio", 1.0)),
            float(len(graph_ctx.get("shared_device_accounts", []))),
            float(len(graph_ctx.get("linked_known_fraud_accounts", []))),
            float(graph_ctx.get("graph_risk_score", 0.0)),
        ],
        dtype=np.float32,
    )


class RiskScorerService:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.model = FraudRiskNet(len(FEATURE_NAMES))
        self.mean = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.std = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        self.is_loaded = False

    def train(
        self,
        records: List[Dict[str, Any]],
        graph_engine: Any,
        epochs: int = 35,
        lr: float = 0.01,
        seed: int = 42,
    ) -> Dict[str, float]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        X_list, y_list = [], []
        for r in records:
            g = graph_engine.analyze_entity_risk(r["account_id"], r["device_id"], r["card_hash"])
            X_list.append(extract_feature_vector(r, g))
            y_list.append(int(r["is_fraud"]))

        X = np.vstack(X_list)
        y = np.array(y_list, dtype=np.float32)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )

        self.mean = X_train.mean(axis=0)
        self.std = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))

        X_train_n = torch.tensor((X_train - self.mean) / self.std, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.float32)
        X_val_n = torch.tensor((X_val - self.mean) / self.std, dtype=torch.float32)

        pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(1.0, y_train.sum())])
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

        self.model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = self.model(X_train_n)
            loss = criterion(logits, y_train_t)
            loss.backward()
            optimizer.step()

        self.model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(self.model(X_val_n)).numpy()
        val_preds = (val_probs >= 0.5).astype(int)

        metrics = {
            "val_roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
            "val_f1": round(float(f1_score(y_val, val_preds)), 4),
            "val_precision": round(float(precision_score(y_val, val_preds)), 4),
            "val_recall": round(float(recall_score(y_val, val_preds)), 4),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
        }

        self.save()
        self.is_loaded = True
        return metrics

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "mean": self.mean.tolist(),
                "std": self.std.tolist(),
                "feature_names": FEATURE_NAMES,
            },
            self.model_path,
        )

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Trained PyTorch weights not found at {self.model_path}.")
        payload = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(payload["state_dict"])
        self.mean = np.array(payload["mean"], dtype=np.float32)
        self.std = np.array(payload["std"], dtype=np.float32)
        self.model.eval()
        self.is_loaded = True

    def score_transaction(self, txn_ctx: Dict[str, Any], graph_ctx: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        if not self.is_loaded:
            self.load()
        vec = extract_feature_vector(txn_ctx, graph_ctx)
        norm = (vec - self.mean) / self.std
        self.model.eval()
        with torch.no_grad():
            prob = float(torch.sigmoid(self.model(torch.tensor(norm).unsqueeze(0))).item())
        top_signals = {
            "graph_risk_score": round(float(graph_ctx.get("graph_risk_score", 0.0)), 3),
            "spend_24h_ratio": round(float(txn_ctx.get("spend_24h_ratio", 1.0)), 2),
            "txns_last_1h": float(txn_ctx.get("txns_last_1h", 1)),
            "seller_chargeback_rate_pct": round(float(txn_ctx.get("chargeback_rate", 0.0)) * 100.0, 2),
        }
        return round(prob, 4), top_signals


if __name__ == "__main__":
    from src.data.generate_dataset import DEFAULT_DB_PATH
    from src.db.sql_store import ReadOnlySQLStore
    from src.graph.risk_graph import PaymentRiskGraph

    store = ReadOnlySQLStore(DEFAULT_DB_PATH)
    records = store.get_all_transactions_for_modeling()
    graph = PaymentRiskGraph()
    graph.build_from_records(records)

    scorer = RiskScorerService()
    metrics = scorer.train(records, graph)
    print("PyTorch FraudRiskNet training complete:")
    print(json.dumps(metrics, indent=2))
