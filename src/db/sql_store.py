"""Read-only SQL data access layer with strict query validation and PII masking."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


def mask_email(email: str) -> str:
    if "@" not in email:
        return "***"
    local, domain = email.split("@", 1)
    prefix = local[:2] if len(local) >= 2 else "*"
    return f"{prefix}***@{domain}"


def mask_phone(phone: str) -> str:
    digits = re.sub(r"[^0-9]", "", phone)
    if len(digits) < 4:
        return "***"
    return f"***-***-{digits[-4:]}"


class ReadOnlySQLStore:
    """Enforces read-only SQLite access and masks PII before returning rows to the agent."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {self.db_path}. Run generate_dataset.py first.")

    def _connect_readonly(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def execute_readonly_query(self, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
        cleaned = sql.strip()
        if not cleaned.lower().startswith("select"):
            raise PermissionError("Only SELECT queries are permitted in ReadOnlySQLStore.")
        if ";" in cleaned.rstrip(";"):
            raise PermissionError("Multi-statement SQL queries are blocked.")
        if FORBIDDEN_SQL_PATTERN.search(cleaned):
            raise PermissionError("Write/DDL SQL keywords are strictly prohibited.")

        with self._connect_readonly() as conn:
            rows = conn.execute(cleaned, params).fetchall()
            return [dict(r) for r in rows]

    def get_transaction_context(self, txn_id: str) -> Optional[Dict[str, Any]]:
        rows = self.execute_readonly_query(
            """
            SELECT
                t.txn_id, t.account_id, t.seller_id, t.amount, t.currency,
                t.device_id, t.ip_address, t.card_hash, t.txn_timestamp,
                t.txns_last_1h, t.spend_24h_ratio, t.geo_mismatch, t.memo,
                a.email, a.phone, a.account_age_days, a.avg_txn_amount,
                a.prior_chargebacks, a.is_known_fraud, a.country,
                s.merchant_name, s.category, s.tenure_days AS seller_tenure_days,
                s.total_txns_30d, s.chargebacks_30d, s.chargeback_rate,
                s.payout_spike_ratio
            FROM transactions t
            JOIN accounts a ON t.account_id = a.account_id
            JOIN sellers s ON t.seller_id = s.seller_id
            WHERE t.txn_id = ?
            """,
            (txn_id,),
        )
        if not rows:
            return None

        record = rows[0]
        # Mask raw PII so it never enters LLM prompts or logs
        record["email_masked"] = mask_email(record.pop("email"))
        record["phone_masked"] = mask_phone(record.pop("phone"))

        # Add aggregated account stats via SQL
        stats = self.execute_readonly_query(
            """
            SELECT
                COUNT(*) AS total_account_txns,
                ROUND(AVG(amount), 2) AS historical_avg_amount,
                ROUND(MAX(amount), 2) AS historical_max_amount,
                COUNT(DISTINCT device_id) AS distinct_devices_used,
                COUNT(DISTINCT seller_id) AS distinct_sellers_used
            FROM transactions
            WHERE account_id = ?
            """,
            (record["account_id"],),
        )[0]
        record.update(stats)
        return record

    def get_all_transactions_for_modeling(self) -> List[Dict[str, Any]]:
        return self.execute_readonly_query(
            """
            SELECT
                t.txn_id, t.account_id, t.seller_id, t.amount,
                t.device_id, t.ip_address, t.card_hash,
                t.txns_last_1h, t.spend_24h_ratio, t.geo_mismatch,
                t.memo, t.is_fraud, t.fraud_pattern,
                a.account_age_days, a.avg_txn_amount, a.prior_chargebacks, a.is_known_fraud,
                s.tenure_days AS seller_tenure_days, s.chargebacks_30d,
                s.chargeback_rate, s.payout_spike_ratio
            FROM transactions t
            JOIN accounts a ON t.account_id = a.account_id
            JOIN sellers s ON t.seller_id = s.seller_id
            """
        )
