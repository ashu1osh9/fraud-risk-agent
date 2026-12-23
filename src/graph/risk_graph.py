"""Heterogeneous payment graph engine for multi-hop fraud ring detection."""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Set

import networkx as nx


class PaymentRiskGraph:
    """Builds a NetworkX entity graph connecting accounts, devices, cards, IPs, and sellers."""

    def __init__(self) -> None:
        self.graph = nx.Graph()
        self.known_fraud_accounts: Set[str] = set()

    def build_from_records(self, records: List[Dict[str, Any]]) -> None:
        self.graph.clear()
        self.known_fraud_accounts.clear()

        for r in records:
            acc = f"ACC::{r['account_id']}"
            dev = f"DEV::{r['device_id']}"
            card = f"CARD::{r['card_hash']}"
            ip = f"IP::{r['ip_address']}"
            sel = f"SEL::{r['seller_id']}"

            is_known = bool(r.get("is_known_fraud", 0))
            if is_known:
                self.known_fraud_accounts.add(acc)

            self.graph.add_node(acc, node_type="account", raw_id=r["account_id"], is_known_fraud=is_known)
            self.graph.add_node(dev, node_type="device", raw_id=r["device_id"])
            self.graph.add_node(card, node_type="card", raw_id=r["card_hash"])
            self.graph.add_node(ip, node_type="ip", raw_id=r["ip_address"])
            self.graph.add_node(
                sel,
                node_type="seller",
                raw_id=r["seller_id"],
                chargeback_rate=float(r.get("chargeback_rate", 0.0)),
            )

            # Weight=1 for direct infrastructure ownership (strong collusion signal)
            self.graph.add_edge(acc, dev, relation="USES_DEVICE", weight=1.0)
            self.graph.add_edge(acc, card, relation="USES_CARD", weight=1.0)
            self.graph.add_edge(acc, ip, relation="USES_IP", weight=1.5)
            # Higher weight for buyer-seller edges so shared merchants don't create false rings
            self.graph.add_edge(acc, sel, relation="TRANSACTS_WITH", weight=3.0)

    def analyze_entity_risk(
        self,
        account_id: str,
        device_id: str,
        card_hash: str,
        max_hops: int = 2,
    ) -> Dict[str, Any]:
        """Runs 2-hop neighborhood inspection and shortest-path distance to known fraud nodes."""
        acc_node = f"ACC::{account_id}"
        dev_node = f"DEV::{device_id}"
        card_node = f"CARD::{card_hash}"

        if acc_node not in self.graph:
            return {
                "account_id": account_id,
                "shared_device_accounts": [],
                "shared_card_accounts": [],
                "ring_size_2hop": 0,
                "linked_known_fraud_accounts": [],
                "min_hops_to_known_fraud": None,
                "collusion_ring_detected": False,
                "graph_risk_score": 0.0,
            }

        shared_device_accounts = sorted(
            self.graph.nodes[n]["raw_id"]
            for n in (self.graph.neighbors(dev_node) if dev_node in self.graph else [])
            if self.graph.nodes[n].get("node_type") == "account" and n != acc_node
        )

        shared_card_accounts = sorted(
            self.graph.nodes[n]["raw_id"]
            for n in (self.graph.neighbors(card_node) if card_node in self.graph else [])
            if self.graph.nodes[n].get("node_type") == "account" and n != acc_node
        )

        # BFS restricted to infrastructure edges (device/card/ip) up to max_hops
        visited = {acc_node: 0}
        queue = deque([acc_node])
        ring_accounts: Set[str] = set()
        linked_fraud: Set[str] = set()
        min_hops_fraud: int | None = None

        while queue:
            curr = queue.popleft()
            depth = visited[curr]
            if depth >= max_hops:
                continue

            for nbr, edge_data in self.graph[curr].items():
                if edge_data.get("relation") == "TRANSACTS_WITH":
                    continue
                if nbr not in visited:
                    next_depth = depth + 1
                    visited[nbr] = next_depth
                    queue.append(nbr)
                    if self.graph.nodes[nbr].get("node_type") == "account" and nbr != acc_node:
                        ring_accounts.add(self.graph.nodes[nbr]["raw_id"])
                        if nbr in self.known_fraud_accounts:
                            linked_fraud.add(self.graph.nodes[nbr]["raw_id"])
                            if min_hops_fraud is None or next_depth < min_hops_fraud:
                                min_hops_fraud = next_depth

        if acc_node in self.known_fraud_accounts:
            linked_fraud.add(account_id)
            min_hops_fraud = 0

        ring_size = len(ring_accounts) + 1
        collusion_detected = (len(shared_device_accounts) >= 2 or len(shared_card_accounts) >= 2) and (
            len(linked_fraud) >= 1
        )

        # Bounded deterministic graph risk score in [0, 1]
        score = 0.0
        if len(shared_device_accounts) >= 2:
            score += 0.45
        elif len(shared_device_accounts) == 1:
            score += 0.15
        if len(shared_card_accounts) >= 1:
            score += 0.25
        if linked_fraud:
            score += 0.35
        score = round(min(1.0, score), 4)

        return {
            "account_id": account_id,
            "device_id": device_id,
            "shared_device_accounts": shared_device_accounts[:10],
            "shared_card_accounts": shared_card_accounts[:10],
            "ring_size_2hop": ring_size,
            "linked_known_fraud_accounts": sorted(linked_fraud)[:10],
            "min_hops_to_known_fraud": min_hops_fraud,
            "collusion_ring_detected": collusion_detected,
            "graph_risk_score": score,
        }

    def get_account_subgraph(self, account_id: str) -> Dict[str, Any]:
        """Returns nodes and edges around an account for API visualization."""
        acc_node = f"ACC::{account_id}"
        if acc_node not in self.graph:
            return {"nodes": [], "edges": []}

        sub_nodes = {acc_node}
        for n1 in self.graph.neighbors(acc_node):
            sub_nodes.add(n1)
            if self.graph.nodes[n1].get("node_type") in {"device", "card"}:
                for n2 in list(self.graph.neighbors(n1))[:8]:
                    sub_nodes.add(n2)

        sub = self.graph.subgraph(sub_nodes)
        return {
            "nodes": [{"id": n, **sub.nodes[n]} for n in sub.nodes],
            "edges": [{"source": u, "target": v, **d} for u, v, d in sub.edges(data=True)],
        }
