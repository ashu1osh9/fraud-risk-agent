"""Policy RAG retriever supporting Hugging Face sentence-transformers with TF-IDF fallback."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "data" / "policies" / "risk_policies.md"


@dataclass
class PolicyChunk:
    policy_id: str
    title: str
    content: str
    score: float = 0.0


class PolicyRetriever:
    """Retrieves relevant risk policies via Hugging Face embeddings or hybrid word/char TF-IDF."""

    def __init__(
        self,
        policy_path: Path | str = DEFAULT_POLICY_PATH,
        use_hf_embeddings: Optional[bool] = None,
        hf_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.policy_path = Path(policy_path)
        self.chunks = self._load_chunks()
        self.backend = "tfidf"
        self._hf_model = None
        self._chunk_embeddings: Optional[np.ndarray] = None

        want_hf = (
            use_hf_embeddings
            if use_hf_embeddings is not None
            else os.getenv("USE_HF_EMBEDDINGS", "false").lower() == "true"
        )

        if want_hf:
            try:
                from sentence_transformers import SentenceTransformer

                self._hf_model = SentenceTransformer(hf_model_name)
                texts = [f"{c.policy_id} {c.title}\n{c.content}" for c in self.chunks]
                self._chunk_embeddings = self._hf_model.encode(texts, normalize_embeddings=True)
                self.backend = f"huggingface:{hf_model_name}"
            except Exception:
                self.backend = "tfidf"

        # Always initialize fast TF-IDF index as primary offline engine or fallback
        corpus = [f"{c.policy_id} {c.title} {c.content}" for c in self.chunks]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

    def _load_chunks(self) -> List[PolicyChunk]:
        text = self.policy_path.read_text(encoding="utf-8")
        sections = re.split(r"(?=^## POL-\d+:)", text, flags=re.MULTILINE)
        chunks: List[PolicyChunk] = []
        for sec in sections:
            sec = sec.strip()
            if not sec.startswith("## POL-"):
                continue
            header, _, body = sec.partition("\n")
            match = re.match(r"## (POL-\d+):\s*(.+)", header)
            if match:
                chunks.append(
                    PolicyChunk(
                        policy_id=match.group(1),
                        title=match.group(2).strip(),
                        content=body.strip(),
                    )
                )
        return chunks

    def retrieve(self, query: str, top_k: int = 3) -> List[PolicyChunk]:
        if self._hf_model is not None and self._chunk_embeddings is not None:
            q_emb = self._hf_model.encode([query], normalize_embeddings=True)
            scores = (self._chunk_embeddings @ q_emb.T).squeeze(-1)
        else:
            q_vec = self._vectorizer.transform([query])
            scores = cosine_similarity(q_vec, self._tfidf_matrix).squeeze(0)

        ranked_idx = np.argsort(scores)[::-1][:top_k]
        results: List[PolicyChunk] = []
        for idx in ranked_idx:
            c = self.chunks[int(idx)]
            results.append(
                PolicyChunk(
                    policy_id=c.policy_id,
                    title=c.title,
                    content=c.content,
                    score=round(float(scores[int(idx)]), 4),
                )
            )
        return results
