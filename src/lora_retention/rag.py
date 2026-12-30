"""RAG reference: retrieve stored fact statements and put them into the prompt.

Fairness rule: RAG stores exactly what the adapters are trained on. For every
fact the index text is the statement plus the training paraphrases; the text
placed into the prompt is the statement. Evaluation asks with a held-out
paraphrase in both conditions.

Two retrievers share one interface:

* ``TfidfRetriever``: pure Python, offline, used in tests and quick checks.
  Lexical matching misses paraphrases with different words, so it
  underestimates RAG.
* ``DenseRetriever``: sentence embeddings (needs sentence-transformers).
  Use it for the reported RAG numbers.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class TfidfRetriever:
    def __init__(self) -> None:
        self.payloads: list[str] = []
        self._index_texts: list[str] = []
        self._tfs: list[Counter] = []
        self._df: Counter = Counter()

    def add(self, index_texts: list[str], payloads: list[str] | None = None) -> None:
        payloads = payloads if payloads is not None else index_texts
        for text, payload in zip(index_texts, payloads, strict=True):
            tf = Counter(tokenize(text))
            self._index_texts.append(text)
            self.payloads.append(payload)
            self._tfs.append(tf)
            self._df.update(tf.keys())

    def _idf(self, term: str) -> float:
        return math.log((1 + len(self._tfs)) / (1 + self._df.get(term, 0))) + 1.0

    def _vector(self, tf: Counter) -> dict[str, float]:
        vec = {t: c * self._idf(t) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def retrieve(self, query: str, k: int = 3) -> list[str]:
        q = self._vector(Counter(tokenize(query)))
        scored = []
        for i, tf in enumerate(self._tfs):
            d = self._vector(tf)
            scored.append((sum(w * d.get(t, 0.0) for t, w in q.items()), i))
        scored.sort(reverse=True)
        return [self.payloads[i] for _, i in scored[:k]]

    def storage_bytes(self) -> int:
        """Stored index texts and payloads plus one float32 per (document, term) entry."""
        text = sum(len(t.encode("utf-8")) for t in self._index_texts)
        text += sum(len(p.encode("utf-8")) for p in self.payloads)
        return text + sum(len(tf) for tf in self._tfs) * 4


class DenseRetriever:
    def __init__(self, model_name: str, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.payloads: list[str] = []
        self._index_texts: list[str] = []
        self._embeddings = None

    def add(self, index_texts: list[str], payloads: list[str] | None = None) -> None:
        import torch

        payloads = payloads if payloads is not None else index_texts
        emb = self.model.encode(index_texts, convert_to_tensor=True, normalize_embeddings=True)
        self._embeddings = emb if self._embeddings is None else torch.cat([self._embeddings, emb])
        self._index_texts.extend(index_texts)
        self.payloads.extend(payloads)

    def retrieve(self, query: str, k: int = 3) -> list[str]:
        q = self.model.encode([query], convert_to_tensor=True, normalize_embeddings=True)
        scores = (self._embeddings @ q.T).squeeze(1)
        top = scores.topk(min(k, len(self.payloads))).indices.tolist()
        return [self.payloads[i] for i in top]

    def storage_bytes(self) -> int:
        text = sum(len(t.encode("utf-8")) for t in self._index_texts)
        text += sum(len(p.encode("utf-8")) for p in self.payloads)
        vectors = 0 if self._embeddings is None else self._embeddings.numel() * 4  # stored as float32
        return text + vectors


def make_retriever(kind: str, embedding_model: str, device: str | None = None):
    if kind == "tfidf":
        return TfidfRetriever()
    if kind == "dense":
        return DenseRetriever(embedding_model, device)
    raise ValueError(f"Unknown retriever '{kind}'")


def index_text(statement: str, questions: list[str] | tuple[str, ...]) -> str:
    return " ".join([statement, *questions])


def build_rag_prompt(question_prompt: str, passages: list[str]) -> str:
    context = "\n".join(f"- {p}" for p in passages)
    return f"Facts:\n{context}\n\n{question_prompt}"
