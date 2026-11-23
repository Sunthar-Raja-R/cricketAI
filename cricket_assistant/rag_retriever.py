"""Semantic vector retrieval for the IPL knowledge base."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(value: object) -> list[str]:
    return TOKEN_RE.findall(str(value).casefold())


@dataclass(frozen=True)
class _Document:
    source: str
    row: dict[str, object]
    text: str
    tokens: tuple[str, ...]


class RagRetriever:
    """Embedding-based retriever over all supplied CSV tables.

    Gemini embeddings are cached by corpus fingerprint. Exact metadata filters
    are applied before cosine-similarity ranking for precise cricket queries.
    """

    def __init__(self, tables: dict[str, pd.DataFrame | None]) -> None:
        self.documents: list[_Document] = []
        for source, frame in tables.items():
            if frame is None or frame.empty:
                continue
            rows: list[dict[str, object]]
            if source == "deliveries" and {"match_id", "innings", "over"}.issubset(frame.columns):
                rows = []
                grouped = frame.groupby(
                    ["match_id", "date", "innings", "batting_team", "bowling_team", "over"],
                    dropna=False,
                    sort=False,
                )
                for key, group in grouped:
                    match_id, date, innings, batting_team, bowling_team, over = key
                    delivery_text = "; ".join(
                        " ".join(f"{column}={value}" for column, value in row.items() if pd.notna(value))
                        for row in group.to_dict(orient="records")
                    )
                    rows.append({
                        "match_id": match_id, "date": date, "innings": innings,
                        "batting_team": batting_team, "bowling_team": bowling_team,
                        "over": over, "deliveries": delivery_text,
                    })
            else:
                rows = frame.to_dict(orient="records")
            for row in rows:
                values = " ".join(f"{key}={value}" for key, value in row.items() if pd.notna(value))
                text = f"source={source} {values}"
                self.documents.append(_Document(source, row, text, tuple(_tokens(text))))

        self.document_frequency: Counter[str] = Counter()
        for document in self.documents:
            self.document_frequency.update(set(document.tokens))
        self.document_count = len(self.documents)

    @property
    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for document in self.documents:
            digest.update(document.text.encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _identifier(query: str, pattern: str) -> str | None:
        match = re.search(pattern, query, re.IGNORECASE)
        return match.group(1) if match else None

    def _scope(self, query: str, document: _Document) -> bool:
        match_id = self._identifier(query, r"\bmatch[_\s-]*id\s*[:#=]?\s*(\d+)\b")
        if match_id and str(document.row.get("match_id", "")) != match_id:
            return False
        date = self._identifier(query, r"\b(\d{4}-\d{2}-\d{2})\b")
        if date and str(document.row.get("date", ""))[:10] != date:
            return False
        innings = self._identifier(query, r"\binnings\s*(\d+)\b")
        if innings and "innings" in document.row and str(document.row.get("innings")) != innings:
            return False
        over = self._identifier(query, r"\bover(?:_number)?\s*(?:number\s*)?(?:#|no\.?\s*)?(\d+)\b")
        if over and document.source == "deliveries":
            if str(document.row.get("over", "")) != str(int(over) - 1):
                return False
        return True

    def _cached_vectors(self, client: object, model: str) -> np.ndarray:
        cache_dir = Path(".rag_cache")
        cache_dir.mkdir(exist_ok=True)
        safe_model = re.sub(r"[^a-zA-Z0-9_.-]", "_", model)
        cache_path = cache_dir / f"{safe_model}.npz"
        fingerprint = self.fingerprint
        if cache_path.exists():
            try:
                cached = np.load(cache_path, allow_pickle=False)
                if str(cached["fingerprint"]) == fingerprint and len(cached["vectors"]) == len(self.documents):
                    return cached["vectors"].astype(np.float32)
            except (OSError, ValueError, KeyError):
                pass

        vectors: list[list[float]] = []
        for start in range(0, len(self.documents), 64):
            batch = [document.text for document in self.documents[start:start + 64]]
            response = client.models.embed_content(model=model, contents=batch)
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch):
                raise RuntimeError("Gemini returned an incomplete embedding batch.")
            vectors.extend(embedding.values or [] for embedding in embeddings)
        matrix = np.asarray(vectors, dtype=np.float32)
        np.savez_compressed(cache_path, fingerprint=fingerprint, vectors=matrix)
        return matrix

    def retrieve(self, query: str, *, per_source: int = 8, delivery_limit: int = 60,
                 embedding_client: object | None = None,
                 embedding_model: str = "gemini-embedding-001") -> list[_Document]:
        if not self.documents:
            return []
        query_tokens = Counter(_tokens(query))
        if not query_tokens:
            return []
        scoped_indexes = [index for index, document in enumerate(self.documents) if self._scope(query, document)]
        candidate_indexes = set(scoped_indexes or range(len(self.documents)))

        if embedding_client is not None:
            response = embedding_client.models.embed_content(model=embedding_model, contents=query)
            embeddings = response.embeddings or []
            if not embeddings or not embeddings[0].values:
                raise RuntimeError("Gemini returned an empty query embedding.")
            query_vector = np.asarray(embeddings[0].values, dtype=np.float32)
            matrix = self._cached_vectors(embedding_client, embedding_model)
            norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
            similarities = (matrix @ query_vector) / np.where(norms == 0, 1, norms)
            scored = [(float(similarities[index]), self.documents[index]) for index in candidate_indexes]
        else:
            # Offline prompt inspection fallback; production calls pass Gemini.
            scored: list[tuple[float, _Document]] = []
            for index in candidate_indexes:
                document = self.documents[index]
                counts = Counter(document.tokens)
                score = 0.0
                for token, query_count in query_tokens.items():
                    if token in counts:
                        idf = math.log((1 + self.document_count) / (1 + self.document_frequency[token])) + 1
                        score += idf * (1 + math.log(counts[token])) * query_count
                if score:
                    scored.append((score, document))

        scored.sort(key=lambda item: item[0], reverse=True)
        source_counts: defaultdict[str, int] = defaultdict(int)
        results: list[_Document] = []
        for _, document in scored:
            limit = delivery_limit if document.source == "deliveries" else per_source
            if source_counts[document.source] >= limit:
                continue
            source_counts[document.source] += 1
            results.append(document)
        return results

    def context(self, query: str, **kwargs: object) -> str:
        documents = self.retrieve(query, **kwargs)
        if not documents:
            return "(no retrieved records)"
        grouped: defaultdict[str, list[str]] = defaultdict(list)
        for document in documents:
            grouped[document.source].append(document.text)
        return "\n\n".join(f"[{source}]\n" + "\n".join(rows) for source, rows in grouped.items())
