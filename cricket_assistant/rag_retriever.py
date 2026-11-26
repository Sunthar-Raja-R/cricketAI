"""Semantic vector retrieval for the IPL knowledge base."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from cricket_assistant.data_store import load_cached_vectors, save_cached_vectors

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
            if source in {"deliveries", "api_deliveries"} and {"match_id", "innings", "over"}.issubset(frame.columns):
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
        if over and document.source in {"deliveries", "api_deliveries"}:
            if str(document.row.get("over", "")) != str(int(over) - 1):
                return False
        return True

    @staticmethod
    def _player_group(query: str) -> str | None:
        batting = bool(re.search(r"\b(batters?|batsmen|batsman|batting)\b", query, re.I))
        bowling = bool(re.search(r"\b(bowlers?|bowling)\b", query, re.I))
        all_players = bool(re.search(r"\b(players?|squad|roster|team members)\b", query, re.I))
        if batting and bowling:
            return "all"
        if batting:
            return "batters"
        if bowling:
            return "bowlers"
        return "all" if all_players else None

    def _team_name(self, query: str) -> str | None:
        aliases = {
            "Chennai Super Kings": ("CSK", "Chennai"),
            "Delhi Capitals": ("DC", "Delhi"),
            "Gujarat Titans": ("GT", "Gujarat"),
            "Kolkata Knight Riders": ("KKR", "Kolkata"),
            "Lucknow Super Giants": ("LSG", "Lucknow"),
            "Mumbai Indians": ("MI", "Mumbai"),
            "Punjab Kings": ("PBKS", "Kings XI Punjab", "KXIP", "Punjab"),
            "Rajasthan Royals": ("RR", "Rajasthan"),
            "Royal Challengers Bengaluru": ("RCB", "Royal Challengers Bangalore", "Bengaluru", "Bangalore"),
            "Sunrisers Hyderabad": ("SRH", "Hyderabad"),
        }
        known_teams = {
            str(document.row.get("team", ""))
            for document in self.documents
            if document.source in {"batters", "bowlers", "api_roster"} and document.row.get("team")
        }
        for team in sorted(known_teams, key=len, reverse=True):
            if re.search(rf"(?<![\w]){re.escape(team)}(?![\w])", query, re.I):
                return team
            if any(re.search(rf"\b{re.escape(alias)}\b", query, re.I) for alias in aliases.get(team, ())):
                return team
        return None

    def _team_names(self, query: str) -> list[str]:
        """Return every distinct known team explicitly named in a query."""
        aliases = {
            "Chennai Super Kings": ("CSK", "Chennai"),
            "Delhi Capitals": ("DC", "Delhi"),
            "Gujarat Titans": ("GT", "Gujarat"),
            "Kolkata Knight Riders": ("KKR", "Kolkata"),
            "Lucknow Super Giants": ("LSG", "Lucknow"),
            "Mumbai Indians": ("MI", "Mumbai"),
            "Punjab Kings": ("PBKS", "Kings XI Punjab", "KXIP", "Punjab"),
            "Rajasthan Royals": ("RR", "Rajasthan"),
            "Royal Challengers Bengaluru": ("RCB", "Royal Challengers Bangalore", "Bengaluru", "Bangalore"),
            "Sunrisers Hyderabad": ("SRH", "Hyderabad"),
        }
        found: list[str] = []
        for team in sorted({str(d.row.get("team", "")) for d in self.documents if d.row.get("team")}, key=len, reverse=True):
            names = (team, *aliases.get(team, ()))
            if any(re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", query, re.I) for name in names):
                if team not in found:
                    found.append(team)
        return found

    def _roster_team(self, query: str) -> str | None:
        """Compatibility helper for callers that need a complete player list."""
        return self._team_name(query) if self._player_group(query) == "all" else None

    def _player_name(self, query: str) -> str | None:
        """Find an exact player label in the database for focused stat queries."""
        candidates = {
            str(document.row.get(column, "")).strip()
            for document in self.documents
            if document.source in {"batters", "bowlers", "fielding", "fielding_stats", "match_batting", "match_bowling", "api_roster"}
            for column in ("player", "bowler", "batter")
            if document.row.get(column)
        }
        return next((name for name in sorted(candidates, key=len, reverse=True) if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", query, re.I)), None)

    @staticmethod
    def _playoff_stage(query: str) -> str | None:
        stages = ("Semifinal 1", "Eliminator", "Semifinal 2", "Final")
        return next((stage for stage in stages if re.search(rf"\b{re.escape(stage)}\b", query, re.I)), None)

    def _cached_vectors(self, client: object, model: str) -> np.ndarray:
        fingerprint = self.fingerprint
        cached = load_cached_vectors(model, fingerprint)
        if cached is not None and len(cached) == len(self.documents):
            return cached

        vectors: list[list[float]] = []
        for start in range(0, len(self.documents), 64):
            batch = [document.text for document in self.documents[start:start + 64]]
            response = client.models.embed_content(model=model, contents=batch)
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch):
                raise RuntimeError("Gemini returned an incomplete embedding batch.")
            vectors.extend(embedding.values or [] for embedding in embeddings)
        matrix = np.asarray(vectors, dtype=np.float32)
        save_cached_vectors(model, fingerprint, matrix)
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
        team_name = self._team_name(query)
        team_names = self._team_names(query)
        player_group = self._player_group(query)
        roster_team = team_name if player_group == "all" else None
        player_name = self._player_name(query)
        playoff_stage = self._playoff_stage(query)
        if len(team_names) >= 2 and re.search(r"\b(vs?\.?|versus|against|between|match(?:es)?|played)\b", query, re.I):
            match_ids = {
                str(d.row.get("match_id", "")) for d in self.documents
                if d.source == "matches"
                and {str(d.row.get("team", "")).casefold(), str(d.row.get("opponent", "")).casefold()}
                    == {name.casefold() for name in team_names[:2]}
            }
            related_sources = {"matches", "innings", "match_batting", "match_bowling", "api_match_info"}
            candidate_indexes = {
                i for i, d in enumerate(self.documents)
                if d.source in related_sources and str(d.row.get("match_id", "")) in match_ids
            }
        elif player_name:
            candidate_indexes = {
                index for index, document in enumerate(self.documents)
                if document.source in {"batters", "bowlers", "fielding", "fielding_stats", "match_batting", "match_bowling", "api_roster"}
                and any(str(document.row.get(column, "")).casefold() == player_name.casefold() for column in ("player", "bowler", "batter"))
            }
        elif team_name and player_group in {"all", "batters", "bowlers"}:
            source_by_group = {
                "all": {"batters", "bowlers", "api_roster"},
                "batters": {"batters"},
                "bowlers": {"bowlers"},
            }
            candidate_indexes = {
                index for index, document in enumerate(self.documents)
                if document.source in source_by_group[player_group]
                and str(document.row.get("team", "")).casefold() == team_name.casefold()
            }
        elif team_name:
            recent_matches = [
                document for document in self.documents
                if document.source == "matches"
                and team_name.casefold() in {
                    str(document.row.get("team", "")).casefold(),
                    str(document.row.get("opponent", "")).casefold(),
                }
            ]
            recent_matches.sort(key=lambda document: str(document.row.get("date", "")), reverse=True)
            recent_match_ids = {str(document.row.get("match_id", "")) for document in recent_matches[:5]}
            candidate_indexes = {
                index for index, document in enumerate(self.documents)
                if (document.source == "team_stats" and str(document.row.get("team", "")).casefold() == team_name.casefold())
                or (document.source in {"batters", "bowlers", "api_roster"} and str(document.row.get("team", "")).casefold() == team_name.casefold())
                or (document.source == "matches" and str(document.row.get("match_id", "")) in recent_match_ids)
                or (document.source == "innings" and str(document.row.get("match_id", "")) in recent_match_ids)
            }
        elif playoff_stage:
            match_ids = {
                str(document.row.get("match_id", ""))
                for document in self.documents
                if document.source == "matches"
                and str(document.row.get("stage", "")).casefold() == playoff_stage.casefold()
            }
            related_sources = {"matches", "innings", "match_batting", "match_bowling", "api_match_info"}
            candidate_indexes = {
                index for index, document in enumerate(self.documents)
                if document.source in related_sources
                and (document.source == "matches" and str(document.row.get("stage", "")).casefold() == playoff_stage.casefold()
                     or str(document.row.get("match_id", "")) in match_ids)
            }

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
                if team_name or player_name or playoff_stage:
                    scored.append((1.0, document))
                    continue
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
            limit = (len(candidate_indexes) if (team_name or player_name or playoff_stage)
                     else delivery_limit if document.source == "deliveries" else per_source)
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
