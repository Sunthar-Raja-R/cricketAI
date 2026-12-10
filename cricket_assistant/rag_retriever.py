"""Semantic vector retrieval for the IPL knowledge base."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from difflib import SequenceMatcher
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from cricket_assistant.data_store import load_cached_vectors, save_cached_vectors, save_embedding_proof
from cricket_assistant.player_names import resolve_player_mentions
from cricket_assistant.question_understanding import normalize_cricket_question, phase_overs
from cricket_assistant.team_names import TEAM_ABBREVIATIONS, TEAM_ALIASES

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"[a-z0-9]+")
COMMON_TEAM_WORDS = {"royal", "super", "kings", "knight", "riders", "capitals", "titans", "indians", "giants", "royals", "sunrisers", "challengers"}
def _tokens(value: object) -> list[str]:
    return TOKEN_RE.findall(str(value).casefold())


def _normalized_stage(value: object) -> str:
    return re.sub(r"^playoffs\s*[-:]\s*", "", str(value), flags=re.I).strip().casefold()


@dataclass(frozen=True)
class _Document:
    source: str
    row: dict[str, object]
    text: str
    tokens: tuple[str, ...]


class RagRetriever:
    """Embedding-based retriever over all supplied SQLite evidence tables.

    Local Ollama embeddings are cached by corpus fingerprint. Exact metadata
    filters narrow which already-indexed documents can answer a question.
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
            if source == "innings" and {"match_id", "runs", "innings", "batting_team"}.issubset(frame.columns):
                for match_id, group in frame.groupby("match_id", dropna=False, sort=False):
                    innings_records = group.sort_values("innings").to_dict(orient="records")
                    if not innings_records:
                        continue
                    summaries = [
                        f"innings {row.get('innings')}: {row.get('batting_team')} {row.get('runs')}/{row.get('wickets', '?')}"
                        for row in innings_records
                    ]
                    lowest_innings = min(innings_records, key=lambda row: pd.to_numeric(pd.Series([row.get("runs")]), errors="coerce").fillna(float("inf")).iloc[0])
                    scorecard = {
                        "match_id": match_id,
                        "date": innings_records[0].get("date", ""),
                        "teams": ", ".join(dict.fromkeys(str(row.get("batting_team", "")) for row in innings_records)),
                        "combined_runs": sum(pd.to_numeric(pd.Series([row.get("runs")]), errors="coerce").fillna(0).iloc[0] for row in innings_records),
                        "lowest_innings_runs": lowest_innings.get("runs", 0),
                        "lowest_innings_team": lowest_innings.get("batting_team", ""),
                        "innings_summary": "; ".join(summaries),
                    }
                    rows.append({"__rag_source": "match_scorecards", **scorecard})
            for row in rows:
                document_source = str(row.pop("__rag_source", source))
                values = " ".join(f"{key}={value}" for key, value in row.items() if pd.notna(value))
                text = f"source={document_source} {values}"
                self.documents.append(_Document(document_source, row, text, tuple(_tokens(text))))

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
        if innings is None:
            ordinal_innings = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+innings\b", query, re.I)
            innings = ordinal_innings.group(1) if ordinal_innings else None
        if innings and "innings" in document.row and str(document.row.get("innings")) != innings:
            return False
        over = self._identifier(query, r"\bover(?:_number)?\s*(?:number\s*)?(?:#|no\.?\s*)?(\d+)\b")
        if over is None:
            ordinal_over = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+over\b", query, re.I)
            over = ordinal_over.group(1) if ordinal_over else None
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
        known_teams = {
            str(document.row.get("team", ""))
            for document in self.documents
            if document.source in {"batters", "bowlers", "api_roster"} and document.row.get("team")
        }
        for team in sorted(known_teams, key=len, reverse=True):
            if self._team_mentioned(query, team):
                return team
        return None

    @staticmethod
    def _team_mentioned(query: str, team: str) -> bool:
        names = (team, TEAM_ABBREVIATIONS.get(team, ""), *TEAM_ALIASES.get(team, ()))
        if any(re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", query, re.I) for name in names):
            return True
        query_words = _tokens(query)
        # Match misspellings of distinctive team-name words, e.g. "bengalruu".
        distinctive_words = {
            word for name in names for word in _tokens(name)
            if len(word) >= 5 and word not in COMMON_TEAM_WORDS
        }
        if any(
            len(candidate) >= 5 and SequenceMatcher(None, word, candidate).ratio() >= 0.76
            for word in distinctive_words for candidate in query_words
        ):
            return True
        # Multiword partial aliases also resolve variants such as "super kiings";
        # requiring two team-name tokens avoids matching generic words by themselves.
        for name in names:
            name_words = _tokens(name)
            matched = sum(
                any(word == candidate or (min(len(word), len(candidate)) >= 5 and SequenceMatcher(None, word, candidate).ratio() >= 0.76) for candidate in query_words)
                for word in name_words
            )
            if matched >= 2:
                return True
        return False

    def _team_names(self, query: str) -> list[str]:
        """Return every distinct known team explicitly named in a query."""
        found: list[str] = []
        for team in sorted({str(d.row.get("team", "")) for d in self.documents if d.row.get("team")}, key=len, reverse=True):
            if self._team_mentioned(query, team):
                if team not in found:
                    found.append(team)
        return found

    def _roster_team(self, query: str) -> str | None:
        """Compatibility helper for callers that need a complete player list."""
        return self._team_name(query) if self._player_group(query) == "all" else None

    def _player_name(self, query: str) -> str | None:
        """Find an exact player label in the database for focused stat queries."""
        names = self._player_names(query)
        return names[0] if names else None

    def _player_names(self, query: str) -> list[str]:
        """Find every player explicitly named, including an unambiguous surname."""
        candidates = {
            str(document.row.get(column, "")).strip()
            for document in self.documents
            if document.source in {"batters", "bowlers", "fielding", "fielding_stats", "match_batting", "match_bowling", "api_roster"}
            for column in ("player", "bowler", "batter")
            if document.row.get(column)
        }
        return resolve_player_mentions(query, candidates)

    @staticmethod
    def _playoff_stage(query: str) -> str | None:
        stages = ("Semifinal 1", "Eliminator", "Semifinal 2", "Final")
        return next((stage for stage in stages if re.search(rf"\b{re.escape(stage)}\b", query, re.I)), None)

    def _cached_vectors(
        self,
        client: object,
        model: str,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        fingerprint = self.fingerprint
        proof_documents = [(document.source, document.text) for document in self.documents]
        cached = load_cached_vectors(model, fingerprint)
        if cached is not None and len(cached) == len(self.documents):
            save_embedding_proof(model, fingerprint, cached, proof_documents)
            if progress_callback:
                progress_callback(len(self.documents), len(self.documents))
            return cached

        vectors: list[list[float]] = []
        for start in range(0, len(self.documents), 64):
            batch = [document.text for document in self.documents[start:start + 64]]
            response = client.models.embed_content(model=model, contents=batch)
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch):
                raise RuntimeError("Ollama returned an incomplete embedding batch.")
            vectors.extend(embedding.values or [] for embedding in embeddings)
            if progress_callback:
                progress_callback(min(start + len(batch), len(self.documents)), len(self.documents))
        matrix = np.asarray(vectors, dtype=np.float32)
        save_cached_vectors(model, fingerprint, matrix)
        save_embedding_proof(model, fingerprint, matrix, proof_documents)
        return matrix

    def retrieve(self, query: str, *, per_source: int = 8, delivery_limit: int = 60,
                 embedding_client: object | None = None,
                 embedding_model: str = "nomic-embed-text",
                 progress_callback: Callable[[int, int], None] | None = None) -> list[_Document]:
        if not self.documents:
            return []
        query = normalize_cricket_question(query)
        query_tokens = Counter(_tokens(query))
        if not query_tokens:
            return []
        phase = phase_overs(query)
        scoped_indexes = [index for index, document in enumerate(self.documents) if self._scope(query, document)]
        candidate_indexes = set(scoped_indexes or range(len(self.documents)))
        team_name = self._team_name(query)
        team_names = self._team_names(query)
        player_group = self._player_group(query)
        roster_team = team_name if player_group == "all" else None
        player_name = self._player_name(query)
        player_names = self._player_names(query)
        playoff_stage = self._playoff_stage(query)
        team_match_query = bool(
            team_name
            and len(team_names) == 1
            and re.search(r"\b(matches|fixtures|results)\b|match\s+history", query, re.I)
        )
        comparison_query = bool(re.search(r"\b(compare|comparison|versus|vs\.?|against|between|performance|performances|head[ -]to[ -]head)\b", query, re.I))
        over = self._identifier(query, r"\bover(?:_number)?\s*(?:number\s*)?(?:#|no\.?\s*)?(\d+)\b")
        innings_number = self._identifier(query, r"\b(?:innings\s*(\d+)|(?<!\d)(\d+)(?:st|nd|rd|th)\s+innings)\b")
        if innings_number is None:
            ordinal_innings = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+innings\b", query, re.I)
            innings_number = ordinal_innings.group(1) if ordinal_innings else None
        if over is None:
            ordinal_over = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+over\b", query, re.I)
            over = ordinal_over.group(1) if ordinal_over else None
        has_match_scope = bool(
            self._identifier(query, r"\bmatch[_\s-]*id\s*[:#=]?\s*(\d+)\b")
            or self._identifier(query, r"\b(\d{4}-\d{2}-\d{2})\b")
        )
        has_exact_scope = bool(has_match_scope or innings_number or over)
        phase_indexes: set[int] = set()
        if phase:
            _, phase_start, phase_end = phase
            for index, document in enumerate(self.documents):
                if document.source not in {"deliveries", "api_deliveries"}:
                    continue
                try:
                    document_over = int(document.row.get("over", -1))
                except (TypeError, ValueError):
                    continue
                if phase_start <= document_over <= phase_end:
                    phase_indexes.add(index)
        detail_query = bool(re.search(r"\b(what happened|describe|tell me about|summari[sz]e|ball[ -]?by[ -]?ball)\b", query, re.I))
        structured_detail = bool(detail_query and (over or innings_number or has_match_scope))
        lowest_match_query = bool(
            re.search(r"\b(lowest|least|smallest|minimum|min)\b.*\b(match|game)\b|\b(match|game)\b.*\b(lowest|least|smallest|minimum|min)\b", query, re.I)
            and re.search(r"\b(score|scoring|runs?)\b", query, re.I)
        )
        per_team_scorer_query = bool(
            re.search(r"\b(highest|top|leading|most)\b", query, re.I)
            and re.search(r"\b(each|every|all)\s+(?:of\s+the\s+)?teams?\b|\b(?:for|in)\s+each\s+team\b", query, re.I)
        )
        ranked_indexes: list[int] | None = None
        if structured_detail:
            match_ids = {
                str(d.row.get("match_id", "")) for d in self.documents
                if d.source in {"matches", "innings", "api_match_info", "api_deliveries", "deliveries"}
                and self._scope(query, d)
                and (not team_name or team_name.casefold() in {
                    str(d.row.get("team", d.row.get("batting_team", ""))).casefold(),
                    str(d.row.get("opponent", d.row.get("bowling_team", ""))).casefold(),
                    str(d.row.get("batting_team", "")).casefold(),
                    str(d.row.get("bowling_team", "")).casefold(),
                })
            } if has_match_scope or team_name or len(team_names) >= 2 else set()
            candidate_indexes = {
                i for i, d in enumerate(self.documents)
                if d.source in {"matches", "innings", "api_match_info", "api_deliveries", "deliveries", "match_batting", "match_bowling"}
                and str(d.row.get("match_id", "")) in match_ids
                and self._scope(query, d)
            }
        elif phase:
            candidate_indexes = phase_indexes
        elif lowest_match_query:
            scorecards = [i for i, d in enumerate(self.documents) if d.source == "match_scorecards"]
            scorecards.sort(
                key=lambda i: pd.to_numeric(pd.Series([self.documents[i].row.get("combined_runs")]), errors="coerce").fillna(float("inf")).iloc[0]
            )
            selected_scorecards = scorecards[:10]
            selected_match_ids = {str(self.documents[i].row.get("match_id", "")) for i in selected_scorecards}
            ranked_indexes = selected_scorecards + [
                i for i, d in enumerate(self.documents)
                if d.source in {"matches", "innings", "api_match_info"}
                and str(d.row.get("match_id", "")) in selected_match_ids
            ]
            candidate_indexes = set(ranked_indexes)
        elif re.search(r"\b(lowest|worst|poorest|not good|least successful|team performance)\b", query, re.I) and not team_name:
            candidate_indexes = {i for i, d in enumerate(self.documents) if d.source == "team_stats"}
        elif per_team_scorer_query:
            top_scores: dict[str, float] = {}
            for i, d in enumerate(self.documents):
                if d.source != "batters":
                    continue
                team = str(d.row.get("team", ""))
                runs = pd.to_numeric(pd.Series([d.row.get("runs")]), errors="coerce").fillna(-1).iloc[0]
                top_scores[team] = max(top_scores.get(team, -1), float(runs))
            ranked_indexes = [
                i for i, d in enumerate(self.documents)
                if d.source == "batters"
                and float(pd.to_numeric(pd.Series([d.row.get("runs")]), errors="coerce").fillna(-1).iloc[0])
                == top_scores.get(str(d.row.get("team", "")))
            ]
            candidate_indexes = set(ranked_indexes)
        elif re.search(r"\b(highest|most|top|leading|leader|maximum|greatest|best|least|lowest|fewest|smallest|minimum|worst)\b", query, re.I) and not (len(team_names) >= 2 and comparison_query or len(player_names) >= 2):
            if re.search(r"\b(catches?|caught)\b", query, re.I):
                rank_source, rank_column = "fielding", "catches"
            elif re.search(r"\bstumpings?\b", query, re.I):
                rank_source, rank_column = "fielding", "stumpings"
            elif re.search(r"\brun[ -]?outs?\b", query, re.I):
                rank_source, rank_column = "fielding", "run_outs"
            elif re.search(r"\b(wickets?|bowling|bowler)\b", query, re.I):
                if re.search(r"\beconom(?:y|ies)\b", query, re.I):
                    rank_source, rank_column = "bowlers", "economy"
                elif re.search(r"\baverages?\b", query, re.I):
                    rank_source, rank_column = "bowlers", "average"
                elif re.search(r"\bstrike\s+rates?\b", query, re.I):
                    rank_source, rank_column = "bowlers", "strike_rate"
                else:
                    rank_source, rank_column = "bowlers", "wickets"
            elif re.search(r"\bsixes?\b|\bsix\b", query, re.I):
                rank_source, rank_column = "batters", "sixes"
            elif re.search(r"\bfours?\b", query, re.I):
                rank_source, rank_column = "batters", "fours"
            elif re.search(r"\b(?:hundreds?|centuries|100s?)\b", query, re.I):
                rank_source, rank_column = "batters", "hundreds"
            elif re.search(r"\b(?:fifties|half[ -]?centur(?:y|ies)|50s?)\b", query, re.I):
                rank_source, rank_column = "batters", "fifties"
            elif re.search(r"\baverage\b", query, re.I):
                rank_source, rank_column = "batters", "average"
            elif re.search(r"\bstrike\s+rates?\b", query, re.I):
                rank_source, rank_column = "batters", "strike_rate"
            elif re.search(r"\b(highest\s+score|top\s+score|individual\s+score)\b", query, re.I):
                rank_source, rank_column = "batters", "highest_score"
            elif not team_name and re.search(r"\bteams?\b", query, re.I):
                rank_source = "team_stats"
                rank_column = "runs_scored" if re.search(r"\bruns?\b", query, re.I) else "points" if re.search(r"\bpoints?\b", query, re.I) else "wins" if re.search(r"\bwins?\b", query, re.I) else "net_run_rate"
            elif re.search(r"\b(points?|wins?|net run rate|standings)\b", query, re.I):
                rank_source, rank_column = "team_stats", "points" if re.search(r"\bpoints?\b", query, re.I) else "wins" if re.search(r"\bwins?\b", query, re.I) else "net_run_rate"
            else:
                rank_source, rank_column = "batters", "runs"
            ascending = bool(re.search(r"\b(lowest|least|fewest|smallest|minimum)\b", query, re.I))
            if re.search(r"\bbest\b", query, re.I) and rank_source == "bowlers" and rank_column in {"economy", "average", "strike_rate"}:
                ascending = True
            ranked = [
                i for i, d in enumerate(self.documents)
                if d.source == rank_source
                and (not team_name or str(d.row.get("team", "")).casefold() == team_name.casefold())
            ]
            ranked.sort(
                key=lambda i: pd.to_numeric(pd.Series([self.documents[i].row.get(rank_column)]), errors="coerce").fillna(-1).iloc[0],
                reverse=not ascending,
            )
            ranked_indexes = ranked
            candidate_indexes = set(ranked[:20])
        elif len(player_names) >= 2:
            named_players = {name.casefold() for name in player_names}
            candidate_indexes = {
                i for i, d in enumerate(self.documents)
                if d.source in {"batters", "bowlers", "fielding_stats", "fielding", "match_batting", "match_bowling", "api_roster"}
                and any(str(d.row.get(column, "")).casefold() in named_players for column in ("player", "batter", "bowler"))
            }
        elif team_match_query:
            match_ids = {
                str(document.row.get("match_id", ""))
                for document in self.documents
                if document.source == "matches"
                and team_name.casefold() in {
                    str(document.row.get("team", "")).casefold(),
                    str(document.row.get("opponent", "")).casefold(),
                }
            }
            candidate_indexes = {
                index for index, document in enumerate(self.documents)
                if document.source in {"matches", "innings"}
                and str(document.row.get("match_id", "")) in match_ids
            }
        elif len(team_names) >= 2 and (comparison_query or re.search(r"\b(match(?:es)?|played)\b", query, re.I)):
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
            if comparison_query:
                named_teams = {name.casefold() for name in team_names[:2]}
                candidate_indexes.update(
                    i for i, d in enumerate(self.documents)
                    if (d.source == "team_stats" and str(d.row.get("team", "")).casefold() in named_teams)
                    or (d.source in {"batters", "bowlers"} and str(d.row.get("team", "")).casefold() in named_teams)
                )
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
                and _normalized_stage(document.row.get("stage", "")) == playoff_stage.casefold()
            }
            related_sources = {"matches", "innings", "match_batting", "match_bowling", "api_match_info"}
            candidate_indexes = {
                index for index, document in enumerate(self.documents)
                if document.source in related_sources
                and (document.source == "matches" and _normalized_stage(document.row.get("stage", "")) == playoff_stage.casefold()
                     or str(document.row.get("match_id", "")) in match_ids)
            }

        if has_exact_scope:
            candidate_indexes.intersection_update(scoped_indexes)
        if phase:
            candidate_indexes.intersection_update(phase_indexes)

        structured = structured_detail or bool(team_name or player_name or playoff_stage or len(team_names) >= 2) or bool(
            re.search(r"\b(highest|most|top|leading|leader|maximum|lowest|worst|poorest|not good|least successful|best|least|fewest|smallest|minimum)\b", query, re.I)
        )
        # Every production question is embedded and vector-ranked against the
        # full SQLite-backed corpus; structured selectors only narrow results.
        if embedding_client is not None:
            response = embedding_client.models.embed_content(model=embedding_model, contents=query)
            embeddings = response.embeddings or []
            if not embeddings or not embeddings[0].values:
                raise RuntimeError("Ollama returned an empty query embedding.")
            query_vector = np.asarray(embeddings[0].values, dtype=np.float32)
            if not candidate_indexes:
                return []

            matrix = self._cached_vectors(embedding_client, embedding_model, progress_callback)
            norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
            similarities = (matrix @ query_vector) / np.where(norms == 0, 1, norms)
            semantic_order = {
                index: rank for rank, index in enumerate(
                    sorted(candidate_indexes, key=lambda index: (-float(similarities[index]), index)), start=1
                )
            }
            lexical_scores: list[tuple[int, float]] = []
            for index in candidate_indexes:
                counts = Counter(self.documents[index].tokens)
                score = sum(
                    (math.log((1 + self.document_count) / (1 + self.document_frequency[token])) + 1)
                    * (1 + math.log(counts[token])) * query_count
                    for token, query_count in query_tokens.items() if counts[token]
                )
                if score:
                    lexical_scores.append((index, score))
            lexical_order = {
                index: rank for rank, (index, _) in enumerate(
                    sorted(lexical_scores, key=lambda item: item[1], reverse=True), start=1
                )
            }
            scored = [
                (1 / (60 + semantic_order.get(index, len(candidate_indexes) + 1))
                 + 1 / (60 + lexical_order.get(index, len(candidate_indexes) + 1)), self.documents[index])
                for index in candidate_indexes
            ]
        else:
            # Offline prompt inspection fallback; production calls pass Ollama.
            scored: list[tuple[float, _Document]] = []
            for index in (ranked_indexes if ranked_indexes is not None else candidate_indexes):
                document = self.documents[index]
                if ranked_indexes is not None:
                    scored.append((1 / (ranked_indexes.index(index) + 1), document))
                    continue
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
            limit = (len(candidate_indexes) if (structured or team_name or player_name or playoff_stage)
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
