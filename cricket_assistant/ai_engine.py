from __future__ import annotations

import os
import re

import pandas as pd

from cricket_assistant.rag_retriever import RagRetriever


class GeminiStageError(RuntimeError):
    """Preserve the failing Gemini stage and API status for the UI."""

    def __init__(self, stage: str, cause: Exception) -> None:
        self.stage = stage
        self.cause = cause
        self.status = getattr(cause, "status", "")
        self.code = getattr(cause, "code", "")
        super().__init__(f"{stage} failed: {cause}")


def _recent_turns(history: pd.DataFrame | None) -> str:
    if history is None or history.empty:
        return "No previous conversation."
    return "\n".join(
        f"User: {row.question}\nAssistant: {str(row.answer)[:700]}"
        for row in history.tail(6).itertuples(index=False)
    )


def _api_evidence_tables(tables: dict[str, pd.DataFrame] | None) -> dict[str, pd.DataFrame]:
    if not tables:
        return {}
    evidence: dict[str, pd.DataFrame] = {}
    matches = tables.get("match_info", pd.DataFrame())
    if not matches.empty:
        evidence["api_match_info"] = matches.rename(columns={"start_date": "date"})

    appearances = tables.get("match_players", pd.DataFrame())
    if not appearances.empty and {"person_name", "team"}.issubset(appearances.columns):
        keys = [column for column in ("person_name", "team") if column in appearances.columns]
        aggregations: dict[str, tuple[str, str]] = {"matches_played": ("match_id", "nunique")}
        if "role" in appearances.columns:
            aggregations["roles"] = ("role", lambda values: ", ".join(sorted({str(value) for value in values.dropna() if str(value).strip()})))
        roster = appearances.groupby(keys, as_index=False, dropna=True).agg(**aggregations)
        evidence["api_roster"] = roster.rename(columns={"person_name": "player"})

    deliveries = tables.get("deliveries", pd.DataFrame())
    if not deliveries.empty:
        rename = {
            "start_date": "date", "over_no": "over", "delivery_in_over": "ball", "ball": "source_ball",
            "striker": "batter", "runs_off_bat": "batter_runs",
            "wicket_type": "wicket_kind", "player_dismissed": "player_out",
        }
        normalized = deliveries.rename(columns=rename).copy()
        for column in ("extras", "wides", "noballs", "byes", "legbyes", "penalty", "batter_runs"):
            if column not in normalized:
                normalized[column] = 0
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce").fillna(0)
        normalized["total_runs"] = normalized["batter_runs"] + normalized["extras"]
        normalized["is_four"] = normalized["batter_runs"].eq(4) & ~normalized.get("non_boundary", pd.Series(False, index=normalized.index)).fillna(False).astype(bool)
        normalized["is_six"] = normalized["batter_runs"].eq(6) & ~normalized.get("non_boundary", pd.Series(False, index=normalized.index)).fillna(False).astype(bool)
        for source, target in (("other_wicket_type", "wicket_kind"), ("other_player_dismissed", "player_out")):
            if source in normalized:
                present = normalized[source].fillna("").astype(str).str.strip().ne("")
                left = normalized.loc[present, target].fillna("").astype(str)
                right = normalized.loc[present, source].fillna("").astype(str)
                combined = (left + ";" + right).str.strip(";")
                normalized.loc[present, target] = combined
        fielder_columns = [column for column in ("fielder_1", "fielder_2", "fielder_3") if column in normalized]
        normalized["fielders"] = normalized[fielder_columns].fillna("").astype(str).agg(";".join, axis=1).str.strip(";") if fielder_columns else ""
        evidence["api_deliveries"] = normalized
    return evidence


def _context_prompt(
    question: str,
    matches: pd.DataFrame,
    batters: pd.DataFrame,
    bowlers: pd.DataFrame,
    history: pd.DataFrame | None,
    innings: pd.DataFrame | None,
    deliveries: pd.DataFrame | None,
    fielding: pd.DataFrame | None,
    teams: pd.DataFrame | None,
    match_batting: pd.DataFrame | None,
    match_bowling: pd.DataFrame | None,
    metadata: pd.DataFrame | None,
    embedding_client: object,
    embedding_model: str,
    api_tables: dict[str, pd.DataFrame] | None = None,
) -> str:
    sources = {
        "matches": matches,
        "innings": innings,
        "deliveries": deliveries,
        "batters": batters,
        "bowlers": bowlers,
        "fielding": fielding,
        "team_stats": teams,
        "match_batting": match_batting,
        "match_bowling": match_bowling,
        "dataset_metadata": metadata,
    }
    sources.update(_api_evidence_tables(api_tables))
    retriever = RagRetriever(sources)
    explicit_scope = bool(
        retriever._team_names(question)
        or retriever._player_names(question)
        or retriever._playoff_stage(question)
        or re.search(r"\b\d{4}-\d{2}-\d{2}\b|\bmatch[_\s-]*id\s*[:#=]?\s*\d+\b", question, re.I)
    )
    self_contained_question = explicit_scope or bool(re.search(
        r"\b(highest|top|leading|most|lowest|least|smallest|minimum|maximum|wins?|losses?|standings|scoring match|each team)\b",
        question,
        re.I,
    ))
    # History resolves short follow-ups, but should not override a new scoped question.
    recent = "No previous conversation." if self_contained_question else _recent_turns(history)
    reference = question if self_contained_question else f"{recent}\n{question}"
    detailed_delivery_query = bool(re.search(r"\b(over|innings?|ball[ -]?by[ -]?ball)\b", question, re.I))
    evidence = retriever.context(
        reference,
        per_source=6,
        delivery_limit=60 if detailed_delivery_query else 15,
        embedding_client=embedding_client,
        embedding_model=embedding_model,
    )
    return f"""You are Boundary, an IPL 2026 cricket analyst using retrieval-augmented generation.
Answer from the retrieved database evidence below. Use recent conversation only to resolve follow-up references, never as factual evidence. Do not use model memory or invent missing facts. If evidence is insufficient, say what is missing plainly.

Interpret team player lists as IPL 2026 participants, including both batting records and bowling records. Use the matching participant rows in the evidence and list all returned names when asked for all players. Do not describe participants as the official contracted squad unless the evidence says so.

Use exact values and cite dates, teams, innings, or match IDs when present. Distinguish individual batter runs from team totals and bowler wickets from other dismissals. For season wins and losses, use team_stats. For lowest-scoring matches, compare combined innings runs unless asked for one innings or team, and include the date and scores. For rankings, state the metric and scope; for comparisons, compare like measures over the same scope. If a question asks about a match between teams, use only their shared match records. For suggestions about how a team could improve, separate evidence from conditional advice and do not promise an outcome. The database is historical IPL 2026 data, not a live feed; pitch, toss, injury, and current availability information may be absent.

RECENT CONVERSATION:
{recent}

RETRIEVED DATABASE EVIDENCE:
{evidence}

CURRENT QUESTION:
{question}
"""


def answer_question(
    question: str,
    matches: pd.DataFrame,
    batters: pd.DataFrame,
    bowlers: pd.DataFrame | None = None,
    history: pd.DataFrame | None = None,
    *,
    innings: pd.DataFrame | None = None,
    deliveries: pd.DataFrame | None = None,
    fielding: pd.DataFrame | None = None,
    teams: pd.DataFrame | None = None,
    match_batting: pd.DataFrame | None = None,
    match_bowling: pd.DataFrame | None = None,
    metadata: pd.DataFrame | None = None,
    api_tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[str, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Gemini is not configured. Add GEMINI_API_KEY to .env or Streamlit secrets to ask the analyst.")

    from google import genai
    from google.genai import types

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    timeout_ms = max(1_000, min(int(os.getenv("GEMINI_TIMEOUT_MS", "15000")), 120_000))
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(
                attempts=4,
                initial_delay=1.0,
                max_delay=4.0,
                http_status_codes=[429, 500, 502, 503, 504],
            ),
        ),
    )
    try:
        prompt = _context_prompt(
            question, matches, batters, bowlers if bowlers is not None else pd.DataFrame(), history,
            innings, deliveries, fielding, teams, match_batting, match_bowling, metadata,
            embedding_client=client,
            embedding_model=embedding_model,
            api_tables=api_tables,
        )
    except Exception as error:
        raise GeminiStageError("Vector embedding and retrieval", error) from error
    try:
        response = client.models.generate_content(model=model, contents=prompt)
    except Exception as error:
        raise GeminiStageError("Answer generation", error) from error
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response. Please retry.")
    return text, f"Gemini · IPL 2026 · {model}"
