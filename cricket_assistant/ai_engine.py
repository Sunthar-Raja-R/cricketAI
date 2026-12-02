from __future__ import annotations

import os
import re

import pandas as pd

from cricket_assistant.rag_retriever import RagRetriever
from cricket_assistant.team_names import TEAM_ABBREVIATIONS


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
    player_group = retriever._player_group(question)
    team_name = retriever._team_name(question)
    matchup_teams = retriever._team_names(question)
    is_matchup_query = len(matchup_teams) >= 2 and bool(re.search(r"\b(vs?\.?|versus|against|between|match(?:es)?|played|compare|comparison|performance|performances|head[ -]to[ -]head)\b", question, re.I))
    is_team_player_query = bool(team_name and player_group in {"all", "batters", "bowlers"})
    is_roster_query = bool(player_group == "all" and team_name)
    is_direct_stat_question = bool(re.search(
        r"\b(highest|top|leading|most|lowest|least|smallest|minimum|maximum|wins?|losses?|standings|scoring match|each team)\b",
        question,
        re.I,
    ))
    # Old assistant answers can incorrectly claim that roster data is missing.
    # Do not let that stale claim compete with the current database evidence.
    recent = "No previous conversation." if is_roster_query or is_direct_stat_question else _recent_turns(history)
    explicit_player = retriever._player_name(question)
    explicit_stage = retriever._playoff_stage(question)
    # Prior turns resolve vague follow-ups only. When the current message names
    # a player or asks for a team roster, they cannot override its exact filters.
    if is_team_player_query or team_name or is_matchup_query or explicit_player or explicit_stage or is_direct_stat_question:
        recent = "No previous conversation."
    reference = question if is_team_player_query or team_name or is_matchup_query or explicit_player or explicit_stage or is_direct_stat_question else f"{recent}\n{question}"
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b|\bmatch[_\s-]*id\s*[:#=]?\s*\d+\b", question, re.I):
        reference = question
    is_ball_by_ball = bool(re.search(r"ball[ -]?by[ -]?ball", question, re.I))
    is_exact_player_query = retriever._player_name(reference) is not None
    is_exact_stage_query = retriever._playoff_stage(reference) is not None
    is_exact_team_query = retriever._team_name(reference) is not None
    structured_query = bool(
        is_exact_team_query or is_matchup_query or is_exact_player_query or is_exact_stage_query
        or re.search(r"\b(highest|most|top|leading|leader|maximum|lowest|worst|poorest|not good|least successful)\b", reference, re.I)
        or re.search(r"\b(over|innings?|match[_\s-]*id|\d{4}-\d{2}-\d{2})\b", reference, re.I)
    )
    try:
        evidence = retriever.context(
            reference,
            per_source=6,
            delivery_limit=60 if is_ball_by_ball or re.search(r"\bover\b", reference, re.I) else 15,
            # Structured selectors avoid an unnecessary embedding API request;
            # Gemini still writes the final answer from these database records.
            embedding_client=None if structured_query else embedding_client,
            embedding_model=embedding_model,
        )
    except Exception as error:
        # Embedding quota may be exhausted separately from generation quota. Keep
        # the retrieval path available with lexical ranking, then still ask Gemini.
        embedding_error = str(error).casefold()
        error_status = str(getattr(error, "status", "")).upper()
        error_code = str(getattr(error, "code", "")).upper()
        service_failure = (
            error_status in {"429", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED"}
            or error_code in {"429", "RESOURCE_EXHAUSTED", "500", "502", "503", "504"}
            or any(marker in embedding_error for marker in ("quota", "resource_exhausted", "429", "503", "504", "timed out", "timeout", "connection"))
        )
        if not service_failure:
            raise
        evidence = retriever.context(reference, per_source=6, delivery_limit=60, embedding_client=None)
    roster_team = retriever._roster_team(reference) if is_roster_query else None
    roster_rows = []
    if roster_team:
        roster_rows = [
            document for document in retriever.retrieve(reference)
            if document.source == "api_roster"
            and str(document.row.get("team", "")).casefold() == roster_team.casefold()
        ]
    roster_evidence = "\n".join(document.text for document in roster_rows)
    roster_names = sorted({str(document.row.get("player", "")).strip() for document in roster_rows if str(document.row.get("player", "")).strip()})
    roster_name_evidence = ", ".join(roster_names)
    team_code_guide = "; ".join(
        f"{code} = {team}" for team, code in TEAM_ABBREVIATIONS.items()
    )
    roster_instruction = (
        "For a team player question, interpret it as players with recorded appearances in IPL 2026. "
        "The word players includes batting records from the batters table and bowling records from the bowlers table. "
        "The database participant list below is authoritative. List every name in it, do not ask for clarification, "
        "and do not claim player records are missing. This is the season participant list, not a claim about the official contracted squad."
        if roster_team and roster_evidence else
        "For a roster question, answer only if the retrieved evidence contains player rows; state the data source does not contain them if none are retrieved."
        if is_roster_query else
        f"For a {player_group[:-1] if player_group in {'batters', 'bowlers'} else 'player'} query about {team_name}, use only matching rows for that team from the corresponding database table. Present the requested statistics clearly; do not ask for clarification when matching rows are present."
        if is_team_player_query else
        f"This is a head-to-head question about {matchup_teams[0]} and {matchup_teams[1]}. Use the exact matching shared match IDs in the match, innings, batting, and bowling evidence; summarize dates, venues, results, and innings when available. If no shared match IDs were retrieved, say so plainly. Do not substitute either team's unrelated matches." if is_matchup_query else ""
    )
    return f"""You are Boundary, an IPL 2026 cricket analyst using retrieval-augmented generation.
Answer only from the retrieved database evidence below. Use recent conversation solely to resolve follow-up references, never as factual evidence. Never answer from model memory or invent missing facts. If evidence does not support an answer, say so and ask one concise clarification when it would help.

Interpret a request for players to include both batters and bowlers. Use batting records from the batters table and bowling records from the bowlers table; a player need not have batting statistics to be included in a team's player list.

Recognize these IPL team abbreviations in questions and resolve them to the full canonical team names used in the database: {team_code_guide}. Treat an abbreviation such as CSK or RCB as an exact team reference, including in comparisons and follow-up questions.

Use exact values from evidence. Cite the match date, teams, innings, or match_id when available. The team_stats table contains season wins and losses; use those fields when asked for a team's record and do not claim they are missing if they appear in evidence. Distinguish batter runs from team runs, batter balls faced from legal balls, and bowler-credited wickets from other dismissals. When asked for the highest scorer in each team, use the supplied per-team top-scoring batter rows and report each team. When asked for the lowest-scoring match, define the comparison as combined runs across its innings unless the question specifically asks for an innings or team total; report both innings scores and match date. For other leaderboards, identify the metric and season or match scope. For player or team comparisons, compare like measures over the same scope and state dates or sample sizes when available. For questions asking which team performed worst, state the evidence and criterion (such as fewest wins, points, or lowest net run rate) instead of making an unsupported broad claim. For strategic suggestions, separate measured evidence from conditional judgment, note that pitch, toss, injuries, and live form are not supplied, and never promise a result. The source data is historical Cricsheet season data, not a live feed.
{roster_instruction}

RECENT CONVERSATION:
{recent}

RETRIEVED DATABASE EVIDENCE:
{evidence}

COMPLETE TEAM PARTICIPANT EVIDENCE:
{roster_evidence or '(not applicable)'}

AUTHORITATIVE UNIQUE PLAYER NAMES FOR THE REQUESTED TEAM:
{roster_name_evidence or '(no matching participation rows)'}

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
    prompt = _context_prompt(
        question, matches, batters, bowlers if bowlers is not None else pd.DataFrame(), history,
        innings, deliveries, fielding, teams, match_batting, match_bowling, metadata,
        embedding_client=client,
        embedding_model=embedding_model,
        api_tables=api_tables,
    )
    response = client.models.generate_content(model=model, contents=prompt)
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response. Please retry.")
    return text, f"Gemini · IPL 2026 · {model}"
