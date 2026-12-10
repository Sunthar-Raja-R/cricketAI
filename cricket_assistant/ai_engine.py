from __future__ import annotations

import json
import re
import time
from collections.abc import Callable

import pandas as pd

from cricket_assistant.rag_retriever import RagRetriever, _normalized_stage
from cricket_assistant.ollama_client import OllamaClient
from cricket_assistant.player_names import PLAYER_DISPLAY_NAMES, resolve_player_mentions
from cricket_assistant.sql_agent import execute_readonly_query, get_database_schema
from cricket_assistant.team_names import (
    TEAM_ABBREVIATIONS,
    TEAM_ALIASES,
    shorten_team_names,
    team_abbreviation,
)
from cricket_assistant.question_understanding import normalize_cricket_question, phase_overs


class AnalystStageError(RuntimeError):
    """Preserve the failing local retrieval or generation stage for the UI."""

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


def build_retriever(
    matches: pd.DataFrame,
    batters: pd.DataFrame,
    bowlers: pd.DataFrame,
    *,
    innings: pd.DataFrame | None = None,
    deliveries: pd.DataFrame | None = None,
    fielding: pd.DataFrame | None = None,
    teams: pd.DataFrame | None = None,
    match_batting: pd.DataFrame | None = None,
    match_bowling: pd.DataFrame | None = None,
    metadata: pd.DataFrame | None = None,
    api_tables: dict[str, pd.DataFrame] | None = None,
) -> RagRetriever:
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
    return RagRetriever(sources)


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
    progress_callback: Callable[[int, int], None] | None = None,
) -> str:
    retriever = build_retriever(
        matches, batters, bowlers, innings=innings, deliveries=deliveries,
        fielding=fielding, teams=teams, match_batting=match_batting,
        match_bowling=match_bowling, metadata=metadata, api_tables=api_tables,
    )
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
        progress_callback=progress_callback,
    )
    return f"""You are Boundary, an IPL 2026 cricket analyst using retrieval-augmented generation.
Answer from retrieved SQLite evidence and any read-only SQL results. Use recent conversation only to resolve follow-up references, never as factual evidence. Do not use model memory or invent missing facts. If evidence is insufficient, say what is missing plainly.

Interpret team player lists as IPL 2026 participants, including both batting records and bowling records. Use the matching participant rows in the evidence and list all returned names when asked for all players. Do not describe participants as the official contracted squad unless the evidence says so.

Use the correct evidence table for each statistic: `batters` contains season batting totals (runs, fours, sixes, average, strike rate); `bowlers` contains season bowling totals (overs, wickets, economy); `fielding` contains catches, stumpings, and run-outs; `matches` and `innings` contain match outcomes and innings totals; `match_batting` and `match_bowling` contain individual match scorecards. Do not claim a statistic is absent before checking its corresponding evidence table and SQL rows.

Use exact values and cite dates, teams, innings, or match IDs when present. Distinguish individual batter runs from team totals and bowler wickets from other dismissals. For season wins and losses, use team_stats. For lowest-scoring matches, compare combined innings runs unless asked for one innings or team, and include the date and scores. For rankings, state the metric and scope; for comparisons, compare like measures over the same scope. If a question asks about a match between teams, use only their shared match records. For suggestions about how a team could improve, separate evidence from conditional advice and do not promise an outcome. The database is historical IPL 2026 data, not a live feed; pitch, toss, injury, and current availability information may be absent.

RECENT CONVERSATION:
{recent}

RETRIEVED DATABASE EVIDENCE:
{evidence}

CURRENT QUESTION:
{question}
"""


SQL_TOOL = {
    "type": "function",
    "function": {
        "name": "query_ipl_database",
        "description": (
            "Run a read-only SQL SELECT against the IPL 2026 SQLite tables for exact statistics, "
            "rankings, comparisons, match scores, complete batting/bowling scorecards, and calculations. "
            "Only approved cricket tables can be read."
        ),
        "parameters": {
            "type": "object",
            "required": ["sql"],
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "One read-only SELECT query or CTE using the supplied SQLite schema.",
                }
            },
        },
    },
}


def _team_reference() -> str:
    rows = []
    for team, code in TEAM_ABBREVIATIONS.items():
        aliases = ", ".join(TEAM_ALIASES.get(team, ()))
        suffix = f" (also known as {aliases})" if aliases else ""
        rows.append(f"{code} = {team}{suffix}")
    return "\n".join(rows)


def _player_reference() -> str:
    return "\n".join(f"{label} = {display_name}" for label, display_name in PLAYER_DISPLAY_NAMES.items())


def _match_ids_from_results(results: list[str]) -> list[str]:
    identifiers: list[str] = []
    for result in results:
        try:
            payload = json.loads(result)
        except json.JSONDecodeError:
            continue
        for row in payload.get("rows", []):
            value = str(row.get("match_id", ""))
            if re.fullmatch(r"\d+", value) and value not in identifiers:
                identifiers.append(value)
    return identifiers[:5]


def _match_ids_for_follow_up(prompt: str, recent: str) -> list[str]:
    """Resolve a short match follow-up against retrieved vector evidence first."""
    evidence_ids = list(dict.fromkeys(re.findall(
        r"\bmatch_id\s*=\s*['\"]?(\d+)", prompt, re.I
    )))
    if evidence_ids:
        return evidence_ids[:5]

    # A previous answer may name the date without surfacing the database ID.
    # Resolve that date against SQLite rather than asking the small model to
    # reconstruct a key from the conversation text.
    dates = list(dict.fromkeys(re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", recent)))
    for date in dates[-3:]:
        result = execute_readonly_query(
            "SELECT match_id FROM matches "
            f"WHERE date = '{date}' ORDER BY match_id LIMIT 5"
        )
        identifiers = _match_ids_from_results([result])
        if identifiers:
            return identifiers
    return []


def _team_match_history_request(question: str, matches: pd.DataFrame) -> str | None:
    """Identify a request for one named team's season match list."""
    if not re.search(r"\b(matches|fixtures|results)\b|match\s+history", question, re.I):
        return None
    if re.search(r"\b(20\d{2}-\d{2}-\d{2}|match[_\s-]*id|between|versus|vs\.?|final|semifinal|eliminator)\b", question, re.I):
        return None
    teams = set()
    for column in ("team", "opponent"):
        if column in matches.columns:
            teams.update(str(value).strip() for value in matches[column].dropna().unique())
    mentioned = [team for team in teams if RagRetriever._team_mentioned(question, team)]
    return mentioned[0] if len(mentioned) == 1 else None


def _team_roster_request(question: str, matches: pd.DataFrame) -> str | None:
    """Identify explicit requests to list a team's recorded season participants."""
    has_player_list = bool(
        re.search(r"\b(players?|squad|roster|team members|playing xi|line[ -]?up)\b", question, re.I)
        and re.search(r"\b(list|show|name|give|all|every|who are)\b", question, re.I)
    )
    if not has_player_list:
        return None
    teams = {
        str(value).strip()
        for column in ("team", "opponent")
        if column in matches.columns
        for value in matches[column].dropna().unique()
    }
    mentioned = [team for team in teams if RagRetriever._team_mentioned(question, team)]
    return mentioned[0] if len(mentioned) == 1 else None


def _known_unavailable_data_response(question: str) -> str | None:
    text = question.casefold()
    if re.search(r"\b(pitch|moisture)\b", text):
        return (
            "Pitch measurements, including moisture, are not available in the IPL 2026 dataset; "
            "it contains match, innings, delivery, and player records, but no pitch-condition data."
        )
    if re.search(r"\bdrs\b|\bball[ -]?tracking\b", text):
        return "Ball-tracking and DRS probability data are not available in the IPL 2026 dataset."
    if re.search(r"\b(official|contracted)\b.*\b(squad|roster|players)\b", text):
        return (
            "The IPL 2026 dataset does not contain official contracted-squad lists; "
            "it can list players with recorded match contributions for a team."
        )
    return None


def _team_comparison_request(
    question: str, teams: pd.DataFrame | None
) -> list[str] | None:
    if teams is None or "team" not in teams.columns or not re.search(
        r"\b(compare|comparison|versus|vs\.?|against|between)\b", question, re.I
    ):
        return None
    known_teams = {str(value).strip() for value in teams["team"].dropna()}
    mentioned = [
        team for team in known_teams
        if RagRetriever._team_mentioned(question, team)
    ]
    return sorted(mentioned) if len(mentioned) == 2 else None


def _team_comparison_query(teams: list[str]) -> str:
    safe_teams = ", ".join("'" + team.replace("'", "''") + "'" for team in teams)
    return execute_readonly_query(
        "SELECT team,matches_played,wins,losses,ties,no_results,points,runs_scored,net_run_rate "
        f"FROM team_stats WHERE team IN ({safe_teams}) ORDER BY team"
    )


def _render_team_comparison(result: str, teams: list[str]) -> str:
    try:
        payload = json.loads(result)
    except json.JSONDecodeError as error:
        raise RuntimeError("The team comparison query returned invalid JSON.") from error
    if not isinstance(payload, dict):
        raise RuntimeError("The team comparison query returned an invalid result.")
    if payload.get("error"):
        raise RuntimeError(f"Could not retrieve team comparison records: {payload['error']}")
    rows = payload.get("rows", [])
    if len(rows) != len(teams):
        found = ", ".join(str(row.get("team", "")) for row in rows) or "none"
        return f"Could not compare all requested teams; records were found for: {found}."
    summaries = [
        (
            f"{row['team']}: {row['matches_played']} matches, {row['wins']} wins, "
            f"{row['losses']} losses, {row['ties']} ties, {row['no_results']} no-results, "
            f"{row['points']} points, {row['runs_scored']} runs scored, "
            f"net run rate {row['net_run_rate']}"
        )
        for row in rows
    ]
    return "; ".join(summaries) + "."


def _match_summary_date(question: str) -> str | None:
    if re.search(r"\b(scorecard|innings|full\s+(?:match\s+)?(?:stats|statistics))\b", question, re.I):
        return None
    if not re.search(r"\b(match|game|happened|result|score)\b", question, re.I):
        return None
    match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", normalize_cricket_question(question))
    return match.group(1) if match else None


def _playoff_stage_request(question: str, matches: pd.DataFrame) -> str | None:
    stage = RagRetriever._playoff_stage(question)
    if not stage or not re.search(
        r"\b(match|playoffs?|statistics?|stats?|scorecard|score|results?|happened)\b",
        question,
        re.I,
    ):
        return None
    available_stages = {
        _normalized_stage(value)
        for value in matches.get("stage", pd.Series(dtype=str)).dropna()
    }
    return stage if stage.casefold() in available_stages else None


def _playoff_stage_query(stage: str) -> str:
    stage_aliases = {
        stage.casefold(),
        f"playoffs - {stage}".casefold(),
        f"playoffs: {stage}".casefold(),
        f"playoffs-{stage}".casefold(),
    }
    safe_stages = ", ".join("'" + value.replace("'", "''") + "'" for value in sorted(stage_aliases))
    return execute_readonly_query(
        "SELECT m.match_id,m.date,m.stage,m.team,m.opponent,m.venue,m.result,m.player_of_match,"
        "i.innings,i.batting_team,i.runs,i.wickets,i.overs "
        "FROM matches AS m LEFT JOIN innings AS i ON i.match_id=m.match_id "
        f"WHERE lower(trim(m.stage)) IN ({safe_stages}) ORDER BY m.date,CAST(i.innings AS INTEGER)"
    )


def _render_playoff_match(result: str, stage: str) -> str:
    try:
        payload = json.loads(result)
    except json.JSONDecodeError as error:
        raise RuntimeError("The playoff match query returned invalid JSON.") from error
    if not isinstance(payload, dict):
        raise RuntimeError("The playoff match query returned an invalid result.")
    if payload.get("error"):
        raise RuntimeError(f"Could not retrieve playoff match records: {payload['error']}")
    rows = payload.get("rows", [])
    dates = sorted({str(row.get("date", "")) for row in rows if row.get("date")})
    if not dates:
        return f"No IPL 2026 playoff match was found for {stage}."
    return _render_match_summary(result, dates[0])


def _match_summary_query(date: str) -> str:
    return execute_readonly_query(
        "SELECT m.match_id,m.date,m.stage,m.team,m.opponent,m.venue,m.result,m.player_of_match,"
        "i.innings,i.batting_team,i.runs,i.wickets,i.overs "
        "FROM matches AS m LEFT JOIN innings AS i ON i.match_id=m.match_id "
        f"WHERE m.date='{date}' ORDER BY CAST(i.innings AS INTEGER)"
    )


def _render_match_summary(result: str, date: str) -> str:
    try:
        payload = json.loads(result)
    except json.JSONDecodeError as error:
        raise RuntimeError("The match summary query returned invalid JSON.") from error
    if not isinstance(payload, dict):
        raise RuntimeError("The match summary query returned an invalid result.")
    if payload.get("error"):
        raise RuntimeError(f"Could not retrieve match records: {payload['error']}")
    matches_by_id: dict[str, dict[str, object]] = {}
    for row in payload.get("rows", []):
        match_id = str(row.get("match_id", ""))
        if not match_id:
            continue
        match = matches_by_id.setdefault(match_id, {**row, "scores": []})
        if row.get("batting_team"):
            match["scores"].append(
                f"{row['batting_team']} {row.get('runs', '-')}/{row.get('wickets', '-')} "
                f"({row.get('overs', '-')} overs)"
            )
    if not matches_by_id:
        return f"No IPL 2026 match record was found for {date}."

    summaries = []
    for match in matches_by_id.values():
        teams = f"{match.get('team', 'Unknown team')} vs {match.get('opponent', 'Unknown opponent')}"
        stage = f" ({match['stage']})" if match.get("stage") else ""
        venue = f" at {match['venue']}" if match.get("venue") else ""
        result_text = f"{match['result']}." if match.get("result") else "No result is recorded."
        player = str(match.get("player_of_match") or "").strip()
        player_text = (
            f" Player of the Match: {PLAYER_DISPLAY_NAMES.get(player, player)}."
            if player else ""
        )
        scores = "; ".join(match["scores"])
        score_text = f" Innings: {scores}." if scores else ""
        summaries.append(
            f"On {date}, {teams}{stage}{venue}. {result_text}{player_text}{score_text}"
        )
    return " ".join(summaries)


def _team_season_summary_request(
    question: str, matches: pd.DataFrame, resolved_player: str | None = None
) -> str | None:
    """Route broad team overview questions to the authoritative season table."""
    if resolved_player:
        return None
    if _team_roster_request(question, matches):
        return None
    if re.search(
        r"\b(players?|batter|batsman|bowler|fielder|squad|roster|team members|"
        r"catches|stumpings|run[ -]?outs?|"
        r"innings?|over|scorecard|versus|vs\.?)\b|\b20\d{2}-\d{2}-\d{2}\b",
        question,
        re.I,
    ):
        return None
    if not re.search(
        r"\b(team|side|about|performance|form|record|stats?|statistics|season|"
        r"played|matches|fixtures|results|wins?|won|loss(?:es)?|lost|points|standing|table)\b",
        question,
        re.I,
    ):
        return None
    teams = set()
    for column in ("team", "opponent"):
        if column in matches.columns:
            teams.update(str(value).strip() for value in matches[column].dropna().unique())
    mentioned = [team for team in teams if RagRetriever._team_mentioned(question, team)]
    return mentioned[0] if len(mentioned) == 1 else None


def _team_season_summary_query(team: str) -> str:
    safe_team = team.replace("'", "''")
    return execute_readonly_query(
        "SELECT * FROM team_stats "
        f"WHERE team = '{safe_team}' COLLATE NOCASE"
    )


def _team_roster_query(team: str) -> str:
    safe_team = team.replace("'", "''")
    return execute_readonly_query(
        "SELECT player FROM ("
        "SELECT player FROM batters "
        f"WHERE team = '{safe_team}' COLLATE NOCASE "
        "UNION SELECT bowler AS player FROM bowlers "
        f"WHERE team = '{safe_team}' COLLATE NOCASE "
        "UNION SELECT player FROM fielding_stats "
        f"WHERE team = '{safe_team}' COLLATE NOCASE"
        ") WHERE trim(COALESCE(player,''))<>'' ORDER BY player COLLATE NOCASE"
    )


def _render_team_roster(result: str, team: str) -> str:
    try:
        payload = json.loads(result)
    except json.JSONDecodeError as error:
        raise RuntimeError("The team player-list query returned invalid JSON.") from error
    if not isinstance(payload, dict):
        raise RuntimeError("The team player-list query returned an invalid result.")
    if payload.get("error"):
        raise RuntimeError(f"Could not retrieve team player records: {payload['error']}")
    players = sorted(
        {
            PLAYER_DISPLAY_NAMES.get(str(row.get("player", "")).strip(), str(row.get("player", "")).strip())
            for row in payload.get("rows", [])
            if str(row.get("player", "")).strip()
        },
        key=str.casefold,
    )
    label = team_abbreviation(team)
    if not players:
        return f"No IPL 2026 batting, bowling, or fielding records were found for {label}."
    return (
        f"IPL 2026 participants with batting, bowling, or fielding records for {label}: "
        f"{', '.join(players)}. This is not a full official contracted-squad list."
    )


def _render_team_season_summary(result: str, team: str) -> str:
    """Format a broad team answer exclusively from its season aggregate row."""
    try:
        payload = json.loads(result)
        rows = payload.get("rows", [])
    except (json.JSONDecodeError, AttributeError):
        rows = []
    if not rows or payload.get("error"):
        return ""
    row = rows[0]
    label = team_abbreviation(row.get("team") or team)
    matches_played = row.get("matches_played", "unknown")
    wins = row.get("wins", "unknown")
    losses = row.get("losses", "unknown")
    ties = row.get("ties", "0")
    no_results = row.get("no_results", "0")
    points = row.get("points", "unknown")
    runs = row.get("runs_scored", "unknown")
    nrr = row.get("net_run_rate", "unknown")
    return (
        f"{label} played {matches_played} IPL 2026 matches, with {wins} wins, {losses} losses, "
        f"{ties} ties, and {no_results} no-results; they earned {points} points, scored {runs} runs, "
        f"and finished with a net run rate of {nrr}."
    )


def _team_match_history_query(team: str) -> str:
    safe_team = team.replace("'", "''")
    return execute_readonly_query(
        "SELECT m.match_id, m.date, m.stage, m.team, m.opponent, m.venue, m.result, m.player_of_match, "
        "i.innings, i.batting_team, i.runs, i.wickets, i.overs "
        "FROM matches AS m LEFT JOIN innings AS i ON i.match_id = m.match_id "
        f"WHERE m.team = '{safe_team}' OR m.opponent = '{safe_team}' "
        "ORDER BY m.date, CAST(i.innings AS INTEGER)"
    )


def _render_team_match_history(result: str, team: str) -> str:
    try:
        payload = json.loads(result)
    except json.JSONDecodeError:
        return ""
    if payload.get("error"):
        return ""
    matches_by_id: dict[str, dict] = {}
    for row in payload.get("rows", []):
        match_id = str(row.get("match_id", ""))
        if not match_id:
            continue
        match = matches_by_id.setdefault(match_id, {**row, "scores": []})
        if row.get("batting_team"):
            score = (
                f"{team_abbreviation(row['batting_team'])} "
                f"{row.get('runs', '-')}/{row.get('wickets', '-')} "
                f"({row.get('overs', '-')} ov)"
            )
            match["scores"].append(score)

    if not matches_by_id:
        return "No matching team fixtures were found in the IPL 2026 database."
    sections = [
        f"### {team_abbreviation(team)} - IPL 2026 match history",
        "",
        "| Date | Stage | Opponent | Scorecard | Result | Player of the Match | Venue |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for match in matches_by_id.values():
        opponent = match.get("opponent") if str(match.get("team", "")).casefold() == team.casefold() else match.get("team")
        cells = (
            match.get("date", "-"),
            match.get("stage", "-"),
            team_abbreviation(opponent or "-"),
            " / ".join(match["scores"]) or "-",
            shorten_team_names(match.get("result") or "-"),
            match.get("player_of_match") or "-",
            match.get("venue") or "-",
        )
        sections.append("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in cells) + " |")
    return "\n".join(sections)


def _ground_team_history_summary(answer: str, result: str, team: str) -> str:
    """Keep free-form model summaries only when they avoid unsupported outcomes."""
    try:
        rows = json.loads(result).get("rows", [])
    except (json.JSONDecodeError, AttributeError):
        rows = []
    match_count = len({str(row.get("match_id", "")) for row in rows if row.get("match_id")})
    outcome_claim = re.search(
        r"\b(wins?|won|loss(?:es)?|lost|beat|defeat(?:ed)?|against|recent results?)\b",
        answer,
        re.I,
    )
    claimed_counts = [
        int(value) for value in re.findall(r"\b\d+\b", answer)
        if value != "2026"
    ]
    if outcome_claim or any(value != match_count for value in claimed_counts):
        return (
            f"{team_abbreviation(team)} played {match_count} recorded IPL 2026 matches; "
            "the complete scores, results, venues, and Player of the Match details are below."
        )
    return answer


def _stat_leader_request(
    question: str, *team_frames: pd.DataFrame | None
) -> tuple[str, str, str, str | None, tuple[str, int, int] | None] | None:
    """Map common season-stat ranking language to its authoritative SQLite column."""
    question = normalize_cricket_question(question)
    if re.search(
        r"\b(match|scorecard|innings?|over\s*\d|final|semifinal|eliminator)\b"
        r"|\b20\d{2}-\d{2}-\d{2}\b|\bmatch[_\s-]*id\b",
        question,
        re.I,
    ):
        return None
    if not re.search(r"\b(most|highest|top|leading|leader|maximum|greatest|best|least|lowest|fewest|smallest|minimum|worst)\b", question, re.I):
        return None
    if re.search(r"\b(each|every|per)\s+team\b|\bteam by team\b", question, re.I):
        return None

    teams = {
        str(value).strip()
        for frame in team_frames
        if frame is not None and "team" in frame.columns
        for value in frame["team"].dropna().unique()
    }
    mentioned_teams = [team for team in teams if RagRetriever._team_mentioned(question, team)]
    if len(mentioned_teams) > 1:
        return None
    team = mentioned_teams[0] if mentioned_teams else None
    team_question = bool(team) or bool(re.search(r"\bteams?\b", question, re.I))
    phase = phase_overs(question)
    if phase and re.search(r"\b(dot balls?|dots?)\b", question, re.I):
        table, column = "phase_bowlers", "dots"
    elif phase and re.search(r"\b(wickets?|bowling|bowler|conceded|econom(?:y|ies))\b", question, re.I):
        metric = "economy" if re.search(r"\beconom(?:y|ies)\b", question, re.I) else "wickets" if re.search(r"\bwickets?\b", question, re.I) else "runs_conceded"
        table, column = "phase_bowlers", metric
    elif phase and re.search(r"\b(runs?|scored|batter|batsman|boundar(?:y|ies)|sixes?|fours?)\b", question, re.I):
        metric = "boundaries" if re.search(r"\bboundar(?:y|ies)\b", question, re.I) else "sixes" if re.search(r"\bsixes?\b", question, re.I) else "fours" if re.search(r"\bfours?\b", question, re.I) else "runs"
        table, column = "phase_batters", metric
    elif re.search(r"\b(catches?|caught)\b", question, re.I):
        table, column = "fielding_stats", "catches"
    elif re.search(r"\bstumpings?\b", question, re.I):
        table, column = "fielding_stats", "stumpings"
    elif re.search(r"\brun[ -]?outs?\b", question, re.I):
        table, column = "fielding_stats", "run_outs"
    elif re.search(r"\bwickets?\b", question, re.I):
        table, column = "bowlers", "wickets"
    elif re.search(r"\b(dot balls?|dots?)\b", question, re.I):
        table, column = "delivery_bowlers", "dots"
    elif re.search(r"\beconom(?:y|ies)\b", question, re.I):
        table, column = "bowlers", "economy"
    elif re.search(r"\b(?:bowling\s+)?averages?\b", question, re.I) and re.search(r"\b(bowling|bowler)\b", question, re.I):
        table, column = "bowlers", "average"
    elif re.search(r"\b(?:bowling\s+)?strike\s+rates?\b", question, re.I) and re.search(r"\b(bowling|bowler)\b", question, re.I):
        table, column = "bowlers", "strike_rate"
    elif re.search(r"\b(five|5)[ -]?wicket\s+hauls?\b", question, re.I):
        table, column = "bowlers", "five_wicket_hauls"
    elif re.search(r"\b(four|4)[ -]?wicket\s+hauls?\b", question, re.I):
        table, column = "bowlers", "four_wicket_hauls"
    elif re.search(r"\bsixes?\b|\bsix\b", question, re.I):
        table, column = "batters_by_team" if team_question and not re.search(r"\b(player|batter|batsman|scorer)\b", question, re.I) else "batters", "sixes"
    elif re.search(r"\bfours?\b", question, re.I):
        table, column = "batters_by_team" if team_question and not re.search(r"\b(player|batter|batsman|scorer)\b", question, re.I) else "batters", "fours"
    elif re.search(r"\bboundar(?:y|ies)\b", question, re.I):
        table, column = "batters", "boundaries"
    elif re.search(r"\b(?:hundreds?|centuries|100s?)\b", question, re.I):
        table, column = "batters", "hundreds"
    elif re.search(r"\b(?:fifties|half[ -]?centur(?:y|ies)|50s?)\b", question, re.I):
        table, column = "batters", "fifties"
    elif team_question and re.search(r"\baverage\s+(?:team\s+)?score\b", question, re.I):
        table, column = "team_avg_score", "average_score"
    elif re.search(r"\b(?:batting\s+)?averages?\b", question, re.I):
        table, column = "batters", "average"
    elif re.search(r"\bstrike\s+rates?\b", question, re.I):
        table, column = "batters", "strike_rate"
    elif re.search(r"\b(highest\s+score|top\s+score|individual\s+score)\b", question, re.I):
        table, column = "batters", "highest_score"
    elif re.search(r"\b(highest\s+team\s+score|team\s+score\s+highest)\b", question, re.I):
        table, column = "innings", "runs"
    elif team_question and re.search(r"\bwin\s+percentage|winning\s+percentage|win\s+rate\b", question, re.I):
        table, column = "team_win_percentage", "win_percentage"
    elif team_question and re.search(r"\b(best\s+team|team\s+played\s+best|team\s+performed\s+best|which\s+team\s+is\s+best)\b", question, re.I):
        table, column = "team_stats", "points"
    elif re.search(r"\b(runs?|scorer|batter|batsman)\b", question, re.I):
        table, column = ("team_stats", "runs_scored") if team_question and not re.search(r"\b(player|batter|batsman|scorer)\b", question, re.I) else ("batters", "runs")
    elif re.search(r"\b(wins?|won|victories)\b", question, re.I) and team_question:
        table, column = "team_stats", "wins"
    elif re.search(r"\b(loss(?:es)?|lost|defeats?)\b", question, re.I) and team_question:
        table, column = "team_stats", "losses"
    elif re.search(r"\bpoints?\b", question, re.I) and team_question:
        table, column = "team_stats", "points"
    elif re.search(r"\bnet\s+run\s+rate\b", question, re.I) and team_question:
        table, column = "team_stats", "net_run_rate"
    else:
        return None

    order = "ASC" if re.search(r"\b(lowest|least|fewest|smallest|minimum|worst)\b", question, re.I) else "DESC"
    if re.search(r"\bbest\b", question, re.I) and table in {"bowlers", "phase_bowlers"} and column in {"economy", "average", "strike_rate"}:
        order = "ASC"
    return table, column, order, team, phase


def _stat_leader_query(
    request: tuple[str, str, str, str | None, tuple[str, int, int] | None]
) -> str:
    table, column, order, team, phase = request
    allowed = {
        "batters": {"runs", "sixes", "fours", "hundreds", "fifties", "average", "strike_rate", "highest_score"},
        "bowlers": {"wickets", "economy", "average", "strike_rate", "five_wicket_hauls", "four_wicket_hauls"},
        "fielding_stats": {"catches", "stumpings", "run_outs"},
        "team_stats": {"runs_scored", "wins", "losses", "points", "net_run_rate"},
        "batters_by_team": {"sixes", "fours"},
    }
    if order not in {"ASC", "DESC"}:
        return '{"error":"Unsupported ranking request."}'
    safe_team = team.replace("'", "''") if team else None

    source_sql: str | None = None
    team_column = "team"
    if table == "batters" and column == "boundaries":
        source_sql = (
            "SELECT player,team,CAST(COALESCE(fours,0) AS REAL)+"
            "CAST(COALESCE(sixes,0) AS REAL) AS boundaries FROM batters"
        )
    elif table in {"phase_batters", "phase_bowlers"} and phase:
        _, start_over, end_over = phase
        is_batting = table == "phase_batters"
        team_column = "batting_team" if is_batting else "bowling_team"
        group_column = "batter" if is_batting else "bowler"
        if is_batting:
            expressions = {
                "runs": "SUM(CAST(batter_runs AS REAL))",
                "fours": "SUM(CAST(is_four AS REAL))",
                "sixes": "SUM(CAST(is_six AS REAL))",
                "boundaries": "SUM(CAST(is_four AS REAL))+SUM(CAST(is_six AS REAL))",
            }
        else:
            legal_balls = "SUM(CASE WHEN COALESCE(CAST(wides AS REAL),0)=0 AND COALESCE(CAST(noballs AS REAL),0)=0 THEN 1 ELSE 0 END)"
            conceded_runs = (
                "SUM(CAST(total_runs AS REAL)-COALESCE(CAST(byes AS REAL),0)"
                "-COALESCE(CAST(legbyes AS REAL),0)-COALESCE(CAST(penalty AS REAL),0))"
            )
            expressions = {
                "dots": "SUM(CASE WHEN CAST(total_runs AS REAL)=0 AND COALESCE(CAST(wides AS REAL),0)=0 AND COALESCE(CAST(noballs AS REAL),0)=0 THEN 1 ELSE 0 END)",
                "wickets": (
                    "SUM(CASE WHEN trim(COALESCE(wicket_kind,''))<>'' AND "
                    "lower(trim(wicket_kind)) NOT IN ('run out','retired hurt','retired out','obstructing the field') "
                    "THEN 1 ELSE 0 END)"
                ),
                "runs_conceded": conceded_runs,
                "economy": f"CASE WHEN {legal_balls}=0 THEN 0 ELSE ({conceded_runs})*6.0/({legal_balls}) END",
            }
        metric_sql = expressions.get(column)
        if metric_sql is None:
            return '{"error":"Unsupported ranking request."}'
        safe_team_filter = f" AND {team_column} = '{safe_team}'" if safe_team else ""
        source_sql = (
            f"SELECT {group_column} AS player,{team_column} AS team,{metric_sql} AS {column} "
            f"FROM deliveries WHERE CAST(over AS INTEGER) BETWEEN {start_over} AND {end_over}"
            f"{safe_team_filter} GROUP BY {group_column},{team_column}"
        )
        team_column = "team"
    elif table == "delivery_bowlers" and column == "dots":
        source_sql = (
            "SELECT bowler AS player,bowling_team AS team,"
            "SUM(CASE WHEN CAST(total_runs AS REAL)=0 AND COALESCE(CAST(wides AS REAL),0)=0 "
            "AND COALESCE(CAST(noballs AS REAL),0)=0 THEN 1 ELSE 0 END) AS dots "
            "FROM deliveries GROUP BY bowler,bowling_team"
        )
    elif table == "team_avg_score" and column == "average_score":
        source_sql = (
            "SELECT batting_team AS team,AVG(CAST(runs AS REAL)) AS average_score "
            "FROM innings GROUP BY batting_team"
        )
    elif table == "team_win_percentage" and column == "win_percentage":
        source_sql = (
            "SELECT team,CASE WHEN CAST(matches_played AS REAL)=0 THEN 0 "
            "ELSE CAST(wins AS REAL)*100/CAST(matches_played AS REAL) END AS win_percentage "
            "FROM team_stats"
        )
    elif table == "innings" and column == "runs":
        source_sql = "SELECT batting_team AS team,CAST(runs AS REAL) AS runs FROM innings"

    if source_sql is not None:
        filters = f" WHERE {team_column} = '{safe_team}'" if safe_team else ""
        direction = "MIN" if order == "ASC" else "MAX"
        sql = (
            f"WITH ranking AS (SELECT * FROM ({source_sql}) AS source{filters}) "
            f"SELECT * FROM ranking WHERE CAST({column} AS REAL) = "
            f"(SELECT {direction}(CAST({column} AS REAL)) FROM ranking) ORDER BY {column} {order}"
        )
        return execute_readonly_query(sql)

    if table not in allowed or column not in allowed[table]:
        return '{"error":"Unsupported ranking request."}'
    if table == "batters_by_team":
        filter_sql = f" WHERE team = '{safe_team}'" if safe_team else ""
        sort = "MIN" if order == "ASC" else "MAX"
        sql = (
            f"SELECT team, SUM(CAST({column} AS REAL)) AS {column} FROM batters{filter_sql} GROUP BY team "
            f"HAVING SUM(CAST({column} AS REAL)) = (SELECT {sort}(total) FROM "
            f"(SELECT SUM(CAST({column} AS REAL)) AS total FROM batters{filter_sql} GROUP BY team)) "
            "ORDER BY team"
        )
        return execute_readonly_query(sql)
    team_filter = f" WHERE team = '{safe_team}'" if safe_team else ""
    condition = f"CAST({column} AS REAL) = (SELECT {('MIN' if order == 'ASC' else 'MAX')}(CAST({column} AS REAL)) FROM {table}{team_filter})"
    if safe_team:
        condition += f" AND team = '{safe_team}'"
    return execute_readonly_query(f"SELECT * FROM {table} WHERE {condition} ORDER BY {column} {order}")


def _ground_stat_leader_answer(
    answer: str,
    result: str,
    request: tuple[str, str, str, str | None, tuple[str, int, int] | None],
) -> str:
    table, column, order, _team, _phase = request
    try:
        payload = json.loads(result)
        rows = payload.get("rows", [])
    except (json.JSONDecodeError, AttributeError):
        return answer
    if not rows or payload.get("error"):
        return answer

    metric_labels = {
        "runs": "runs", "runs_scored": "runs", "sixes": "sixes", "fours": "fours",
        "wickets": "wickets", "catches": "catches", "stumpings": "stumpings", "run_outs": "run-outs",
        "average": "average", "strike_rate": "strike rate", "economy": "economy",
        "highest_score": "highest score", "hundreds": "hundreds", "fifties": "fifties",
        "five_wicket_hauls": "five-wicket hauls", "four_wicket_hauls": "four-wicket hauls",
        "wins": "wins", "losses": "losses", "points": "points", "net_run_rate": "net run rate",
        "boundaries": "boundaries", "dots": "dot balls", "runs_conceded": "runs conceded",
        "average_score": "average score", "win_percentage": "win percentage",
    }
    label = metric_labels.get(column, column.replace("_", " "))
    entity_column = (
        "player" if "player" in rows[0] else "team" if "team" in rows[0]
        else "bowler"
    )
    value = str(rows[0].get(column, ""))
    entities = [str(row.get(entity_column, "")) for row in rows]

    def mentioned(entity: str) -> bool:
        display = PLAYER_DISPLAY_NAMES.get(entity, entity)
        candidates = (entity, display, team_abbreviation(entity)) if entity_column == "team" else (entity, display)
        return any(re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", answer, re.I) for name in candidates if name)

    metric_present = bool(re.search(rf"\b{re.escape(label)}\b", answer, re.I))
    teams_present = all(
        re.search(rf"(?<![\w]){re.escape(str(row.get('team', '')))}(?![\w])", answer, re.I)
        for row in rows if table == "fielding_stats" and row.get("team")
    )
    if all(mentioned(entity) for entity in entities) and teams_present and value and re.search(rf"(?<![\w.]){re.escape(value)}(?![\w.])", answer) and metric_present:
        return answer

    if entity_column == "team":
        names = [team_abbreviation(entity) for entity in entities]
    else:
        names = [PLAYER_DISPLAY_NAMES.get(entity, entity) for entity in entities]
        if table == "fielding_stats":
            names = [f"{name} ({row['team']})" if row.get("team") else name for name, row in zip(names, rows)]
        else:
            names = [f"{name} ({team_abbreviation(row.get('team', ''))})" if row.get("team") else name for name, row in zip(names, rows)]
    direction = "led" if order == "DESC" else "had the lowest"
    if len(names) == 1:
        verb = "led" if order == "DESC" else "had the lowest"
        return f"{names[0]} {verb} {label} with {value}."
    return f"{', '.join(names)} tied for the {('highest' if order == 'DESC' else 'lowest')} {label} with {value}."


def _player_for_question(question: str, *frames: tuple[pd.DataFrame | None, tuple[str, ...]]) -> str | None:
    if re.search(
        r"\b(compare|comparison|versus|vs\.?|between|head[ -]to[ -]head|match|game|innings?|over|final|semifinal|eliminator)\b"
        r"|\b20\d{2}-\d{2}-\d{2}\b",
        question,
        re.I,
    ):
        return None
    candidates: set[str] = set()
    for frame, columns in frames:
        if frame is None:
            continue
        for column in columns:
            if column in frame.columns:
                candidates.update(str(value).strip() for value in frame[column].dropna() if str(value).strip())
    mentions = resolve_player_mentions(question, candidates)
    return mentions[0] if len(mentions) == 1 else None


def _player_profile_queries(player: str) -> list[str]:
    safe_player = player.replace("'", "''")
    queries = (
        ("batters", "player"),
        ("bowlers", "bowler"),
        ("fielding_stats", "player"),
    )
    return [
        execute_readonly_query(f"SELECT * FROM {table} WHERE {column} = '{safe_player}' COLLATE NOCASE")
        for table, column in queries
    ]


def _player_comparison_request(
    question: str,
    *frames: tuple[pd.DataFrame | None, tuple[str, ...]],
) -> tuple[list[str], list[str]] | None:
    if not re.search(r"\b(compare|comparison|versus|vs\.?|between|against|head[ -]to[ -]head)\b", question, re.I):
        return None
    candidates: set[str] = set()
    for frame, columns in frames:
        if frame is None:
            continue
        for column in columns:
            if column in frame.columns:
                candidates.update(str(value).strip() for value in frame[column].dropna() if str(value).strip())
    players = resolve_player_mentions(question, candidates)
    if len(players) != 2:
        return None
    if re.search(r"\b(batting|batters?|batsmen|batsman)\b", question, re.I):
        sources = ["batters"]
    elif re.search(r"\b(bowling|bowlers?)\b", question, re.I):
        sources = ["bowlers"]
    elif re.search(r"\b(fielding|fielders?)\b", question, re.I):
        sources = ["fielding_stats"]
    else:
        sources = ["batters", "bowlers", "fielding_stats"]
    return players, sources


def _player_comparison_queries(players: list[str], sources: list[str]) -> list[str]:
    tables = {
        "batters": ("player",),
        "bowlers": ("bowler",),
        "fielding_stats": ("player",),
    }
    quoted_players = ", ".join("'" + player.replace("'", "''") + "'" for player in players)
    queries = []
    for source in sources:
        column = tables[source][0]
        queries.append(
            execute_readonly_query(
                f"SELECT * FROM {source} WHERE {column} IN ({quoted_players}) "
                f"ORDER BY {column} COLLATE NOCASE"
            )
        )
    return queries


def _render_player_comparison(
    results: list[str], players: list[str], sources: list[str]
) -> str:
    source_details = {
        "batters": (
            "batting",
            "player",
            ("matches", "matches"), ("runs", "runs"), ("average", "average"),
            ("strike_rate", "strike rate"), ("highest_score", "highest score"),
            ("fours", "fours"), ("sixes", "sixes"),
        ),
        "bowlers": (
            "bowling",
            "bowler",
            ("matches", "matches"), ("wickets", "wickets"),
            ("economy", "economy"), ("average", "bowling average"),
            ("strike_rate", "bowling strike rate"),
        ),
        "fielding_stats": (
            "fielding",
            "player",
            ("catches", "catches"), ("stumpings", "stumpings"), ("run_outs", "run-outs"),
        ),
    }
    records: dict[str, dict[str, dict[str, object]]] = {player: {} for player in players}
    for source, result in zip(sources, results):
        try:
            payload = json.loads(result)
        except json.JSONDecodeError as error:
            raise RuntimeError("The player comparison query returned invalid JSON.") from error
        if not isinstance(payload, dict):
            raise RuntimeError("The player comparison query returned an invalid result.")
        if payload.get("error"):
            raise RuntimeError(f"Could not retrieve player comparison records: {payload['error']}")
        role, player_column, *_ = source_details[source]
        for row in payload.get("rows", []):
            player = str(row.get(player_column, ""))
            if player in records:
                records[player][role] = row

    summaries = []
    for player in players:
        display_name = PLAYER_DISPLAY_NAMES.get(player, player)
        roles = []
        for source in sources:
            role, _player_column, *fields = source_details[source]
            row = records[player].get(role)
            if row:
                values = []
                for column, label in fields:
                    value = row.get(column)
                    if value in (None, ""):
                        continue
                    values.append(
                        f"{value} {label}"
                        if label in {"matches", "runs", "wickets", "fours", "sixes", "catches", "stumpings", "run-outs"}
                        else f"{label} {value}"
                    )
                team = str(row.get("team") or "").strip()
                roles.append(
                    f"{role} ({team}): {', '.join(values)}"
                    if team else f"{role}: {', '.join(values)}"
                )
            else:
                roles.append(f"no recorded {role} statistics")
        summaries.append(f"{display_name}: {'; '.join(roles)}")
    return "Player comparison: " + " | ".join(summaries) + "."


def _ground_player_profile_answer(answer: str, results: list[str], player: str, question: str) -> str:
    rows_by_table: dict[str, dict] = {}
    for result in results:
        try:
            payload = json.loads(result)
        except json.JSONDecodeError:
            continue
        columns = payload.get("columns", [])
        rows = payload.get("rows", [])
        if not rows:
            continue
        if "highest_score" in columns:
            rows_by_table["batting"] = rows[0]
        elif "wickets" in columns and "economy" in columns:
            rows_by_table["bowling"] = rows[0]
        elif "catches" in columns and "stumpings" in columns:
            rows_by_table["fielding"] = rows[0]
    if not rows_by_table:
        return answer

    refuses_data = re.search(
        r"\b(no data|no information|does not contain|do not contain|not included|cannot be determined|unavailable|not available)\b",
        answer,
        re.I,
    )
    display_name = PLAYER_DISPLAY_NAMES.get(player, player)
    has_player = any(
        re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", answer, re.I)
        for name in (player, display_name, *display_name.split())
    )
    team = next((row.get("team") for row in rows_by_table.values() if row.get("team")), "")
    team_requested = bool(re.search(r"\b(which team|what team|team does|belongs to|from which team)\b", question, re.I))
    has_team = bool(team) and (
        re.search(rf"(?<![\w]){re.escape(str(team))}(?![\w])", answer, re.I)
        or re.search(rf"(?<![\w]){re.escape(team_abbreviation(team))}(?![\w])", answer, re.I)
    )
    metric_columns = {
        "runs": ("batting", "runs", r"\bruns?\b"),
        "sixes": ("batting", "sixes", r"\bsixes?\b|\bsix\b"),
        "fours": ("batting", "fours", r"\bfours?\b"),
        "average": ("batting", "average", r"\b(?:batting\s+)?averages?\b"),
        "strike_rate": ("batting", "strike_rate", r"\bstrike\s+rates?\b"),
        "wickets": ("bowling", "wickets", r"\bwickets?\b"),
        "economy": ("bowling", "economy", r"\beconom(?:y|ies)\b"),
        "catches": ("fielding", "catches", r"\bcatches?\b"),
        "stumpings": ("fielding", "stumpings", r"\bstumpings?\b"),
        "run_outs": ("fielding", "run_outs", r"\brun[ -]?outs?\b"),
    }
    missing_requested_value = False
    for table, column, pattern in metric_columns.values():
        if re.search(pattern, question, re.I) and table in rows_by_table:
            value = str(rows_by_table[table].get(column, ""))
            if value and not re.search(rf"(?<![\w.]){re.escape(value)}(?![\w.])", answer):
                missing_requested_value = True
                break
    if not refuses_data and has_player and not missing_requested_value and (not team_requested or has_team):
        return answer

    parts: list[str] = []
    batting = rows_by_table.get("batting")
    if batting:
        parts.append(
            f"batting: {batting.get('runs')} runs, {batting.get('sixes')} sixes, {batting.get('fours')} fours, "
            f"average {batting.get('average')}, strike rate {batting.get('strike_rate')}, "
            f"high score {batting.get('highest_score')}"
        )
    bowling = rows_by_table.get("bowling")
    if bowling:
        parts.append(
            f"bowling: {bowling.get('wickets')} wickets in {bowling.get('overs')} overs, "
            f"economy {bowling.get('economy')}"
        )
    fielding = rows_by_table.get("fielding")
    if fielding:
        parts.append(
            f"fielding: {fielding.get('catches')} catches, {fielding.get('stumpings')} stumpings, "
            f"{fielding.get('run_outs')} run-outs"
        )
    team_label = f" ({team_abbreviation(team)})" if team else ""
    player_label = f"{display_name} ({player})" if display_name.casefold() != player.casefold() else display_name
    return f"{player_label}{team_label}: " + "; ".join(parts) + "."


def _final_answer_from_response(response: dict) -> str:
    content = str((response.get("message") or {}).get("content", "")).strip()
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return ""
    if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
        return parsed["answer"].strip()
    return ""


def _looks_like_internal_reasoning(answer: str) -> bool:
    if re.search(
        r"^\s*(?:okay[, ]|first[, ]|let(?:'|’)s (?:see|tackle)|the user is asking|"
        r"looking at the data|wait[, ]|i need to (?:look|check)|the problem says)",
        answer,
        re.I,
    ):
        return True
    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict) and ("columns" in parsed or "rows" in parsed)


def _expand_match_scorecard(results: list[str], request_text: str) -> tuple[str, str]:
    """Expand a model-selected match ID into full normalized scorecard rows."""
    detail_request = re.search(
        r"\b(match|scorecard|innings|final|semifinal|eliminator)\b|full\s+(?:match\s+)?(?:stats|statistics)",
        request_text,
        re.I,
    )
    if not detail_request:
        return "\n".join(results), ""

    match_ids = _match_ids_from_results(results)
    if not match_ids:
        return "\n".join(results), ""
    ids = ", ".join(match_ids)
    queries = (
        "SELECT match_id, date, stage, team, opponent, venue, result, player_of_match "
        f"FROM matches WHERE match_id IN ({ids}) ORDER BY date",
        "SELECT match_id, innings, batting_team, bowling_team, runs, wickets, overs, run_rate, "
        "legal_balls, fours, sixes, extras, dot_balls "
        f"FROM innings WHERE match_id IN ({ids}) ORDER BY date, CAST(innings AS INTEGER)",
        "SELECT match_id, innings, team, player, runs, balls_faced, fours, sixes, strike_rate, dismissal "
        f"FROM match_batting WHERE match_id IN ({ids}) ORDER BY date, CAST(innings AS INTEGER), CAST(runs AS REAL) DESC",
        "SELECT match_id, innings, team, bowler, overs, runs_conceded, wickets, economy, dots, fours_conceded, sixes_conceded "
        f"FROM match_bowling WHERE match_id IN ({ids}) ORDER BY date, CAST(innings AS INTEGER), CAST(wickets AS REAL) DESC",
    )
    expanded = [execute_readonly_query(query) for query in queries]
    model_rows = []
    for result in expanded[:2]:
        try:
            payload = json.loads(result)
        except json.JSONDecodeError:
            continue
        if payload.get("rows"):
            model_rows.append(payload)
    model_context = json.dumps(model_rows, ensure_ascii=False, default=str)
    return model_context, _render_match_scorecard(expanded)


def _render_match_scorecard(results: list[str]) -> str:
    headings = (
        ("player_of_match", "Match details"),
        ("legal_balls", "Innings summary"),
        ("balls_faced", "Batting scorecard"),
        ("runs_conceded", "Bowling figures"),
    )
    sections: list[str] = []
    for result in results:
        try:
            payload = json.loads(result)
        except json.JSONDecodeError:
            continue
        columns = payload.get("columns", [])
        rows = payload.get("rows", [])
        if not rows:
            continue
        heading = next((label for marker, label in headings if marker in columns), "Match data")
        display_columns = [column for column in columns if column != "match_id"]
        sections.append(f"### {heading}\n\n| " + " | ".join(column.replace("_", " ").title() for column in display_columns) + " |")
        sections.append("| " + " | ".join("---" for _ in display_columns) + " |")
        for row in rows:
            values = []
            for column in display_columns:
                value = row.get(column)
                if column == "dismissal" and (value is None or value == ""):
                    cell = "not out"
                else:
                    cell = "—" if value is None or value == "" else str(value)
                values.append(cell.replace("|", "\\|").replace("\n", " "))
            sections.append("| " + " | ".join(values) + " |")
        sections.append("")
    return "\n".join(sections).strip()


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
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[str, str]:
    started_at = time.perf_counter()
    unavailable_response = _known_unavailable_data_response(question)
    if unavailable_response:
        return unavailable_response, "IPL 2026 data coverage"
    client = OllamaClient()
    try:
        prompt = _context_prompt(
            question, matches, batters, bowlers if bowlers is not None else pd.DataFrame(), history,
            innings, deliveries, fielding, teams, match_batting, match_bowling, metadata,
            embedding_client=client,
            embedding_model=client.embedding_model,
            api_tables=api_tables,
            progress_callback=progress_callback,
        )
    except Exception as error:
        raise AnalystStageError("Vector embedding and retrieval", error) from error

    try:
        schema = get_database_schema()
        recent = _recent_turns(history)
        team_history_team = _team_match_history_request(question, matches)
        stat_leader_request = _stat_leader_request(question, batters, bowlers, fielding, teams)
        team_roster_team = _team_roster_request(question, matches)
        player_comparison_request = _player_comparison_request(
            question,
            (batters, ("player",)),
            (bowlers, ("bowler",)),
            (fielding, ("player",)),
            (match_batting, ("player",)),
            (match_bowling, ("bowler",)),
        )
        team_comparison_teams = _team_comparison_request(question, teams)
        match_summary_date = _match_summary_date(question)
        playoff_stage = _playoff_stage_request(question, matches)
        resolved_player = _player_for_question(
            question,
            (batters, ("player",)),
            (bowlers, ("bowler",)),
            (fielding, ("player",)),
            (match_batting, ("player",)),
            (match_bowling, ("bowler",)),
        )
        team_season_summary_team = _team_season_summary_request(
            question, matches, resolved_player
        )
        planner_prompt = f"""You are Boundary's IPL 2026 database query planner. Do not answer the cricket question.
If a database lookup, exact statistic, ranking, comparison, match fact, or player list would help answer it, call query_ipl_database. If the retrieved context alone is enough for a general explanation, return NO_SQL without calling a tool.
Use only a single read-only SELECT against this schema. All numeric columns may be TEXT; CAST them before numeric sorting or aggregation. Use canonical team names from this mapping: {_team_reference()}
For overall batting leaders, use the `batters` table and `CAST(runs AS REAL)`. Never use `matches` for batter season runs. For per-team batting leaders use ROW_NUMBER() partitioned by `team` in `batters`.
For fielding leaders, use `fielding_stats`, not `team_stats` or `batters`: rank `catches`, `stumpings`, or `run_outs` by their numeric value and return the player's team.
For broad team overview/performance/record questions, use the single authoritative `team_stats` row, including `matches_played`, wins, losses, points, runs_scored, and net_run_rate. Do not estimate season match counts from partial retrieved match snippets.
Player labels may be abbreviated in SQLite. Resolve these known names before writing SQL:
{_player_reference()}
For any match summary or full match-statistics request, retrieve the match's `matches` row (venue, result, stage, player of the match), all `innings`, `match_batting`, and `match_bowling` rows. Resolve follow-ups such as "that match" or "the final" using the conversation. If a date or match ID is known, use it for every query. Otherwise find the match ID from `matches` using the stage, then use that ID to query each other table. Issue separate tool calls for each table so no scorecard section is omitted.
Schema:
{schema}
Conversation for resolving follow-up references only:
{recent}
"""
        if team_history_team:
            # This is a complete match-history lookup, not an open-ended SQL
            # planning problem. Still use the vector evidence above, then
            # retrieve every exact fixture row without relying on model SQL.
            sql_results = [_team_match_history_query(team_history_team)]
            planner_message = {"content": "NO_SQL"}
        elif team_roster_team:
            sql_results = [_team_roster_query(team_roster_team)]
            planner_message = {"content": "NO_SQL"}
        elif player_comparison_request:
            sql_results = _player_comparison_queries(*player_comparison_request)
            planner_message = {"content": "NO_SQL"}
        elif team_comparison_teams:
            sql_results = [_team_comparison_query(team_comparison_teams)]
            planner_message = {"content": "NO_SQL"}
        elif match_summary_date:
            sql_results = [_match_summary_query(match_summary_date)]
            planner_message = {"content": "NO_SQL"}
        elif playoff_stage:
            sql_results = [_playoff_stage_query(playoff_stage)]
            planner_message = {"content": "NO_SQL"}
        elif team_season_summary_team:
            sql_results = [_team_season_summary_query(team_season_summary_team)]
            planner_message = {"content": "NO_SQL"}
        elif resolved_player:
            sql_results = _player_profile_queries(resolved_player)
            planner_message = {"content": "NO_SQL"}
        elif stat_leader_request:
            # Vector retrieval runs first; exact season rankings are then
            # selected from the table that owns the requested statistic.
            sql_results = [_stat_leader_query(stat_leader_request)]
            planner_message = {"content": "NO_SQL"}
        else:
            plan = client.chat(
                messages=[
                    {"role": "system", "content": planner_prompt},
                    {"role": "user", "content": question},
                ],
                tools=[SQL_TOOL],
            )
            planner_message = plan.get("message") or {}
            tool_calls = planner_message.get("tool_calls") or []
            sql_results = []
            for call in tool_calls:
                function = call.get("function", {})
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                if function.get("name") != "query_ipl_database":
                    sql_results.append('{"error":"Unknown tool requested."}')
                else:
                    sql_results.append(execute_readonly_query(arguments.get("sql", "")))

        result_context = "No SQL lookup was requested by the planner."
        if sql_results:
            result_context = "\n".join(sql_results)
        elif str(planner_message.get("content", "")).strip().upper() not in {"NO_SQL", "NO_SQL."}:
            # Small local models sometimes print a generated SELECT instead of
            # returning a native tool call. Execute only that bounded read-only SQL.
            planner_text = str(planner_message.get("content", ""))
            code_block = re.search(r"```(?:sql)?\s*(.*?)```", planner_text, re.I | re.S)
            candidate_sql = code_block.group(1).strip() if code_block else ""
            if candidate_sql:
                sql_results.append(execute_readonly_query(candidate_sql))
                result_context = "\n".join(sql_results)

        match_detail_request = not match_summary_date and bool(re.search(
            r"\b(matches?|scorecard|innings|final|semifinal|eliminator)\b|full\s+(?:match\s+)?(?:stats|statistics)",
            f"{question}\n{recent}",
            re.I,
        ))
        scorecard_markdown = ""
        expansion_sources: list[str] = []
        if team_history_team and sql_results:
            scorecard_markdown = _render_team_match_history(sql_results[0], team_history_team)
            if scorecard_markdown:
                result_context = scorecard_markdown
        elif team_roster_team and sql_results:
            result_context = _render_team_roster(sql_results[0], team_roster_team)
        elif player_comparison_request and sql_results:
            result_context = _render_player_comparison(
                sql_results, *player_comparison_request
            )
        elif team_comparison_teams and sql_results:
            result_context = _render_team_comparison(sql_results[0], team_comparison_teams)
        elif match_summary_date and sql_results:
            result_context = _render_match_summary(sql_results[0], match_summary_date)
        elif playoff_stage and sql_results:
            result_context = _render_playoff_match(sql_results[0], playoff_stage)
            expansion_sources = sql_results
        elif team_season_summary_team and sql_results:
            summary = _render_team_season_summary(
                sql_results[0], team_season_summary_team
            )
            if summary:
                result_context = summary
        elif match_detail_request:
            # Ground short follow-ups in the vector-retrieved match first. The
            # prior answer's date is a final key-recovery fallback; SQL then
            # supplies every exact scorecard row.
            resolved_ids = _match_ids_for_follow_up(prompt, recent)
            if resolved_ids:
                expansion_sources = [json.dumps({"rows": [{"match_id": match_id} for match_id in resolved_ids]})]
            else:
                expansion_sources = sql_results
        else:
            expansion_sources = []
        if match_detail_request and expansion_sources:
            result_context, scorecard_markdown = _expand_match_scorecard(
                expansion_sources, f"{question}\n{recent}"
            )

        player_identity_context = ""
        if resolved_player:
            display_name = PLAYER_DISPLAY_NAMES.get(resolved_player)
            if display_name:
                player_identity_context = (
                    f"PLAYER NAME RESOLUTION: The user's player reference resolves to "
                    f"{display_name}; the abbreviated database label is {resolved_player}.\n"
                )

        final_prompt = f"""{prompt}

{player_identity_context}
DATABASE LOOKUP RESULTS:
{result_context}

Use retrieved evidence for cricket context. If database lookup results contain rows, they are authoritative for exact numbers, rankings, match results, and complete lists; do not infer a competing value from partial vector snippets. If player-specific SQL rows are present, use them for that player's batting, bowling, and fielding statistics and never claim the data is missing. Database player labels may be abbreviated; use the matched alias in the retrieved evidence. If a lookup failed or returned no rows, say what is missing rather than guessing. Never disclose analysis, scratch work, self-talk, or how you interpreted the prompt. Answer as the cricket analyst directly. Keep simple answers to one sentence and only use bullets when the user asks for a list. For team match-history requests, give one concise sentence introducing the retrieved IPL 2026 fixtures; the full fixture list is appended from SQLite. For detailed single-match requests, reply in exactly one complete sentence of at most 45 words (no bullets or line breaks) that includes date, stage, teams, venue, result, player of the match, and both innings totals if present. Never say a field is unspecified when the database row supplies it. Do not recreate scorecard rows in prose: the application appends all detailed statistics directly from SQLite. Return exactly one JSON object of the form {{"answer":"final response"}} and nothing outside that object.
"""
        if team_roster_team and sql_results:
            response_text = _render_team_roster(sql_results[0], team_roster_team)
        elif player_comparison_request and sql_results:
            response_text = _render_player_comparison(
                sql_results, *player_comparison_request
            )
        elif team_comparison_teams and sql_results:
            response_text = _render_team_comparison(sql_results[0], team_comparison_teams)
        elif match_summary_date and sql_results:
            response_text = _render_match_summary(sql_results[0], match_summary_date)
        elif playoff_stage and sql_results:
            response_text = _render_playoff_match(sql_results[0], playoff_stage)
        else:
            response = client.chat(
                messages=[
                    {"role": "system", "content": final_prompt},
                    {"role": "user", "content": question},
                ],
                tools=[],
            )
            response_text = _final_answer_from_response(response)
            if not response_text or _looks_like_internal_reasoning(response_text):
                retry = client.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Write only the user's final cricket answer from the supplied database records. "
                                "Do not include any analysis or explanation of your process. "
                                "Return JSON with exactly one string property named answer."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Question: {question}\n\nAuthoritative database records:\n{result_context}\n\n"
                                "For a team match-history question, give one short introduction to the complete list below. "
                                "For a match question, give one concise factual overview."
                            ),
                        },
                    ],
                    tools=[],
                )
                response_text = _final_answer_from_response(retry)
            if not response_text or _looks_like_internal_reasoning(response_text):
                response_text = (
                    f"Here is the complete IPL 2026 match history for {team_abbreviation(team_history_team)}:"
                    if team_history_team
                    else "Here are the verified IPL 2026 match details and statistics from the database."
                )
        if team_history_team and sql_results:
            response_text = _ground_team_history_summary(
                response_text, sql_results[0], team_history_team
            )
        if team_season_summary_team and sql_results:
            grounded_summary = _render_team_season_summary(
                sql_results[0], team_season_summary_team
            )
            if grounded_summary:
                response_text = grounded_summary
        if stat_leader_request and sql_results:
            response_text = _ground_stat_leader_answer(
                response_text, sql_results[0], stat_leader_request
            )
        if resolved_player and sql_results:
            response_text = _ground_player_profile_answer(
                response_text, sql_results, resolved_player, question
            )
        if scorecard_markdown:
            response_text = f"{response_text}\n\n{scorecard_markdown}"
    except Exception as error:
        raise AnalystStageError("Answer generation or SQL retrieval", error) from error
    elapsed_seconds = time.perf_counter() - started_at
    return response_text, f"Ollama · IPL 2026 · {client.model} · {elapsed_seconds:.1f}s"
