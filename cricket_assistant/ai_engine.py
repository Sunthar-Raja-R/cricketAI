from __future__ import annotations

import json
import re
import time
from collections.abc import Callable

import pandas as pd

from cricket_assistant.rag_retriever import RagRetriever
from cricket_assistant.ollama_client import OllamaClient
from cricket_assistant.sql_agent import execute_readonly_query, get_database_schema
from cricket_assistant.team_names import (
    TEAM_ABBREVIATIONS,
    TEAM_ALIASES,
    shorten_team_names,
    team_abbreviation,
)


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
        planner_prompt = f"""You are Boundary's IPL 2026 database query planner. Do not answer the cricket question.
If a database lookup, exact statistic, ranking, comparison, match fact, or player list would help answer it, call query_ipl_database. If the retrieved context alone is enough for a general explanation, return NO_SQL without calling a tool.
Use only a single read-only SELECT against this schema. All numeric columns may be TEXT; CAST them before numeric sorting or aggregation. Use canonical team names from this mapping: {_team_reference()}
For overall batting leaders, use the `batters` table and `CAST(runs AS REAL)`. Never use `matches` for batter season runs. For per-team batting leaders use ROW_NUMBER() partitioned by `team` in `batters`.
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

        match_detail_request = bool(re.search(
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

        final_prompt = f"""{prompt}

DATABASE LOOKUP RESULTS:
{result_context}

Use retrieved evidence for cricket context. If database lookup results contain rows, they are authoritative for exact numbers, rankings, match results, and complete lists; do not infer a competing value from partial vector snippets. If a lookup failed or returned an error, say that the exact database result could not be retrieved rather than guessing. Never disclose analysis, scratch work, self-talk, or how you interpreted the prompt. Answer as the cricket analyst directly. Keep simple answers to one sentence and only use bullets when the user asks for a list. For team match-history requests, give one concise sentence introducing the retrieved IPL 2026 fixtures; the full fixture list is appended from SQLite. For detailed single-match requests, reply in exactly one complete sentence of at most 45 words (no bullets or line breaks) that includes date, stage, teams, venue, result, player of the match, and both innings totals if present. Never say a field is unspecified when the database row supplies it. Do not recreate scorecard rows in prose: the application appends all detailed statistics directly from SQLite. Return exactly one JSON object of the form {{"answer":"final response"}} and nothing outside that object.
"""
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
        if scorecard_markdown:
            response_text = f"{response_text}\n\n{scorecard_markdown}"
    except Exception as error:
        raise AnalystStageError("Answer generation or SQL retrieval", error) from error
    elapsed_seconds = time.perf_counter() - started_at
    return response_text, f"Ollama · IPL 2026 · {client.model} · {elapsed_seconds:.1f}s"
