"""Run a small, reproducible live evaluation against Boundary's local pipeline.

This script never writes to the IPL database. It records vector evidence sources,
read-only SQL calls, dynamic SQLite gold rows, model responses, and checks them
against those rows. The full question bank lives in tests/analyst_question_bank.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from cricket_assistant import ai_engine
from cricket_assistant.data_store import (
    DB_FILE,
    load_api_tables,
    load_batters,
    load_bowlers,
    load_dataset_metadata,
    load_deliveries,
    load_fielding_stats,
    load_innings,
    load_match_batting,
    load_match_bowling,
    load_matches,
    load_team_stats,
)
from cricket_assistant.ollama_client import OllamaClient
from cricket_assistant.player_names import PLAYER_DISPLAY_NAMES


LIVE_CASES = [
    {
        "category": "batter", "intent": "batter_ranking", "source": "batters",
        "question": "Who scored the most runs in IPL 2026?",
        "gold_sql": "SELECT player,team,runs FROM batters ORDER BY CAST(runs AS REAL) DESC LIMIT 1",
        "required": ["player", "runs"],
    },
    {
        "category": "batter", "intent": "phase_batting_ranking", "source": "deliveries",
        "question": "Who scored the most runs in powerplay?",
        "gold_sql": "SELECT batter AS player,batting_team AS team,SUM(CAST(batter_runs AS REAL)) AS runs FROM deliveries WHERE CAST(over AS INTEGER)<6 GROUP BY batter,batting_team ORDER BY runs DESC LIMIT 1",
        "required": ["player", "runs"],
    },
    {
        "category": "bowler", "intent": "bowler_ranking", "source": "bowlers",
        "question": "Who took the most wickets?",
        "gold_sql": "SELECT bowler,wickets,team FROM bowlers ORDER BY CAST(wickets AS REAL) DESC LIMIT 1",
        "required": ["bowler", "wickets"],
    },
    {
        "category": "fielder", "intent": "fielder_ranking", "source": "fielding_stats",
        "question": "Which player has the most catches and which team does he belong to?",
        "gold_sql": "SELECT player,team,catches FROM fielding_stats ORDER BY CAST(catches AS REAL) DESC LIMIT 1",
        "required": ["player", "team", "catches"],
    },
    {
        "category": "comparison", "intent": "player_comparison", "source": "batters",
        "question": "Compare Virat Kohli and Shubman Gill's batting statistics.",
        "gold_sql": "SELECT player,team,runs,average,strike_rate,highest_score,fours,sixes,matches,innings FROM batters WHERE player IN ('V Kohli','Shubman Gill') ORDER BY player",
        "required": ["player", "runs", "average", "strike_rate"],
    },
    {
        "category": "team", "intent": "team_comparison", "source": "team_stats",
        "question": "Compare RCB and CSK's IPL 2026 season records.",
        "gold_sql": "SELECT team,matches_played,wins,losses,points,runs_scored,net_run_rate FROM team_stats WHERE team IN ('Royal Challengers Bengaluru','Chennai Super Kings') ORDER BY team",
        "required": ["team", "matches_played", "wins", "losses"],
    },
    {
        "category": "match", "intent": "match_summary", "source": "matches",
        "question": "What happened in the match on 2026-05-15?",
        "gold_sql": "SELECT m.date,m.team,m.opponent,m.venue,m.result,m.player_of_match,i.batting_team,i.runs,i.wickets,i.overs FROM matches m LEFT JOIN innings i ON i.match_id=m.match_id WHERE m.date='2026-05-15' ORDER BY CAST(i.innings AS INTEGER)",
        "required": ["date", "team", "opponent", "result"],
    },
    {
        "category": "match", "intent": "playoff_match", "source": "matches",
        "question": "tell me about match statistics of Playoffs-final match of ipl2026",
        "gold_sql": """
            WITH final_match AS (
                SELECT match_id,date,stage,team,opponent,venue,result,player_of_match
                FROM matches
                WHERE lower(trim(stage)) IN ('final','playoffs - final','playoffs: final','playoffs-final')
            ),
            batting_rows AS (
                SELECT f.date,f.stage,f.team,f.opponent,f.venue,f.result,f.player_of_match,
                       i.runs,i.wickets,b.player,NULL AS bowler
                FROM final_match f
                JOIN innings i ON i.match_id=f.match_id
                LEFT JOIN match_batting b
                  ON b.match_id=i.match_id AND CAST(b.innings AS INTEGER)=CAST(i.innings AS INTEGER)
            ),
            bowling_rows AS (
                SELECT f.date,f.stage,f.team,f.opponent,f.venue,f.result,f.player_of_match,
                       i.runs,i.wickets,NULL AS player,b.bowler
                FROM final_match f
                JOIN innings i ON i.match_id=f.match_id
                LEFT JOIN match_bowling b
                  ON b.match_id=i.match_id AND CAST(b.innings AS INTEGER)=CAST(i.innings AS INTEGER)
            )
            SELECT * FROM batting_rows UNION ALL SELECT * FROM bowling_rows
        """,
        "required": ["date", "team", "opponent", "result", "runs", "wickets"],
    },
    {
        "category": "unavailable", "intent": "unavailable_data", "source": "",
        "question": "What was the exact pitch moisture before the match on 2026-05-15?",
        "gold_sql": "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%pitch%'",
        "required": [],
    },
]


def _gold_rows(sql: str) -> list[dict[str, object]]:
    uri = f"{DB_FILE.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(sql).fetchall()]


def _route(question: str, frames: dict[str, object]) -> str:
    stat = ai_engine._stat_leader_request(
        question, frames["batters"], frames["bowlers"], frames["fielding_stats"], frames["team_stats"]
    )
    player = ai_engine._player_for_question(
        question,
        (frames["batters"], ("player",)),
        (frames["bowlers"], ("bowler",)),
        (frames["fielding_stats"], ("player",)),
        (frames["match_batting"], ("player",)),
        (frames["match_bowling"], ("bowler",)),
    )
    if ai_engine._known_unavailable_data_response(question):
        return "unavailable_data"
    if ai_engine._team_match_history_request(question, frames["matches"]):
        return "team_match_history"
    if ai_engine._team_roster_request(question, frames["matches"]):
        return "team_roster"
    if ai_engine._player_comparison_request(
        question,
        (frames["batters"], ("player",)),
        (frames["bowlers"], ("bowler",)),
        (frames["fielding_stats"], ("player",)),
        (frames["match_batting"], ("player",)),
        (frames["match_bowling"], ("bowler",)),
    ):
        return "player_comparison"
    if ai_engine._team_comparison_request(question, frames["team_stats"]):
        return "team_comparison"
    if ai_engine._match_summary_date(question):
        return "match_summary"
    if ai_engine._playoff_stage_request(question, frames["matches"]):
        return "playoff_match"
    if ai_engine._team_season_summary_request(question, frames["matches"], player):
        return "team_season_summary"
    if player:
        return "player_profile"
    if stat:
        return f"stat_leader:{stat[0]}.{stat[1]}"
    return "ollama_sql_planner"


def _tables_from_sql(sql: str) -> set[str]:
    return set(re.findall(r"\b(?:FROM|JOIN)\s+[`\"\[]?([a-z_]+)", sql, re.I))


def _evidence_sources(prompt: str) -> list[str]:
    section = prompt.split("RETRIEVED DATABASE EVIDENCE:", 1)[-1].split("CURRENT QUESTION:", 1)[0]
    return list(dict.fromkeys(re.findall(r"^\[([a-z_]+)\]$", section, re.M)))


def _contains_entity(answer: str, entity: object) -> bool:
    entity = str(entity or "").strip()
    if not entity:
        return True
    candidates = {entity}
    candidates.add(PLAYER_DISPLAY_NAMES.get(entity, entity))
    return any(re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", answer, re.I) for name in candidates)


def _contains_value(answer: str, value: object) -> bool:
    text = str(value or "").strip()
    if not text:
        return True
    return bool(re.search(rf"(?<![\w.]){re.escape(text)}(?!\w|\.\d)", answer, re.I))


def _answer_checks(answer: str, case: dict, rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {
            "relevance": bool(re.search(r"not available|not present|does not contain|cannot determine|no records|no information", answer, re.I)),
            "required_facts": True,
            "unsupported_names": [],
            "readable": bool(answer.strip()) and len(answer) < 5000,
        }
    check_fields = case["required"]
    missing = []
    for field in check_fields:
        values = {str(row.get(field, "")).strip() for row in rows if row.get(field) is not None}
        if field in {"player", "bowler", "team", "opponent", "date", "result"}:
            if values and not all(_contains_entity(answer, value) for value in values):
                missing.append(field)
        elif field in {"runs", "wickets", "catches", "matches_played", "wins", "losses", "average", "strike_rate"}:
            if values and not all(_contains_value(answer, value) for value in values):
                missing.append(field)
    # A name is considered unsupported only when it appears in the response but
    # neither the gold result nor retrieved evidence contain that player label.
    all_names = set()
    with sqlite3.connect(f"{DB_FILE.resolve().as_uri()}?mode=ro", uri=True) as connection:
        for table, column in (("batters", "player"), ("bowlers", "bowler"), ("fielding_stats", "player")):
            all_names.update(row[0] for row in connection.execute(f'SELECT DISTINCT "{column}" FROM "{table}"'))
    allowed = {
        str(row.get(field, ""))
        for row in rows
        for field in ("player", "bowler", "player_of_match")
    }
    unsupported = [name for name in sorted(all_names) if name not in allowed and re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", answer, re.I)]
    return {
        "relevance": bool(answer.strip()),
        "required_facts": not missing,
        "missing_required_fields": missing,
        "unsupported_names": unsupported,
        "readable": bool(answer.strip()) and len(answer) < 5000 and not re.search(r"\b(let me think|step by step|scratch work)\b", answer, re.I),
    }


def run(live: bool, limit: int, output: Path) -> dict[str, object]:
    frames = {
        "matches": load_matches(),
        "batters": load_batters(),
        "bowlers": load_bowlers(),
        "innings": load_innings(),
        "deliveries": load_deliveries(),
        "fielding_stats": load_fielding_stats(),
        "team_stats": load_team_stats(),
        "match_batting": load_match_batting(),
        "match_bowling": load_match_bowling(),
        "metadata": load_dataset_metadata(),
        "api_tables": load_api_tables(),
    }
    records = []
    for case in LIVE_CASES[:limit]:
        record: dict[str, object] = {
            "category": case["category"], "question": case["question"],
            "expected_intent": case["intent"], "actual_route": _route(case["question"], frames),
            "expected_sources": [case["source"]] if case["source"] else [],
            "expected_rows": _gold_rows(case["gold_sql"]), "gold_sql": case["gold_sql"],
        }
        if not live:
            record["status"] = "not_run_live_mode_disabled"
            records.append(record)
            continue

        captured_sql: list[str] = []
        captured_prompt: list[str] = []
        original_sql = ai_engine.execute_readonly_query
        original_context = ai_engine._context_prompt

        def capture_sql(sql: str) -> str:
            captured_sql.append(sql)
            return original_sql(sql)

        def capture_context(*args: object, **kwargs: object) -> str:
            prompt = original_context(*args, **kwargs)
            captured_prompt.append(prompt)
            return prompt

        ai_engine.execute_readonly_query = capture_sql
        ai_engine._context_prompt = capture_context
        started = time.perf_counter()
        try:
            answer, mode = ai_engine.answer_question(
                case["question"], frames["matches"], frames["batters"], frames["bowlers"],
                innings=frames["innings"] if "innings" in frames else None,
                deliveries=frames["deliveries"] if "deliveries" in frames else None,
                fielding=frames["fielding_stats"], teams=frames["team_stats"],
                match_batting=frames["match_batting"], match_bowling=frames["match_bowling"],
                metadata=frames["metadata"], api_tables=frames["api_tables"],
            )
            evidence = _evidence_sources(captured_prompt[0]) if captured_prompt else []
            sql_sources = sorted(set().union(*(_tables_from_sql(sql) for sql in captured_sql))) if captured_sql else []
            checks = _answer_checks(answer, case, record["expected_rows"])
            expected_present = case["source"] in evidence or case["source"] in sql_sources or not case["source"]
            expected_entities = [
                str(row.get("player") or row.get("bowler") or row.get("team") or "")
                for row in record["expected_rows"]
            ]
            expected_entities = [entity for entity in expected_entities if entity]
            intent_exposed = not record["actual_route"].startswith("ollama_sql_planner")
            record.update({
                "status": "pass" if expected_present and all(checks.get(key, False) for key in ("relevance", "required_facts", "readable")) and not checks.get("unsupported_names") else "fail",
                "actual_response": answer, "mode": mode, "elapsed_seconds": round(time.perf_counter() - started, 2),
                "retrieved_vector_sources": evidence, "executed_sql": captured_sql,
                "sql_sources": sql_sources, "checks": checks,
                "intent_identified_by_deterministic_route": intent_exposed,
                "expected_entities": expected_entities,
                "expected_entities_present": all(_contains_entity(answer, entity) for entity in expected_entities),
                "expected_source_retrieved": expected_present,
            })
        except Exception as error:
            record.update({
                "status": "unavailable" if "ollama" in str(error).casefold() else "error",
                "error": f"{type(error).__name__}: {error}",
                "elapsed_seconds": round(time.perf_counter() - started, 2),
                "executed_sql": captured_sql,
            })
        finally:
            ai_engine.execute_readonly_query = original_sql
            ai_engine._context_prompt = original_context
        records.append(record)

    report = {
        "database": DB_FILE.name,
        "mode": "live_ollama" if live else "preflight_only",
        "model": OllamaClient().model,
        "summary": {
            "total": len(records),
            "passed": sum(record.get("status") == "pass" for record in records),
            "failed": sum(record.get("status") == "fail" for record in records),
            "unavailable": sum(record.get("status") == "unavailable" for record in records),
        },
        "cases": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run questions through Ollama and the full RAG/SQL pipeline.")
    parser.add_argument("--limit", type=int, default=len(LIVE_CASES), help="Number of representative live cases to run.")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "analyst-evaluation.json")
    args = parser.parse_args()
    report = run(args.live, max(1, min(args.limit, len(LIVE_CASES))), args.output)
    print(json.dumps(report["summary"], indent=2))
    print(f"Report written to {args.output}")
    return 1 if report["summary"]["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
