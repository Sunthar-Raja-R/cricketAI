"""Read-only audit and regression checks for Boundary's IPL analyst."""

from __future__ import annotations

import json
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from cricket_assistant.ai_engine import (
    _known_unavailable_data_response,
    _match_summary_date,
    _match_summary_query,
    _playoff_stage_query,
    _playoff_stage_request,
    _player_comparison_queries,
    _player_comparison_request,
    _render_match_summary,
    _render_playoff_match,
    _render_player_comparison,
    _render_team_roster,
    _render_team_comparison,
    _stat_leader_query,
    _stat_leader_request,
    _team_roster_query,
    _team_roster_request,
    _team_comparison_query,
    _team_comparison_request,
    _team_season_summary_request,
    answer_question,
)
from cricket_assistant.data_store import DB_FILE
from cricket_assistant.rag_retriever import RagRetriever
from cricket_assistant.sql_agent import execute_readonly_query
from cricket_assistant.team_names import TEAM_ABBREVIATIONS, TEAM_ALIASES
from cricket_assistant.player_names import PLAYER_DISPLAY_NAMES, resolve_player_mentions
from scripts.evaluate_analyst import _contains_value


ROOT = Path(__file__).resolve().parents[1]
QUESTION_BANK = json.loads((ROOT / "tests" / "analyst_question_bank.json").read_text(encoding="utf-8"))
TABLES = (
    "matches", "innings", "deliveries", "batters", "bowlers", "fielding_stats",
    "team_stats", "match_batting", "match_bowling",
)


def _read_only_connection() -> sqlite3.Connection:
    return sqlite3.connect(f"{DB_FILE.resolve().as_uri()}?mode=ro", uri=True)


def _frames() -> dict[str, pd.DataFrame]:
    with _read_only_connection() as connection:
        return {
            table: pd.read_sql_query(f'SELECT * FROM "{table}"', connection)
            for table in TABLES
        }


class AnalystAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frames = _frames()
        cls.retriever = RagRetriever({
            "matches": cls.frames["matches"],
            "innings": cls.frames["innings"],
            "deliveries": cls.frames["deliveries"],
            "batters": cls.frames["batters"],
            "bowlers": cls.frames["bowlers"],
            "fielding_stats": cls.frames["fielding_stats"],
            "team_stats": cls.frames["team_stats"],
            "match_batting": cls.frames["match_batting"],
            "match_bowling": cls.frames["match_bowling"],
        })

    def test_question_bank_covers_required_domains(self) -> None:
        categories = {case["category"] for case in QUESTION_BANK}
        self.assertTrue({"batter", "bowler", "fielder", "team", "match", "statistical"}.issubset(categories))
        for category in ("batter", "bowler", "fielder", "team", "match", "statistical"):
            self.assertGreaterEqual(sum(case["category"] == category for case in QUESTION_BANK), 5)
        self.assertGreaterEqual(len(QUESTION_BANK), 50)

    def test_database_has_expected_source_tables(self) -> None:
        self.assertEqual(len(self.frames["matches"]), 74)
        self.assertGreater(len(self.frames["deliveries"]), 10_000)
        self.assertEqual(len(self.frames["team_stats"]), 10)
        self.assertFalse(self.frames["batters"].empty)
        self.assertFalse(self.frames["bowlers"].empty)
        self.assertFalse(self.frames["fielding_stats"].empty)

    def test_sql_executor_accepts_select_and_rejects_writes(self) -> None:
        before = execute_readonly_query("SELECT COUNT(*) AS count FROM matches")
        self.assertEqual(json.loads(before)["rows"][0]["count"], len(self.frames["matches"]))
        rejected = json.loads(execute_readonly_query("DELETE FROM matches"))
        self.assertIn("error", rejected)
        after = execute_readonly_query("SELECT COUNT(*) AS count FROM matches")
        self.assertEqual(json.loads(after)["rows"][0]["count"], len(self.frames["matches"]))

    def test_numeric_answer_check_accepts_sentence_punctuation(self) -> None:
        self.assertTrue(_contains_value("The leader scored 521.0.", 521.0))
        self.assertFalse(_contains_value("The leader scored 521.01 runs.", 521.0))

    def test_standard_season_rankings_use_the_metric_owner_table(self) -> None:
        cases = {
            "Who scored the most runs?": ("batters", "runs"),
            "Who has the highest batting average?": ("batters", "average"),
            "Who has the best strike rate?": ("batters", "strike_rate"),
            "Who scored the most sixes?": ("batters", "sixes"),
            "Who took the most wickets?": ("bowlers", "wickets"),
            "Who has the best economy rate?": ("bowlers", "economy"),
            "Who has the best bowling average?": ("bowlers", "average"),
            "Who took the most catches?": ("fielding_stats", "catches"),
            "Who has the most stumpings?": ("fielding_stats", "stumpings"),
            "Which team scored the most runs?": ("team_stats", "runs_scored"),
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                actual = _stat_leader_request(
                    question, self.frames["batters"], self.frames["bowlers"],
                    self.frames["fielding_stats"], self.frames["team_stats"],
                )
                self.assertIsNotNone(actual)
                self.assertEqual((actual[0], actual[1]), expected)

    def test_boundary_leader_is_not_confused_with_runs(self) -> None:
        actual = _stat_leader_request(
            "Who scored the most boundaries?", self.frames["batters"], self.frames["bowlers"],
            self.frames["fielding_stats"], self.frames["team_stats"],
        )
        self.assertIsNotNone(actual)
        self.assertEqual((actual[0], actual[1]), ("batters", "boundaries"))
        result = json.loads(_stat_leader_query(actual))
        self.assertNotIn("error", result)
        with _read_only_connection() as connection:
            expected = connection.execute(
                "SELECT player,CAST(fours AS REAL)+CAST(sixes AS REAL) AS boundaries "
                "FROM batters ORDER BY boundaries DESC LIMIT 1"
            ).fetchone()
        self.assertEqual(result["rows"][0]["player"], expected[0])
        self.assertEqual(result["rows"][0]["boundaries"], expected[1])

    def test_powerplay_ranking_is_scoped_to_deliveries(self) -> None:
        query = "Who scored the most runs in powerplay?"
        retrieved = self.retriever.retrieve(query)
        self.assertTrue(retrieved)
        self.assertEqual({document.source for document in retrieved}, {"deliveries"})
        self.assertTrue(all(int(document.row.get("over", -1)) < 6 for document in retrieved))
        request = _stat_leader_request(
            query, self.frames["batters"], self.frames["bowlers"],
            self.frames["fielding_stats"], self.frames["team_stats"],
        )
        self.assertIsNotNone(request)
        self.assertEqual((request[0], request[1]), ("phase_batters", "runs"))
        result = json.loads(_stat_leader_query(request))
        self.assertNotIn("error", result)
        with _read_only_connection() as connection:
            expected = connection.execute(
                "SELECT batter,SUM(CAST(batter_runs AS REAL)) AS runs FROM deliveries "
                "WHERE CAST(over AS INTEGER)<6 GROUP BY batter ORDER BY runs DESC LIMIT 1"
            ).fetchone()
        self.assertEqual(result["rows"][0]["player"], expected[0])
        self.assertEqual(result["rows"][0]["runs"], expected[1])

    def test_fuzzy_player_alias_resolves_without_guessing_ambiguous_names(self) -> None:
        candidates = set(self.frames["batters"]["player"].dropna().astype(str))
        self.assertEqual(resolve_player_mentions("Virat Kohli", candidates), ["V Kohli"])
        self.assertEqual(resolve_player_mentions("Virat Kholi", candidates), ["V Kohli"])
        ambiguous = set(self.frames["fielding_stats"]["player"].dropna().astype(str))
        self.assertEqual(resolve_player_mentions("Sharma", ambiguous), [])

    def test_team_codes_and_common_typos_resolve_to_canonical_team(self) -> None:
        teams = list(TEAM_ABBREVIATIONS)
        for alias, expected in (("CSK", "Chennai Super Kings"), ("Bengalruu", "Royal Challengers Bengaluru"), ("Punjab", "Punjab Kings")):
            with self.subTest(alias=alias):
                matches = [team for team in teams if RagRetriever._team_mentioned(alias, team)]
                self.assertEqual(matches, [expected])

    def test_team_player_list_uses_participant_records_not_season_summary(self) -> None:
        question = "list all the players of team RCB"
        team = _team_roster_request(question, self.frames["matches"])
        self.assertEqual(team, "Royal Challengers Bengaluru")
        self.assertIsNone(_team_season_summary_request(question, self.frames["matches"]))

        result = json.loads(_team_roster_query(team))
        self.assertNotIn("error", result)
        expected = set()
        for table, column in (
            ("batters", "player"),
            ("bowlers", "bowler"),
            ("fielding_stats", "player"),
        ):
            expected.update(
                self.frames[table].loc[
                    self.frames[table]["team"].eq(team), column
                ].dropna().astype(str)
            )
        self.assertEqual({row["player"] for row in result["rows"]}, expected)

        answer = _render_team_roster(json.dumps(result), team)
        listed = answer.split(": ", 1)[1].split(". This is not", 1)[0].split(", ")
        expected_display_names = {PLAYER_DISPLAY_NAMES.get(name, name) for name in expected}
        self.assertEqual(set(listed), expected_display_names)
        self.assertIn("not a full official contracted-squad list", answer)

        class StubClient:
            model = "test-model"
            embedding_model = "test-embedding"

        with (
            patch("cricket_assistant.ai_engine.OllamaClient", return_value=StubClient()),
            patch("cricket_assistant.ai_engine._context_prompt", return_value="retrieved evidence"),
        ):
            actual_answer, _ = answer_question(
                question,
                self.frames["matches"],
                self.frames["batters"],
                self.frames["bowlers"],
                fielding=self.frames["fielding_stats"],
                teams=self.frames["team_stats"],
            )
        self.assertEqual(actual_answer, answer)

    def test_team_comparison_returns_complete_season_records(self) -> None:
        question = "Compare RCB and CSK's IPL 2026 season records."
        teams = _team_comparison_request(question, self.frames["team_stats"])
        self.assertEqual(
            teams,
            ["Chennai Super Kings", "Royal Challengers Bengaluru"],
        )
        answer = _render_team_comparison(_team_comparison_query(teams), teams)
        self.assertIn("Chennai Super Kings: 14 matches, 6 wins, 8 losses", answer)
        self.assertIn("Royal Challengers Bengaluru: 14 matches, 9 wins, 5 losses", answer)
        self.assertIn("18 points", answer)
        self.assertIn("net run rate 0.794", answer)

    def test_match_summary_includes_exact_result_and_both_innings(self) -> None:
        question = "What happened in the match on 2026-05-15?"
        date = _match_summary_date(question)
        self.assertEqual(date, "2026-05-15")
        answer = _render_match_summary(_match_summary_query(date), date)
        self.assertIn("Lucknow Super Giants won by 7 wickets", answer)
        self.assertIn("Chennai Super Kings 187/5 (20.0 overs)", answer)
        self.assertIn("Lucknow Super Giants 188/3 (16.4 overs)", answer)

    def test_playoff_final_request_uses_exact_final_and_scorecard(self) -> None:
        question = "tell me about match statistics of Playoffs-final match of ipl2026"
        stage = _playoff_stage_request(question, self.frames["matches"])
        self.assertEqual(stage, "Final")

        result = _playoff_stage_query(stage)
        answer = _render_playoff_match(result, stage)
        self.assertIn("2026-05-31", answer)
        self.assertIn("Gujarat Titans vs Royal Challengers Bengaluru", answer)
        self.assertIn("Royal Challengers Bengaluru won by 5 wickets", answer)
        self.assertNotIn("Mumbai Indians", answer)
        self.assertNotIn("Chennai Super Kings", answer)

        class StubClient:
            model = "test-model"
            embedding_model = "test-embedding"

        with (
            patch("cricket_assistant.ai_engine.OllamaClient", return_value=StubClient()),
            patch("cricket_assistant.ai_engine._context_prompt", return_value="retrieved evidence"),
        ):
            actual_answer, _ = answer_question(
                question,
                self.frames["matches"],
                self.frames["batters"],
                self.frames["bowlers"],
                innings=self.frames["innings"],
                fielding=self.frames["fielding_stats"],
                teams=self.frames["team_stats"],
                match_batting=self.frames["match_batting"],
                match_bowling=self.frames["match_bowling"],
            )
        self.assertIn("Gujarat Titans vs Royal Challengers Bengaluru", actual_answer)
        self.assertIn("2026-05-31", actual_answer)
        self.assertIn("Royal Challengers Bengaluru won by 5 wickets", actual_answer)
        self.assertIn("### Batting scorecard", actual_answer)
        self.assertNotIn("Mumbai Indians", actual_answer)
        self.assertNotIn("Chennai Super Kings", actual_answer)

    def test_known_unavailable_data_is_reported_without_model_lookup(self) -> None:
        question = "What was the exact pitch moisture before the match on 2026-05-15?"
        answer = _known_unavailable_data_response(question)
        self.assertIsNotNone(answer)
        self.assertIn("not available", answer)

    def test_player_comparison_retrieves_both_entities_and_domains(self) -> None:
        retrieved = self.retriever.retrieve("Compare Virat Kohli and Shubman Gill")
        people = {
            str(document.row.get(column, ""))
            for document in retrieved
            for column in ("player", "bowler", "batter")
        }
        self.assertIn("V Kohli", people)
        self.assertIn("Shubman Gill", people)
        self.assertTrue({"batters", "fielding_stats", "match_batting"}.issubset({d.source for d in retrieved}))

    def test_batting_comparison_uses_exact_database_rows(self) -> None:
        question = "Compare Virat Kohli and Shubman Gill's batting statistics."
        request = _player_comparison_request(
            question,
            (self.frames["batters"], ("player",)),
            (self.frames["bowlers"], ("bowler",)),
            (self.frames["fielding_stats"], ("player",)),
            (self.frames["match_batting"], ("player",)),
            (self.frames["match_bowling"], ("bowler",)),
        )
        self.assertIsNotNone(request)
        players, sources = request
        self.assertEqual(sources, ["batters"])
        answer = _render_player_comparison(
            _player_comparison_queries(players, sources), players, sources
        )
        self.assertIn("Shubman Gill", answer)
        self.assertIn("732 runs", answer)
        self.assertIn("average 45.75", answer)
        self.assertIn("Virat Kohli", answer)
        self.assertIn("675 runs", answer)
        self.assertIn("average 56.25", answer)

        class StubClient:
            model = "test-model"
            embedding_model = "test-embedding"

        with (
            patch("cricket_assistant.ai_engine.OllamaClient", return_value=StubClient()),
            patch("cricket_assistant.ai_engine._context_prompt", return_value="retrieved evidence"),
        ):
            actual_answer, _ = answer_question(
                question,
                self.frames["matches"],
                self.frames["batters"],
                self.frames["bowlers"],
                fielding=self.frames["fielding_stats"],
                teams=self.frames["team_stats"],
                match_batting=self.frames["match_batting"],
                match_bowling=self.frames["match_bowling"],
            )
        self.assertEqual(actual_answer, answer)

    def test_cross_role_comparison_retrieves_both_players_where_available(self) -> None:
        retrieved = self.retriever.retrieve("Compare Virat Kohli and Jasprit Bumrah across available roles")
        sources = {document.source for document in retrieved}
        people = {
            str(document.row.get(column, ""))
            for document in retrieved
            for column in ("player", "bowler", "batter")
        }
        self.assertIn("V Kohli", people)
        self.assertIn("JJ Bumrah", people)
        self.assertTrue({"batters", "bowlers", "fielding_stats"}.issubset(sources))

    def test_match_date_scope_retrieves_the_correct_fixture(self) -> None:
        retrieved = self.retriever.retrieve("What happened on 2026-05-15?")
        match_rows = [document.row for document in retrieved if document.source == "matches"]
        self.assertTrue(match_rows)
        self.assertTrue(all(str(row.get("date", "")).startswith("2026-05-15") for row in match_rows))

    def test_aggregate_statistics_reconcile_to_source_deliveries(self) -> None:
        with _read_only_connection() as connection:
            mismatch = connection.execute(
                "SELECT COUNT(*) FROM innings i WHERE CAST(i.runs AS INTEGER) != "
                "(SELECT COALESCE(SUM(CAST(d.total_runs AS INTEGER)),0) FROM deliveries d "
                "WHERE d.match_id=i.match_id AND CAST(d.innings AS INTEGER)=CAST(i.innings AS INTEGER))"
            ).fetchone()[0]
            self.assertEqual(mismatch, 0)
            kohli = connection.execute(
                "SELECT runs, balls_faced, strike_rate FROM batters WHERE player='V Kohli'"
            ).fetchone()
            self.assertIsNotNone(kohli)
            expected_rate = round(int(kohli[0]) * 100 / int(kohli[1]), 2)
            self.assertAlmostEqual(float(kohli[2]), expected_rate, places=2)

    def test_season_batter_average_matches_dismissal_denominator(self) -> None:
        with _read_only_connection() as connection:
            rows = connection.execute(
                "SELECT b.player,b.average,SUM(CAST(mb.runs AS REAL)), "
                "SUM(CASE WHEN mb.dismissal IS NOT NULL AND trim(mb.dismissal)<>'' THEN 1 ELSE 0 END) "
                "FROM batters b JOIN match_batting mb ON mb.player=b.player AND mb.team=b.team "
                "GROUP BY b.player,b.team,b.average"
            ).fetchall()
        for player, average, runs, dismissals in rows:
            if dismissals:
                self.assertAlmostEqual(float(average), round(float(runs) / dismissals, 2), places=2, msg=player)

    def test_database_provenance_is_reported_not_assumed(self) -> None:
        with _read_only_connection() as connection:
            metadata = connection.execute("SELECT source,matches FROM dataset_metadata LIMIT 1").fetchone()
            api_metadata = connection.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='api_source_metadata'"
            ).fetchone()[0]
        self.assertIsNotNone(metadata)
        self.assertEqual(int(metadata[1]), len(self.frames["matches"]))
        self.assertGreaterEqual(api_metadata, 0)


if __name__ == "__main__":
    unittest.main()
