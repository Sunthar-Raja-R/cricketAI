"""Read-only audit and regression checks for Boundary's IPL analyst."""

from __future__ import annotations

import json
import sqlite3
import unittest
from pathlib import Path

import pandas as pd

from cricket_assistant.ai_engine import _stat_leader_query, _stat_leader_request
from cricket_assistant.data_store import DB_FILE
from cricket_assistant.rag_retriever import RagRetriever
from cricket_assistant.sql_agent import execute_readonly_query
from cricket_assistant.team_names import TEAM_ABBREVIATIONS, TEAM_ALIASES
from cricket_assistant.player_names import resolve_player_mentions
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
