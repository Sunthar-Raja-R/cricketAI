"""Import IPL 2026 source tables from TigZig's free, no-key cricket API."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import urllib.request
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cricket_assistant.data_store import replace_api_dataset
from scripts.import_ipl_2026 import build_tables

BASE_URL = "https://api.tigzig.com/cricket/v1"
SEASON = "2026"
USER_AGENT = "BoundaryCricketResearch/1.0"


def _get(url: str, timeout: int = 90) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _read_gzip_csv(filename: str) -> pd.DataFrame:
    url = f"{BASE_URL}/download/{filename}"
    content = _get(url)
    try:
        return pd.read_csv(BytesIO(content), compression="gzip", low_memory=False)
    except (OSError, EOFError) as error:
        raise RuntimeError(f"The cricket API returned an invalid gzip dataset: {filename}") from error


def _value(value: object) -> str:
    return "" if pd.isna(value) else str(value)


def _integer(value: object) -> int:
    return 0 if pd.isna(value) or value == "" else int(float(value))


def _source_matches(
    matches: pd.DataFrame, appearances: pd.DataFrame, deliveries: pd.DataFrame
) -> list[tuple[str, dict]]:
    """Adapt the API's Cricsheet-shaped tables to the existing stat aggregator."""
    result: list[tuple[str, dict]] = []
    for _, match in matches.sort_values("start_date").iterrows():
        match_id = str(match["match_id"])
        match_appearances = appearances[appearances["match_id"].astype(str).eq(match_id)]
        team_players: dict[str, list[str]] = {}
        for team, rows in match_appearances.groupby("team", dropna=True):
            team_players[str(team)] = sorted(set(rows["person_name"].dropna().astype(str)))

        match_deliveries = deliveries[deliveries["match_id"].astype(str).eq(match_id)]
        innings_list: list[dict] = []
        for innings_number, innings_rows in match_deliveries.groupby("innings", sort=True):
            batting_team = str(innings_rows.iloc[0]["batting_team"])
            overs: list[dict] = []
            for over_number, over_rows in innings_rows.groupby("over_no", sort=True):
                balls: list[dict] = []
                for _, row in over_rows.sort_values("delivery_in_over").iterrows():
                    batter_runs = _integer(row.get("runs_off_bat", 0))
                    extras = {
                        key: _integer(row.get(key, 0))
                        for key in ("wides", "noballs", "byes", "legbyes", "penalty")
                        if _integer(row.get(key, 0))
                    }
                    wickets = []
                    for kind_field, player_field in (("wicket_type", "player_dismissed"), ("other_wicket_type", "other_player_dismissed")):
                        kind = _value(row.get(kind_field, ""))
                        if kind:
                            fielders = [
                                _value(row.get(field))
                                for field in ("fielder_1", "fielder_2", "fielder_3")
                                if _value(row.get(field, ""))
                            ]
                            wickets.append({"kind": kind, "player_out": _value(row.get(player_field, "")), "fielders": fielders})
                    balls.append({
                        "batter": _value(row.get("striker", "")),
                        "bowler": _value(row.get("bowler", "")),
                        "non_striker": _value(row.get("non_striker", "")),
                        "runs": {"batter": batter_runs, "total": batter_runs + _integer(row.get("extras", 0))},
                        "extras": extras,
                        "wickets": wickets,
                    })
                overs.append({"over": _integer(over_number), "deliveries": balls})
            innings_list.append({"team": batting_team, "overs": overs})

        teams = [str(match.get("team1", "")), str(match.get("team2", ""))]
        teams = [team for team in teams if team]
        outcome: dict[str, object] = {}
        winner = _value(match.get("winner", ""))
        if winner:
            outcome["winner"] = winner
            if not pd.isna(match.get("winner_runs")):
                outcome["by"] = {"runs": _integer(match["winner_runs"])}
            elif not pd.isna(match.get("winner_wickets")):
                outcome["by"] = {"wickets": _integer(match["winner_wickets"])}
        else:
            outcome_value = _value(match.get("outcome", "")).casefold()
            if outcome_value:
                outcome["result"] = outcome_value

        match_number = match.get("match_number")
        info = {
            "dates": [_value(match.get("start_date", ""))],
            "teams": teams,
            "players": team_players,
            "venue": _value(match.get("venue", "")),
            "event": {"match_number": None if pd.isna(match_number) else match_number},
            "player_of_match": [
                _value(match.get(field, "")) for field in ("player_of_match1", "player_of_match2")
                if _value(match.get(field, ""))
            ],
            "outcome": outcome,
            "overs": _integer(match.get("overs", 20)) or 20,
        }
        result.append((match_id, {"info": info, "innings": innings_list}))
    return result


def download_season() -> tuple[dict[str, pd.DataFrame], dict[str, object], dict[str, list[dict]]]:
    manifest = json.loads(_get(f"{BASE_URL}/downloads/manifest").decode("utf-8"))
    deliveries_all = _read_gzip_csv("ball_by_ball_ipl.csv.gz")
    matches_all = _read_gzip_csv("match_info.csv.gz")
    players_all = _read_gzip_csv("match_players.csv.gz")
    people_all = _read_gzip_csv("people.csv.gz")

    for frame, required, label in (
        (deliveries_all, {"match_id", "season"}, "IPL deliveries"),
        (matches_all, {"match_id", "season", "match_type"}, "match information"),
        (players_all, {"match_id", "person_name", "team"}, "match players"),
        (people_all, {"identifier", "name"}, "player register"),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise RuntimeError(f"The cricket API {label} dataset is missing required columns: {', '.join(sorted(missing))}")

    deliveries = deliveries_all[deliveries_all["season"].astype(str).eq(SEASON)].copy()
    matches = matches_all[
        matches_all["season"].astype(str).eq(SEASON)
        & matches_all["match_type"].astype(str).str.casefold().eq("ipl")
    ].copy()
    if deliveries.empty or matches.empty:
        raise RuntimeError(f"The cricket API returned no IPL {SEASON} match data; the database was not changed.")

    match_ids = set(matches["match_id"].astype(str))
    players = players_all[players_all["match_id"].astype(str).isin(match_ids)].copy()
    identifiers = set(players["identifier"].dropna().astype(str))
    people = people_all[people_all["identifier"].astype(str).isin(identifiers)].copy()

    tables = {
        "api_deliveries": deliveries.reset_index(drop=True),
        "api_match_info": matches.reset_index(drop=True),
        "api_match_players": players.reset_index(drop=True),
        "api_people": people.reset_index(drop=True),
    }
    metadata = {
        "season": SEASON,
        "provider": "TigZig Cricket Database API",
        "source": "Cricsheet",
        "api_url": "https://api.tigzig.com/cricket/v1/download/",
        "manifest_generated_at": manifest.get("generated_at", ""),
        "source_data_as_of": manifest.get("data_as_of", ""),
        "license": manifest.get("license", "ODC-BY-1.0"),
        "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "matches": len(matches),
        "deliveries": len(deliveries),
        "match_player_rows": len(players),
        "people_rows": len(people),
    }
    derived = build_tables(_source_matches(matches, players, deliveries))
    api_metadata = {
        "season": SEASON,
        "source": "TigZig Cricket API · Cricsheet ODC-BY-1.0",
        "retrieved_at": metadata["synced_at"],
        "matches": len(matches),
        "first_match": str(matches["start_date"].min()),
        "last_match": str(matches["start_date"].max()),
    }
    derived["dataset_metadata"] = [api_metadata]
    return tables, metadata, derived


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh IPL 2026 cricket source data from TigZig into SQLite.")
    parser.add_argument("--dry-run", action="store_true", help="Download and validate the source without changing SQLite.")
    args = parser.parse_args()
    tables, metadata, derived = download_season()
    if not args.dry_run:
        replace_api_dataset(tables, metadata, derived)
    action = "Validated" if args.dry_run else "Imported"
    print(
        f"{action} IPL {SEASON}: {metadata['matches']} matches, "
        f"{metadata['deliveries']} deliveries, {metadata['match_player_rows']} player appearances."
    )
    print(f"Source manifest generated: {metadata['manifest_generated_at']} · licence {metadata['license']}")


if __name__ == "__main__":
    main()
