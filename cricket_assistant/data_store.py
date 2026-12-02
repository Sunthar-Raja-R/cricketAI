"""SQLite-backed IPL data and persistent vector storage."""
from __future__ import annotations

import sqlite3
import re
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DB_FILE = Path(__import__("os").getenv("DATABASE_PATH", str(DATA_DIR / "boundary.sqlite3")))

MATCH_COLUMNS = ["date", "format", "team", "opponent", "venue", "runs", "wickets", "overs", "run_rate", "result", "player_of_match", "match_id", "stage"]
BATTER_COLUMNS = ["player", "team", "role", "matches", "runs", "average", "strike_rate", "fifties", "hundreds", "innings", "not_outs", "balls_faced", "fours", "sixes", "highest_score"]
BOWLER_COLUMNS = ["bowler", "team", "matches", "innings", "overs", "runs_conceded", "wickets", "economy", "average", "strike_rate", "best_figures", "four_wicket_hauls", "five_wicket_hauls", "balls_bowled"]
INNINGS_COLUMNS = ["match_id", "date", "innings", "batting_team", "bowling_team", "runs", "wickets", "legal_balls", "overs", "run_rate", "fours", "sixes", "extras", "dot_balls"]
DELIVERY_COLUMNS = ["match_id", "date", "innings", "batting_team", "bowling_team", "over", "ball", "batter", "bowler", "non_striker", "batter_runs", "extras", "total_runs", "wides", "noballs", "byes", "legbyes", "penalty", "is_four", "is_six", "wicket_kind", "player_out", "fielders"]
FIELDING_COLUMNS = ["player", "team", "matches", "catches", "stumpings", "run_outs"]
TEAM_STATS_COLUMNS = ["team", "matches_played", "wins", "losses", "ties", "no_results", "points", "runs_scored", "legal_balls_faced", "runs_conceded", "legal_balls_bowled", "nrr_balls_faced", "nrr_balls_bowled", "net_run_rate"]
MATCH_BATTING_COLUMNS = ["match_id", "date", "innings", "team", "opponent", "player", "runs", "balls_faced", "fours", "sixes", "strike_rate", "dismissal"]
MATCH_BOWLING_COLUMNS = ["match_id", "date", "innings", "team", "opponent", "bowler", "overs", "runs_conceded", "wickets", "economy", "dots", "fours_conceded", "sixes_conceded"]
METADATA_COLUMNS = ["season", "source", "retrieved_at", "matches", "first_match", "last_match"]
CHAT_COLUMNS = ["timestamp", "question", "answer", "mode", "conversation_id"]
TABLES = {"matches": MATCH_COLUMNS, "batters": BATTER_COLUMNS, "bowlers": BOWLER_COLUMNS, "innings": INNINGS_COLUMNS, "deliveries": DELIVERY_COLUMNS, "fielding_stats": FIELDING_COLUMNS, "team_stats": TEAM_STATS_COLUMNS, "match_batting": MATCH_BATTING_COLUMNS, "match_bowling": MATCH_BOWLING_COLUMNS, "dataset_metadata": METADATA_COLUMNS, "chat_history": CHAT_COLUMNS}
API_TABLES = {"api_match_info", "api_match_players", "api_deliveries", "api_people", "api_source_metadata"}

def _connect() -> sqlite3.Connection:
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def initialize_database() -> None:
    with _connect() as conn:
        existing_tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        old_batting_tables = [table for table in ("batting_index", "players") if table in existing_tables]
        if "batters" not in existing_tables and old_batting_tables:
            conn.execute(f'ALTER TABLE "{old_batting_tables.pop(0)}" RENAME TO "batters"')
        for old_table in old_batting_tables:
            old_count = conn.execute(f'SELECT COUNT(*) FROM "{old_table}"').fetchone()[0]
            new_count = conn.execute('SELECT COUNT(*) FROM "batters"').fetchone()[0]
            if old_count and not new_count:
                conn.execute(f'INSERT INTO "batters" SELECT * FROM "{old_table}"')
            conn.execute(f'DROP TABLE "{old_table}"')
        for table, columns in TABLES.items():
            definitions = ", ".join(f'"{col}" TEXT' for col in columns)
            conn.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({definitions})')
        conn.execute("CREATE TABLE IF NOT EXISTS chat_conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
        chat_columns = {row[1] for row in conn.execute('PRAGMA table_info("chat_history")')}
        if "conversation_id" not in chat_columns:
            conn.execute("ALTER TABLE chat_history ADD COLUMN conversation_id TEXT")
        conn.execute("UPDATE chat_history SET conversation_id='legacy' WHERE conversation_id IS NULL OR conversation_id=''")
        legacy_bounds = conn.execute("SELECT MIN(timestamp), MAX(timestamp), COUNT(*) FROM chat_history WHERE conversation_id='legacy'").fetchone()
        if legacy_bounds[2]:
            conn.execute(
                "INSERT OR IGNORE INTO chat_conversations (id,title,created_at,updated_at) VALUES ('legacy','Previous conversation',?,?)",
                (legacy_bounds[0], legacy_bounds[1]),
            )
        conn.execute("CREATE TABLE IF NOT EXISTS rag_embeddings (model TEXT NOT NULL, fingerprint TEXT NOT NULL, vectors BLOB NOT NULL, dimensions INTEGER NOT NULL, PRIMARY KEY(model, fingerprint))")
        conn.execute("""CREATE TABLE IF NOT EXISTS rag_embedding_proof (
            model TEXT NOT NULL, fingerprint TEXT NOT NULL, document_index INTEGER NOT NULL,
            source TEXT NOT NULL, document_preview TEXT NOT NULL, dimensions INTEGER NOT NULL,
            vector_preview_json TEXT NOT NULL, vector_norm REAL NOT NULL, created_at TEXT NOT NULL,
            PRIMARY KEY(model, fingerprint, document_index)
        )""")
        conn.execute("CREATE TABLE IF NOT EXISTS player_portraits (player TEXT PRIMARY KEY, team TEXT NOT NULL, image_path TEXT NOT NULL)")
        portrait_columns = {row[1] for row in conn.execute('PRAGMA table_info("player_portraits")')}
        if "image_path" not in portrait_columns:
            legacy_portraits = conn.execute("SELECT player, team, image FROM player_portraits").fetchall()
            portrait_directory = DATA_DIR / "player_portraits"
            portrait_directory.mkdir(parents=True, exist_ok=True)
            conn.execute("CREATE TABLE player_portraits_paths (player TEXT PRIMARY KEY, team TEXT NOT NULL, image_path TEXT NOT NULL)")
            for player, team, image in legacy_portraits:
                if image is None:
                    continue
                safe_name = re.sub(r"[^a-z0-9]+", "-", str(player).casefold()).strip("-") or "player"
                filename = f"{safe_name}-{uuid4().hex[:8]}.jpg"
                image_file = portrait_directory / filename
                image_file.write_bytes(bytes(image))
                relative_path = image_file.relative_to(ROOT_DIR).as_posix()
                conn.execute(
                    "INSERT INTO player_portraits_paths (player,team,image_path) VALUES (?,?,?)",
                    (player, team, relative_path),
                )
            conn.execute("DROP TABLE player_portraits")
            conn.execute("ALTER TABLE player_portraits_paths RENAME TO player_portraits")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_deliveries_match ON deliveries(match_id, innings, over)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_innings_match ON innings(match_id, innings)")
        api_metadata_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='api_source_metadata'"
        ).fetchone()
        api_dataset_loaded = bool(api_metadata_exists and conn.execute(
            "SELECT 1 FROM api_source_metadata LIMIT 1"
        ).fetchone())
        # Keep legacy CSV migration only for databases that have never been synced
        # from the cricket API. Once API provenance exists, SQLite remains API-only.
        for table, columns in TABLES.items():
            if table == "chat_history":
                legacy = DATA_DIR / "chat_history.csv"
                if conn.execute("SELECT COUNT(*) FROM chat_history").fetchone()[0] == 0 and legacy.exists():
                    try:
                        frame = pd.read_csv(legacy)
                        if "conversation_id" not in frame:
                            frame["conversation_id"] = "legacy"
                        if not set(columns).issubset(frame.columns):
                            frame = pd.read_csv(legacy, header=None)
                            if frame.shape[1] == len(columns) - 1:
                                frame.columns = [column for column in columns if column != "conversation_id"]
                                frame["conversation_id"] = "legacy"
                            elif frame.shape[1] == len(columns): frame.columns = columns
                        if set(columns).issubset(frame.columns) and not frame.empty:
                            frame[columns].to_sql("chat_history", conn, if_exists="append", index=False)
                    except (pd.errors.EmptyDataError, pd.errors.ParserError):
                        pass
                continue
            if api_dataset_loaded:
                continue
            legacy = DATA_DIR / f"{table}.csv"
            if table == "batters" and not legacy.exists():
                legacy = DATA_DIR / "players.csv"
            if conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] == 0 and legacy.exists():
                try:
                    frame = pd.read_csv(legacy)
                    if not frame.empty:
                        for col in columns:
                            if col not in frame: frame[col] = pd.NA
                        frame[columns].to_sql(table, conn, if_exists="append", index=False)
                except (pd.errors.EmptyDataError, pd.errors.ParserError):
                    pass

def replace_dataset(tables: dict[str, list[dict]], metadata: list[dict]) -> None:
    initialize_database()
    with _connect() as conn:
        api_synced = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='api_source_metadata'"
        ).fetchone()
        if api_synced and conn.execute("SELECT 1 FROM api_source_metadata LIMIT 1").fetchone():
            raise RuntimeError("This database is API-synced. Refresh it with scripts/sync_ipl_2026_api.py.")
        for table, columns in TABLES.items():
            if table in {"chat_history"}: continue
            conn.execute(f'DELETE FROM "{table}"')
            rows = metadata if table == "dataset_metadata" else tables.get(table, [])
            if rows:
                pd.DataFrame(rows).reindex(columns=columns).to_sql(table, conn, if_exists="append", index=False)
        conn.execute("DELETE FROM rag_embeddings")

def _load(table: str) -> pd.DataFrame:
    initialize_database()
    with _connect() as conn:
        return pd.read_sql_query(f'SELECT * FROM "{table}"', conn)

def _numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in frame: frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0)
    return frame

def load_matches(): return _numeric(_load("matches"), ["runs", "wickets", "overs", "run_rate"])
def load_batters(): return _numeric(_load("batters"), ["matches", "runs", "average", "strike_rate", "fifties", "hundreds", "innings", "not_outs", "balls_faced", "fours", "sixes", "highest_score"])
def load_bowlers(): return _numeric(_load("bowlers"), ["matches", "innings", "runs_conceded", "wickets", "economy", "average", "strike_rate", "four_wicket_hauls", "five_wicket_hauls", "balls_bowled"])
def load_innings(): return _numeric(_load("innings"), ["innings", "runs", "wickets", "legal_balls", "overs", "run_rate", "fours", "sixes", "extras", "dot_balls"])
def load_deliveries(): return _numeric(_load("deliveries"), ["innings", "over", "ball", "batter_runs", "extras", "total_runs", "wides", "noballs", "byes", "legbyes", "penalty", "is_four", "is_six"])
def load_fielding_stats(): return _numeric(_load("fielding_stats"), ["matches", "catches", "stumpings", "run_outs"])
def load_team_stats(): return _numeric(_load("team_stats"), ["matches_played", "wins", "losses", "ties", "no_results", "points", "runs_scored", "legal_balls_faced", "runs_conceded", "legal_balls_bowled", "nrr_balls_faced", "nrr_balls_bowled", "net_run_rate"])
def load_match_batting(): return _numeric(_load("match_batting"), ["innings", "runs", "balls_faced", "fours", "sixes", "strike_rate"])
def load_match_bowling(): return _numeric(_load("match_bowling"), ["innings", "overs", "runs_conceded", "wickets", "economy", "dots", "fours_conceded", "sixes_conceded"])
def load_dataset_metadata(): return _load("dataset_metadata")

def load_player_portraits() -> pd.DataFrame:
    """Load player portrait paths from SQLite."""
    initialize_database()
    with _connect() as conn:
        return pd.read_sql_query(
            "SELECT player, team, image_path "
            "FROM player_portraits ORDER BY player",
            conn,
        )

def insert_missing_player_portraits(rows: list[dict]) -> None:
    """Add portrait paths without overwriting manually selected images."""
    initialize_database()
    with _connect() as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO player_portraits (player,team,image_path) VALUES (:player,:team,:image_path)",
            rows,
        )

def set_player_portrait_path(player: str, image_path: str | Path) -> None:
    """Set a player's image path, preserving absolute paths and normalizing relative paths."""
    initialize_database()
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Player image file does not exist: {path}")
    stored_path = str(path.resolve())
    with _connect() as conn:
        cursor = conn.execute(
            "UPDATE player_portraits SET image_path=? WHERE player=?",
            (stored_path, player),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Player is not in the portrait table: {player}")

def summarize_overs(deliveries: pd.DataFrame) -> pd.DataFrame:
    if deliveries.empty: return pd.DataFrame()
    rows = deliveries.copy()
    rows["legal_ball"] = rows["wides"].eq(0) & rows["noballs"].eq(0)
    rows["dot_ball"] = rows["total_runs"].eq(0) & rows["legal_ball"]
    rows["wicket_count"] = rows["wicket_kind"].fillna("").map(lambda x: sum(k.strip().casefold() != "retired hurt" for k in str(x).split(";") if k.strip()))
    result = rows.groupby(["innings", "batting_team", "bowling_team", "over"], as_index=False, sort=True).agg(runs=("total_runs", "sum"), wickets=("wicket_count", "sum"), legal_balls=("legal_ball", "sum"), dot_balls=("dot_ball", "sum"), fours=("is_four", "sum"), sixes=("is_six", "sum"), extras=("extras", "sum"))
    result["over"] += 1
    return result.rename(columns={"innings":"Innings", "batting_team":"Batting team", "bowling_team":"Bowling team", "over":"Over", "runs":"Runs", "wickets":"Wickets", "legal_balls":"Legal balls", "dot_balls":"Dot balls", "fours":"Fours", "sixes":"Sixes", "extras":"Extras"})

def load_chat_history(conversation_id: str | None = None) -> pd.DataFrame:
    initialize_database()
    with _connect() as conn:
        if conversation_id is None:
            frame = pd.read_sql_query('SELECT timestamp,question,answer,mode,conversation_id FROM "chat_history" ORDER BY timestamp', conn)
        else:
            frame = pd.read_sql_query(
                'SELECT timestamp,question,answer,mode,conversation_id FROM "chat_history" WHERE conversation_id=? ORDER BY timestamp',
                conn, params=(conversation_id,),
            )
    if frame.empty: return pd.DataFrame(columns=CHAT_COLUMNS)
    frame = frame.dropna(subset=["question", "answer"])
    return frame[frame["mode"].fillna("").astype(str).str.contains("IPL 2026", case=False)].reset_index(drop=True)

def load_chat_conversations() -> pd.DataFrame:
    initialize_database()
    with _connect() as conn:
        return pd.read_sql_query(
            "SELECT id,title,created_at,updated_at FROM chat_conversations ORDER BY updated_at DESC", conn
        )

def create_chat_conversation() -> str:
    initialize_database()
    conversation_id = uuid4().hex
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute(
            "INSERT INTO chat_conversations (id,title,created_at,updated_at) VALUES (?,?,?,?)",
            (conversation_id, "New chat", now, now),
        )
    return conversation_id

def append_chat(question: str, answer: str, mode: str, conversation_id: str) -> None:
    initialize_database()
    with _connect() as conn:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        conn.execute(
            "INSERT INTO chat_history (timestamp,question,answer,mode,conversation_id) VALUES (?,?,?,?,?)",
            (now, question, answer, mode, conversation_id),
        )
        conn.execute(
            "UPDATE chat_conversations SET title=CASE WHEN title='New chat' THEN ? ELSE title END, updated_at=? WHERE id=?",
            (question.strip()[:56] or "New chat", now, conversation_id),
        )

def clear_chat_history(conversation_id: str | None = None) -> None:
    initialize_database()
    with _connect() as conn:
        if conversation_id is None:
            conn.execute("DELETE FROM chat_history")
            conn.execute("DELETE FROM chat_conversations")
        else:
            conn.execute("DELETE FROM chat_history WHERE conversation_id=?", (conversation_id,))
            conn.execute(
                "UPDATE chat_conversations SET title='New chat', updated_at=? WHERE id=?",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), conversation_id),
            )

def load_cached_vectors(model: str, fingerprint: str):
    initialize_database()
    with _connect() as conn:
        row = conn.execute("SELECT vectors, dimensions FROM rag_embeddings WHERE model=? AND fingerprint=?", (model, fingerprint)).fetchone()
    if not row: return None
    import numpy as np
    return np.frombuffer(row[0], dtype=np.float32).reshape(-1, row[1]).copy()

def save_cached_vectors(model: str, fingerprint: str, vectors) -> None:
    initialize_database()
    import numpy as np
    matrix = np.asarray(vectors, dtype=np.float32)
    with _connect() as conn:
        conn.execute("INSERT OR REPLACE INTO rag_embeddings VALUES (?, ?, ?, ?)", (model, fingerprint, matrix.tobytes(), matrix.shape[1]))

def save_embedding_proof(model: str, fingerprint: str, vectors, documents) -> None:
    """Save readable source and vector samples alongside the compact vector cache."""
    initialize_database()
    import numpy as np
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) != len(documents):
        raise ValueError("Embedding matrix and source document counts do not match.")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for index, (source, text) in enumerate(documents):
        vector = matrix[index]
        rows.append((
            model, fingerprint, index, str(source), str(text)[:500], int(matrix.shape[1]),
            json.dumps(vector[:12].astype(float).tolist()), float(np.linalg.norm(vector)), now,
        ))
    with _connect() as conn:
        existing_count = conn.execute(
            "SELECT COUNT(*) FROM rag_embedding_proof WHERE model=? AND fingerprint=?",
            (model, fingerprint),
        ).fetchone()[0]
        if existing_count == len(rows):
            return
        conn.execute("DELETE FROM rag_embedding_proof WHERE model=? AND fingerprint=?", (model, fingerprint))
        conn.executemany(
            "INSERT INTO rag_embedding_proof (model,fingerprint,document_index,source,document_preview,dimensions,vector_preview_json,vector_norm,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            rows,
        )

def replace_api_dataset(
    tables: dict[str, pd.DataFrame],
    source_metadata: dict[str, object],
    derived_tables: dict[str, list[dict]],
) -> None:
    """Atomically replace API source data and its dashboard-ready aggregates."""
    if set(tables) != API_TABLES - {"api_source_metadata"}:
        raise ValueError("Unexpected API source table set.")
    expected_derived = set(TABLES) - {"chat_history"}
    if set(derived_tables) != expected_derived:
        raise ValueError("Unexpected derived dashboard table set.")
    initialize_database()
    with _connect() as conn:
        for table, frame in tables.items():
            frame.to_sql(table, conn, if_exists="replace", index=False)
        pd.DataFrame([source_metadata]).to_sql("api_source_metadata", conn, if_exists="replace", index=False)
        for table, columns in TABLES.items():
            if table == "chat_history":
                continue
            conn.execute(f'DELETE FROM "{table}"')
            rows = derived_tables[table]
            if rows:
                pd.DataFrame(rows).reindex(columns=columns).to_sql(table, conn, if_exists="append", index=False)
        conn.execute("DELETE FROM rag_embeddings")
        conn.execute("DELETE FROM rag_embedding_proof")

def load_api_tables() -> dict[str, pd.DataFrame]:
    initialize_database()
    with _connect() as conn:
        existing = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        tables = {
            table.removeprefix("api_"): pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
            for table in sorted(API_TABLES)
            if table in existing and table != "api_source_metadata"
        }
        if "api_source_metadata" in existing:
            tables["source_metadata"] = pd.read_sql_query('SELECT * FROM "api_source_metadata"', conn)
        return tables
