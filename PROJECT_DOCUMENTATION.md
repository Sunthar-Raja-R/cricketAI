# Boundary IPL Cricket Intelligence

## Architecture

Boundary uses SQLite as its source of truth and a retrieval-augmented generation pipeline for analyst responses. The Streamlit dashboard reads the SQL tables through `cricket_assistant/data_store.py`. The API importer fetches IPL 2026 data from TigZig's free cricket data API, stores the source tables in `data/boundary.sqlite3`, and atomically rebuilds dashboard aggregates from those API tables.

The schema includes `matches`, `innings`, `deliveries`, `batters`, `bowlers`, `match_batting`, `match_bowling`, `fielding_stats`, `team_stats`, `dataset_metadata`, `chat_history`, `rag_embeddings`, and API source tables `api_deliveries`, `api_match_info`, `api_match_players`, `api_people`, and `api_source_metadata`. The dashboard labels the `batters` table as **Batting Index**. Delivery and innings lookup indexes cover match and over filters. SQLite is built into Python, so no separate database server is needed. `DATABASE_PATH` can point at another SQLite database. Existing databases migrate their `batting_index` or legacy `players` table to `batters` automatically.

## RAG flow

1. API-synced SQLite rows are converted into evidence documents; ball-by-ball deliveries are grouped by match, innings, and over. Team aliases and conservative fuzzy matching resolve common name variants and typos. Exact roster, per-team batting leaderboard, player-stat, standings, low-scoring match, comparison, and scoped match requests filter or rank these rows directly before generation. Match scorecards aggregate the stored innings totals for low-score comparisons.
2. Broad questions use Gemini's `gemini-embedding-001` (configurable with `GEMINI_EMBEDDING_MODEL`) to embed the corpus and question. Dense vector ranking is combined with keyword ranking. Exact structured requests skip embedding calls when their database filters can select the relevant evidence directly.
3. Cached corpus vectors are stored in `rag_embeddings`, keyed by model and a content fingerprint. A changed corpus produces a new fingerprint and embedding set.
4. Exact match ID, date, innings, and over constraints narrow candidates when present. Reciprocal-rank fusion combines vector and keyword results for broad questions. If the embedding API is rate-limited, keyword retrieval can still supply records to Gemini.
5. Only retrieved database evidence is factual input to Gemini. Recent conversation is used only to resolve vague follow-up references; it is not factual evidence. The model is instructed to avoid unsupported facts and to state when evidence is absent.

Generation uses `GEMINI_MODEL` (default `gemini-3.5-flash-lite`) and `GEMINI_API_KEY`. Timeouts are configured with `GEMINI_TIMEOUT_MS`. Failed requests are not saved as answers; a daily quota error links to Google AI Studio usage and limits. Code changes cannot replenish an exhausted Google project quota. The model is prompted to give evidence-based leaderboards, comparisons, match summaries, and conditional tactical suggestions. This improves retrieval and prompting; it does not fine-tune or train Gemini.

Analyst conversations are stored separately in SQLite. The **New chat** action creates a fresh thread, the conversation picker reopens saved threads, and **Clear chat** removes only the selected thread's messages.

## Data and migration

Run `python scripts/sync_ipl_2026_api.py` to fetch the free, no-key TigZig API tables and store their IPL 2026 slice in SQLite. TigZig refreshes twice daily, derives its data from Cricsheet, and publishes it under ODC-BY 1.0; the importer saves attribution and sync provenance. Use `--dry-run` to validate a download without changing the database. API table replacement and aggregate rebuild clear stale vector cache entries. Existing CSV datasets may be migrated only before API provenance is present; once synced, startup skips CSV migration and the legacy importer cannot overwrite API data.

Cricsheet records are source-derived and may differ from official IPL totals after score corrections. The data is not live and does not provide injury, pitch, toss, or availability information.

## Run

```powershell
python -m pip install -r requirements.txt
python scripts/import_ipl_2026.py
streamlit run app.py
```
