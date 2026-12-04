# Boundary IPL Cricket Intelligence

## Architecture

Boundary uses SQLite as its source of truth and a retrieval-augmented generation pipeline for analyst responses. The Streamlit dashboard reads the SQL tables through `cricket_assistant/data_store.py`. The API importer fetches IPL 2026 data from TigZig's free cricket data API, stores the source tables in `data/boundary.sqlite3`, and atomically rebuilds dashboard aggregates from those API tables.

The schema includes `matches`, `innings`, `deliveries`, `batters`, `bowlers`, `match_batting`, `match_bowling`, `fielding_stats`, `team_stats`, `dataset_metadata`, `chat_history`, `rag_embeddings`, and API source tables `api_deliveries`, `api_match_info`, `api_match_players`, `api_people`, and `api_source_metadata`. The dashboard labels the `batters` table as **Batting Index**. Delivery and innings lookup indexes cover match and over filters. SQLite is built into Python, so no separate database server is needed. `DATABASE_PATH` can point at another SQLite database. Existing databases migrate their `batting_index` or legacy `players` table to `batters` automatically.

## Local hybrid RAG flow

1. API-synced SQLite rows are converted into evidence documents; ball-by-ball deliveries are grouped by match, innings, and over. Team aliases and conservative fuzzy matching resolve common name variants and typos. Explicit date, team, player, innings, over, and playoff constraints narrow retrieved candidates where available.
2. Ollama's local `nomic-embed-text` model embeds every evidence document and each user question. Cosine similarity and lexical rank fuse the results. Exact filters narrow which corpus documents can be returned, but every analyst question still uses the vector path.
3. Corpus vectors are cached in `rag_embeddings` under the embedding model and a content fingerprint; `rag_embedding_proof` exposes source text, dimensions, and a sample of vector values for inspection. A changed dataset gets a new fingerprint and index. Local inference avoids hosted API quotas after model download.
4. The retrieved vector evidence is always passed to the local `qwen3:8b` model. When exact totals, comparisons, rankings, or calculations need SQL, the model can call `query_ipl_database` using Ollama tool calling. The database schema is supplied to the model at runtime, so the tool can formulate queries instead of relying on a Python branch for each question.
5. SQL runs in read-only SQLite mode with an authorizer limited to the approved cricket tables. Writes, schema access, multi-statement SQL, and unapproved tables are rejected; result sets are capped at 100 rows, and a five-second SQLite progress timeout bounds execution. Retrieved SQL rows and vector evidence are returned to the model for a grounded answer.
6. Recent conversation resolves follow-up references but is not factual evidence. If the model or embedding service is unavailable, the UI reports that setup or connection issue rather than inventing an answer.

The local models are configured with `OLLAMA_MODEL` (default `qwen3:8b`), `OLLAMA_EMBEDDING_MODEL` (default `nomic-embed-text`), `OLLAMA_BASE_URL` (default `http://localhost:11434`), and `OLLAMA_TIMEOUT_SECONDS`. Ollama must be installed and both models downloaded once. This project uses SQLite's persistent vector tables rather than adding a separate Chroma database; this keeps numerical records and inspectable vector proof together without duplicating the index. It does not fine-tune either local model.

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
