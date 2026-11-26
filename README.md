# Boundary: Cricket Intelligence

Boundary is a Streamlit IPL analyst. Cricket records and chat history live in a local SQLite database (`data/boundary.sqlite3`). Gemini embeddings power vector retrieval over database evidence, and Gemini generates responses only from retrieved records.

## Run it

1. Use Python 3.10 or newer.
2. Create a virtual environment and install dependencies:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Sync the free IPL data API into SQLite:

   ```powershell
   python scripts/sync_ipl_2026_api.py
   ```

   Add `--dry-run` to validate the download without saving it.
4. Populate the Match Centre's player portrait cards in SQLite:

   ```powershell
   python scripts/sync_player_portraits.py
   ```

   Portrait bytes and their source/license metadata are stored in the `player_portraits` table. The script keeps Commons photos only when its metadata matches the player; it creates a labeled initials avatar if no suitable licensed portrait is available.
5. Set `GEMINI_API_KEY` in `.env`, then start the app:

   ```powershell
   streamlit run app.py
   ```

Use `--dry-run` to download and validate without replacing saved API tables. The API sync downloads IPL delivery, match, player appearance, and player register tables from [TigZig's free cricket data API](https://www.tigzig.com/apis/database), which requires no API key and refreshes twice daily. It filters to IPL 2026 and atomically stores the source tables and derived dashboard aggregates in SQLite. TigZig republishes [Cricsheet](https://cricsheet.org) data under the ODC-BY 1.0 license; attribution is retained in database metadata. The provider makes no completeness or availability guarantee. Existing CSVs can be migrated only before the API dataset is present; once API provenance is recorded, CSV migration and the legacy importer cannot replace it.

## Database and retrieval

The database contains matches, innings, deliveries, batter and bowler aggregates, match batting/bowling, fielding, player portrait image blobs and their attribution, source metadata, chat history, and cached vector embeddings. Set `DATABASE_PATH` to use a different SQLite file. The batting aggregate table is named `batters`; existing databases migrate it from `players` automatically.

The dashboard and analyst read SQLite; after an API sync, all dashboard aggregates are rebuilt from the API source tables. For each analyst question, Boundary retrieves evidence from those database tables and sends it to Gemini for answer generation. Broad questions use `GEMINI_EMBEDDING_MODEL` (default `gemini-embedding-001`) for cosine-similarity retrieval, while exact team rosters, player-stat questions, and named playoff stages use exact database filters to avoid dropping records and unnecessary embedding requests. Conversation history resolves follow-up references only; it is not factual evidence. Embeddings are cached in SQLite by corpus fingerprint and model. `GEMINI_MODEL` selects the generation model; `GEMINI_TIMEOUT_MS` sets its request timeout. Transient Gemini failures receive up to four SDK attempts with backoff.

If Gemini or its embedding service is unavailable, the analyst reports an error rather than inventing an answer. This dataset is source-derived, not a live feed; it contains no injury, pitch, or current-availability data.

The analyst keeps separate conversations in SQLite. Use **New chat** to start a clean thread, the conversation picker to reopen a prior thread, or **Clear chat** to remove messages from only the selected conversation.

## Project map

- `app.py`: Streamlit dashboard and analyst UI.
- `cricket_assistant/data_store.py`: SQLite schema, migration, table access, chat persistence, and embedding cache.
- `cricket_assistant/rag_retriever.py`: vector document construction, filtering, ranking, and retrieval.
- `cricket_assistant/ai_engine.py`: retrieved-evidence prompt and Gemini generation.
- `scripts/sync_ipl_2026_api.py`: free cricket API sync to SQLite.
- `scripts/sync_player_portraits.py`: licensed player portrait and avatar sync to SQLite.
- `scripts/import_ipl_2026.py`: alternate Cricsheet JSON importer to SQLite.
