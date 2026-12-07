# Boundary: Cricket Intelligence

Boundary is a Streamlit IPL analyst. Cricket records, chat history, and inspectable vector embeddings live in a local SQLite database (`data/boundary.sqlite3`). Ollama runs the language and embedding models locally. Vector retrieval grounds every question; the model can also request read-only SQL for exact statistics and calculations.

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

   The `player_portraits` table stores each player's name, team, and image path. The downloaded images are saved under `data/player_portraits/`, which is local and ignored by Git.

   To use your own image, run `python scripts/set_player_portrait.py "V Kohli" "C:/images/kohli.png"`. Use the exact player name shown in the table and a local JPEG, PNG, WebP, or GIF file. Absolute paths and paths relative to the project root are supported. The image itself stays wherever you saved it; SQLite stores its path.
5. Install [Ollama](https://ollama.com/download), open it, and download the suggested local models once:

   ```powershell
   ollama pull qwen3:4b
   ollama pull nomic-embed-text
   ```

   Copy `.env.example` to `.env` if you want to override the local model names or Ollama URL. Build the local vector index before the first chat (recommended; it may take a few minutes):

   ```powershell
   python scripts/build_vector_index.py
   ```

   Then start the app:

   ```powershell
   streamlit run app.py
   ```

Use `--dry-run` to download and validate without replacing saved API tables. The API sync downloads IPL delivery, match, player appearance, and player register tables from [TigZig's free cricket data API](https://www.tigzig.com/apis/database), which requires no API key and refreshes twice daily. It filters to IPL 2026 and atomically stores the source tables and derived dashboard aggregates in SQLite. TigZig republishes [Cricsheet](https://cricsheet.org) data under the ODC-BY 1.0 license; attribution is retained in database metadata. The provider makes no completeness or availability guarantee. Existing CSVs can be migrated only before the API dataset is present; once API provenance is recorded, CSV migration and the legacy importer cannot replace it.

## Database and retrieval

The database contains matches, innings, deliveries, the `batters` and `bowlers` aggregates, match batting/bowling, fielding, player portrait paths, source metadata, chat history, and cached vector embeddings. `rag_embeddings` stores full vectors in a compact binary cache; `rag_embedding_proof` provides readable source text and a 12-value vector sample for inspection in SQLPro. Ollama embeds and indexes the complete evidence corpus on first use; the full vectors are cached in SQLite by content fingerprint and embedding model. Every analyst question is embedded and searched against that corpus, including simple factual questions. The dashboard labels the `batters` table as **Batting Index**. Set `DATABASE_PATH` to use a different SQLite file. Existing databases migrate their `batting_index` or legacy `players` table to `batters` automatically. Existing portrait image blobs are migrated to files under `data/player_portraits/` when the app opens the database.

To inspect the embedding evidence in SQLPro, open `data/boundary.sqlite3` and run:

```sql
SELECT model, fingerprint, document_index, source, document_preview,
       dimensions, vector_norm, vector_preview_json, created_at
FROM rag_embedding_proof
ORDER BY document_index
LIMIT 20;
```

`document_preview` shows the database-derived text that was embedded; `vector_preview_json` shows the first 12 numeric values, and `dimensions` gives the full vector length. The fingerprint identifies the embedded corpus version and the model column identifies the embedding model. This is an inspectable sample, not the entire vector; the complete matrix remains in `rag_embeddings.vectors` as a BLOB.

IPL team codes (CSK, DC, GT, KKR, LSG, MI, PBKS, RR, RCB, and SRH) are mapped to canonical team names in `cricket_assistant/team_names.py`. Retrieval accepts these codes, while compact dashboard tables and match cards display the codes; selection controls retain the full name for clarity. This is application-level reference data and does not require a database migration.

Team colors come from the same module and appear on team badges and table labels. To add team logos, place `CSK.png`, `DC.png`, `GT.png`, `KKR.png`, `LSG.png`, `MI.png`, `PBKS.png`, `RR.png`, `RCB.png`, or `SRH.png` in `assets/team_logos/`. PNG, JPEG, WebP, and GIF files are supported; the app shows a palette-colored code badge if a logo is absent. See [assets/team_logos/README.md](assets/team_logos/README.md) for the full mapping.

The dashboard and analyst read SQLite; after an API sync, all dashboard aggregates are rebuilt from the API source tables. For each question, Boundary embeds the question locally, searches the full SQLite-backed vector corpus, and gives that evidence to the Ollama model. When exact statistics or calculations are needed, the model may call a read-only SQL tool. SQLite authorizer rules restrict queries to approved cricket tables, reject writes, cap results at 100 rows, and stop queries after five seconds. Recent conversation resolves follow-up references but is never treated as factual evidence. If Ollama or embedding retrieval fails, the analyst reports the error instead of generating an unsupported answer. `OLLAMA_MODEL`, `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_BASE_URL`, and `OLLAMA_TIMEOUT_SECONDS` configure the local service. The existing SQLite vector tables serve as the persistent vector store, avoiding a second database and preserving the readable embedding proof.

The default chat model is `qwen3:4b`, chosen for stronger local SQL planning and answer quality. The smaller `qwen3:1.7b` is available for speed-first use, and `qwen3:8b` for quality-first use at slower speed. The client keeps the chat and embedding models resident for 30 minutes by default, uses a 4,096-token context, and allows up to 192 generated tokens for concise explanations; match scorecard tables are formatted directly from exact SQL rows. Adjust `OLLAMA_KEEP_ALIVE`, `OLLAMA_NUM_CTX`, and `OLLAMA_NUM_PREDICT` if needed. The chat UI shows elapsed time beside the model name. The models run locally after they have been downloaded; there is no per-question hosted inference API key or quota. This dataset is source-derived, not a live feed; it contains no injury, pitch, or current-availability data.

The analyst keeps separate conversations in SQLite. Use **New chat** to start a clean thread, the conversation picker to reopen a prior thread, or **Clear chat** to remove messages from only the selected conversation.

## Project map

- `app.py`: Streamlit dashboard and analyst UI.
- `cricket_assistant/data_store.py`: SQLite schema, migration, table access, chat persistence, and embedding cache.
- `cricket_assistant/rag_retriever.py`: vector document construction, filtering, ranking, and retrieval.
- `cricket_assistant/ollama_client.py`: local Ollama chat and embedding API calls.
- `cricket_assistant/sql_agent.py`: bounded read-only SQL execution for model tool calls.
- `cricket_assistant/ai_engine.py`: retrieval orchestration, tool loop, and grounded answer generation.
- `scripts/build_vector_index.py`: one-time local embedding index build after Ollama models are downloaded.
- `scripts/sync_ipl_2026_api.py`: free cricket API sync to SQLite.
- `scripts/sync_player_portraits.py`: downloads player portraits and writes image files, then stores their paths in SQLite.
- `scripts/set_player_portrait.py`: points a player's database record to a custom local image.
- `scripts/import_ipl_2026.py`: alternate Cricsheet JSON importer to SQLite.
