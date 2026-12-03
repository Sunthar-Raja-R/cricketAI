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

   The `player_portraits` table stores each player's name, team, and image path. The downloaded images are saved under `data/player_portraits/`, which is local and ignored by Git.

   To use your own image, run `python scripts/set_player_portrait.py "V Kohli" "C:/images/kohli.png"`. Use the exact player name shown in the table and a local JPEG, PNG, WebP, or GIF file. Absolute paths and paths relative to the project root are supported. The image itself stays wherever you saved it; SQLite stores its path.
5. Set `GEMINI_API_KEY` in `.env`, then start the app:

   ```powershell
   streamlit run app.py
   ```

Use `--dry-run` to download and validate without replacing saved API tables. The API sync downloads IPL delivery, match, player appearance, and player register tables from [TigZig's free cricket data API](https://www.tigzig.com/apis/database), which requires no API key and refreshes twice daily. It filters to IPL 2026 and atomically stores the source tables and derived dashboard aggregates in SQLite. TigZig republishes [Cricsheet](https://cricsheet.org) data under the ODC-BY 1.0 license; attribution is retained in database metadata. The provider makes no completeness or availability guarantee. Existing CSVs can be migrated only before the API dataset is present; once API provenance is recorded, CSV migration and the legacy importer cannot replace it.

## Database and retrieval

The database contains matches, innings, deliveries, the `batters` and `bowlers` aggregates, match batting/bowling, fielding, player portrait paths, source metadata, chat history, and cached vector embeddings. `rag_embeddings` stores full vectors in a compact binary cache; `rag_embedding_proof` provides readable source text and a 12-value vector sample for inspection in SQLite tools such as SQLPro. Every analyst question uses a Gemini query embedding and vector search. To stay within Gemini's embedding rate limit, exact selectors and lexical relevance first choose at most 80 candidate records; Gemini embeds and semantically ranks that set, and the resulting vectors are cached by candidate-set fingerprint and model. These selectors narrow the data sent for vector ranking; they do not bypass embeddings. The dashboard labels the `batters` table as **Batting Index**. Set `DATABASE_PATH` to use a different SQLite file. Existing databases migrate their `batting_index` or legacy `players` table to `batters` automatically. Existing portrait image blobs are migrated to files under `data/player_portraits/` when the app opens the database.

To inspect the embedding evidence in SQLPro, open `data/boundary.sqlite3` and run:

```sql
SELECT model, fingerprint, document_index, source, document_preview,
       dimensions, vector_norm, vector_preview_json, created_at
FROM rag_embedding_proof
ORDER BY document_index
LIMIT 20;
```

`document_preview` shows the database-derived text that was embedded; `vector_preview_json` shows the first 12 numeric values, and `dimensions` gives the full vector length. The fingerprint identifies the embedded corpus version and the model column identifies the embedding model. This is an inspectable sample, not the entire vector; the complete matrix remains in `rag_embeddings.vectors` as a BLOB.

IPL team codes (CSK, DC, GT, KKR, LSG, MI, PBKS, RR, RCB, and SRH) are mapped to canonical team names in `cricket_assistant/team_names.py`. Gemini retrieval accepts these codes, while compact dashboard tables and match cards display the codes; selection controls retain the full name for clarity. This is application-level reference data and does not require a database migration.

Team colors come from the same module and appear on team badges and table labels. To add team logos, place `CSK.png`, `DC.png`, `GT.png`, `KKR.png`, `LSG.png`, `MI.png`, `PBKS.png`, `RR.png`, `RCB.png`, or `SRH.png` in `assets/team_logos/`. PNG, JPEG, WebP, and GIF files are supported; the app shows a palette-colored code badge if a logo is absent. See [assets/team_logos/README.md](assets/team_logos/README.md) for the full mapping.

The dashboard and analyst read SQLite; after an API sync, all dashboard aggregates are rebuilt from the API source tables. For each analyst question, Boundary embeds the query, narrows database-derived documents to at most 80 relevant candidates, embeds and ranks those candidates using vector similarity, then sends the retrieved evidence to Gemini for answer generation. This embedding path applies to simple and advanced questions; if embedding retrieval fails, the analyst reports the error instead of switching to lexical-only retrieval. Conversation history resolves follow-up references only; it is not factual evidence. Candidate-set embeddings are cached in SQLite by fingerprint and model. `GEMINI_EMBEDDING_MODEL` selects the embedding model, `GEMINI_MODEL` selects the generation model, and `GEMINI_TIMEOUT_MS` sets the request timeout.

If Gemini generation is rate-limited, no answer is saved; the analyst points to the project's usage and quota page. This dataset is source-derived, not a live feed; it contains no injury, pitch, or current-availability data.

The analyst keeps separate conversations in SQLite. Use **New chat** to start a clean thread, the conversation picker to reopen a prior thread, or **Clear chat** to remove messages from only the selected conversation.

## Project map

- `app.py`: Streamlit dashboard and analyst UI.
- `cricket_assistant/data_store.py`: SQLite schema, migration, table access, chat persistence, and embedding cache.
- `cricket_assistant/rag_retriever.py`: vector document construction, filtering, ranking, and retrieval.
- `cricket_assistant/ai_engine.py`: retrieved-evidence prompt and Gemini generation.
- `scripts/sync_ipl_2026_api.py`: free cricket API sync to SQLite.
- `scripts/sync_player_portraits.py`: downloads player portraits and writes image files, then stores their paths in SQLite.
- `scripts/set_player_portrait.py`: points a player's database record to a custom local image.
- `scripts/import_ipl_2026.py`: alternate Cricsheet JSON importer to SQLite.
