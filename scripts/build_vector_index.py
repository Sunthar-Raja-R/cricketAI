"""Build Boundary's persistent local Ollama embedding index."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from cricket_assistant.ai_engine import build_retriever
from cricket_assistant.data_store import (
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


def main() -> None:
    retriever = build_retriever(
        load_matches(),
        load_batters(),
        load_bowlers(),
        innings=load_innings(),
        deliveries=load_deliveries(),
        fielding=load_fielding_stats(),
        teams=load_team_stats(),
        match_batting=load_match_batting(),
        match_bowling=load_match_bowling(),
        metadata=load_dataset_metadata(),
        api_tables=load_api_tables(),
    )
    client = OllamaClient()
    print(f"Embedding {len(retriever.documents):,} IPL evidence records with {client.embedding_model}...")

    def report(done: int, total: int) -> None:
        print(f"\rEmbedded {done:,}/{total:,} records", end="", flush=True)

    matrix = retriever._cached_vectors(client, client.embedding_model, report)
    print(f"\nVector index ready: {matrix.shape[0]:,} records x {matrix.shape[1]:,} dimensions.")
    print("Vectors and readable proof are stored in data/boundary.sqlite3.")


if __name__ == "__main__":
    main()
