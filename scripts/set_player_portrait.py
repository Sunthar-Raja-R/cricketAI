"""Point a player's spotlight entry at a custom local image file."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cricket_assistant.data_store import set_player_portrait_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Set the image path for a player in SQLite's player_portraits table.")
    parser.add_argument("player", help='Exact player name stored in the table, e.g. "V Kohli"')
    parser.add_argument("image_path", type=Path, help="Path to a local JPEG, PNG, WebP, or GIF image")
    args = parser.parse_args()
    set_player_portrait_path(args.player, args.image_path)
    print(f"Updated the SQLite portrait path for {args.player} to {args.image_path.resolve()}")


if __name__ == "__main__":
    main()
