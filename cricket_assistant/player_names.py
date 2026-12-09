"""Known IPL display names and aliases for abbreviated database player labels."""

from __future__ import annotations

import re


PLAYER_DISPLAY_NAMES = {
    "V Suryavanshi": "Vaibhav Suryavanshi",
    "B Sai Sudharsan": "Sai Sudharsan",
    "V Kohli": "Virat Kohli",
    "H Klaasen": "Heinrich Klaasen",
    "MR Marsh": "Mitchell Marsh",
    "JC Buttler": "Jos Buttler",
    "K Rabada": "Kagiso Rabada",
    "B Kumar": "Bhuvneshwar Kumar",
    "JC Archer": "Jofra Archer",
    "A Kamboj": "Anshul Kamboj",
}


def player_aliases(player: str) -> tuple[str, ...]:
    """Return known full-name and unambiguous first-name aliases for a DB label."""
    display_name = PLAYER_DISPLAY_NAMES.get(player)
    if not display_name:
        return ()
    given_name = display_name.split()[0]
    return tuple(dict.fromkeys((display_name, given_name)))


def resolve_player_mentions(query: str, candidates: set[str] | list[str]) -> list[str]:
    """Resolve database labels from canonical names, known aliases, or surnames."""
    names = {str(name).strip() for name in candidates if str(name).strip()}
    matched: set[str] = set()
    for name in names:
        variants = (name, *player_aliases(name))
        if any(re.search(rf"(?<![\w]){re.escape(variant)}(?![\w])", query, re.I) for variant in variants):
            matched.add(name)
    if matched:
        return sorted(matched, key=len, reverse=True)

    words = {token.casefold() for token in re.findall(r"[a-z0-9]+", query, re.I)}
    token_matches: dict[str, set[str]] = {}
    for name in names:
        variants = (name, *player_aliases(name))
        for token in {
            part.casefold()
            for variant in variants
            for part in re.findall(r"[a-z0-9]+", variant, re.I)
            if len(part) >= 3
        }:
            token_matches.setdefault(token, set()).add(name)
    unique_token_matches = {
        name
        for token, matched_names in token_matches.items()
        if token in words and len(matched_names) == 1
        for name in matched_names
    }
    return sorted(unique_token_matches, key=len, reverse=True)
