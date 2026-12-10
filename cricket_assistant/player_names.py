"""Known IPL display names and aliases for abbreviated database player labels."""

from __future__ import annotations

import re
from difflib import SequenceMatcher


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
    query_words = {
        token.casefold() for token in re.findall(r"[a-z0-9]+", query, re.I) if len(token) >= 3
    }
    token_matches: dict[str, set[str]] = {}
    for name in names:
        variants = (name, *player_aliases(name))
        if any(re.search(rf"(?<![\w]){re.escape(variant)}(?![\w])", query, re.I) for variant in variants):
            matched.add(name)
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
        if token in query_words and len(matched_names) == 1
        for name in matched_names
    }
    # Allow a single misspelled surname/forename to resolve only when it has
    # one unambiguous nearest player token; ambiguous initials/surnames remain
    # unresolved rather than silently selecting one person.
    fuzzy_matches: set[str] = set()
    for word in query_words:
        if len(word) < 4:
            continue
        scores = sorted(
            (
                (SequenceMatcher(None, word, token).ratio(), name)
                for token, token_names in token_matches.items()
                if len(token_names) == 1
                for name in token_names
            ),
            reverse=True,
        )
        if not scores or scores[0][0] < 0.8:
            continue
        tied_names = {name for score, name in scores if scores[0][0] - score < 0.025}
        if len(tied_names) == 1:
            fuzzy_matches.update(tied_names)
    return sorted(matched | unique_token_matches | fuzzy_matches, key=len, reverse=True)
