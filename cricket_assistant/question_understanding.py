"""Lightweight normalization for informal IPL analyst questions."""

from __future__ import annotations

import re
from difflib import SequenceMatcher


_ALIASES = {
    "max": "most",
    "maximum": "most",
    "scord": "scored",
    "scoreed": "scored",
    "taked": "took",
    "wikets": "wickets",
    "wiket": "wicket",
    "econmy": "economy",
    "economi": "economy",
    "performence": "performance",
    "performace": "performance",
    "teem": "team",
    "sixs": "sixes",
    "boundries": "boundaries",
    "boundry": "boundary",
    "stumpngs": "stumpings",
    "runouts": "run-outs",
    "batmen": "batter",
    "batsman": "batter",
    "batsmen": "batters",
    "scorer": "scorer",
    "strike-rate": "strike rate",
    "sr": "strike rate",
    "econ": "economy",
    "wkts": "wickets",
    "wkt": "wicket",
    "pp": "powerplay",
}

_VOCABULARY = {
    "runs", "wickets", "economy", "average", "strike", "rate", "catches",
    "stumpings", "runouts", "boundaries", "boundary", "powerplay", "death",
    "matches", "team", "players", "batter", "batters", "bowler", "bowlers",
    "fielder", "fielders", "performance", "score", "sixes", "fours", "dots",
    "innings", "over", "wins", "losses", "points", "comparison", "compare",
    "highest", "lowest", "most", "least", "best", "fewest", "runs", "scored",
}


def normalize_cricket_question(question: str) -> str:
    """Correct common cricket shorthand/typos without altering player names."""
    words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[^A-Za-z0-9\s]", str(question))
    normalized: list[str] = []
    for word in words:
        lowered = word.casefold()
        replacement = _ALIASES.get(lowered)
        if replacement is None and len(lowered) >= 5 and lowered not in _VOCABULARY:
            close = [
                candidate for candidate in _VOCABULARY
                if SequenceMatcher(None, lowered, candidate).ratio() >= 0.86
                and abs(len(lowered) - len(candidate)) <= 2
            ]
            if close:
                scores = sorted(
                    ((SequenceMatcher(None, lowered, candidate).ratio(), candidate) for candidate in close),
                    reverse=True,
                )
                if len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.04:
                    replacement = scores[0][1]
        normalized.append(replacement or word)
    text = " ".join(normalized)
    text = re.sub(r"\s+([?.!,;:])", r"\1", text)
    text = re.sub(r"\b(run)[ -]?outs\b", "run-outs", text, flags=re.I)
    return text


def phase_overs(question: str) -> tuple[str, int, int] | None:
    """Return inclusive zero-based over bounds for standard T20 phases."""
    text = normalize_cricket_question(question).casefold()
    if re.search(r"\b(power ?play|powerplay|first six overs|opening six overs)\b", text):
        return "powerplay", 0, 5
    if re.search(r"\b(death overs?|last (?:four|5|five) overs?|final overs?)\b", text):
        return "death overs", 16, 19
    if re.search(r"\bmiddle overs?\b", text):
        return "middle overs", 6, 15
    return None
