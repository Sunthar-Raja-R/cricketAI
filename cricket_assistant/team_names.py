"""Canonical IPL team names, abbreviations, and display helpers."""

from __future__ import annotations

import re


TEAM_ABBREVIATIONS = {
    "Chennai Super Kings": "CSK",
    "Delhi Capitals": "DC",
    "Gujarat Titans": "GT",
    "Kolkata Knight Riders": "KKR",
    "Lucknow Super Giants": "LSG",
    "Mumbai Indians": "MI",
    "Punjab Kings": "PBKS",
    "Rajasthan Royals": "RR",
    "Royal Challengers Bengaluru": "RCB",
    "Sunrisers Hyderabad": "SRH",
}

TEAM_ALIASES = {
    "Chennai Super Kings": ("Chennai",),
    "Delhi Capitals": ("Delhi",),
    "Gujarat Titans": ("Gujarat",),
    "Kolkata Knight Riders": ("Kolkata",),
    "Lucknow Super Giants": ("Lucknow",),
    "Mumbai Indians": ("Mumbai",),
    "Punjab Kings": ("Kings XI Punjab", "KXIP", "Punjab"),
    "Rajasthan Royals": ("Rajasthan",),
    "Royal Challengers Bengaluru": ("Royal Challengers Bangalore", "Bengaluru", "Bangalore"),
    "Sunrisers Hyderabad": ("Hyderabad",),
}

TEAM_BY_ALIAS = {
    alias.casefold(): team
    for team, aliases in TEAM_ALIASES.items()
    for alias in (team, TEAM_ABBREVIATIONS[team], *aliases)
}


def canonical_team_name(value: object) -> str | None:
    """Resolve a full team name or known alias to its canonical database name."""
    return TEAM_BY_ALIAS.get(str(value).strip().casefold())


def team_abbreviation(value: object) -> str:
    """Return the short code for a known team, or the original value otherwise."""
    team = canonical_team_name(value)
    return TEAM_ABBREVIATIONS.get(team, str(value)) if team else str(value)


def team_selector_label(value: object) -> str:
    """Show compact code and full name in selection controls for clarity."""
    team = canonical_team_name(value)
    if not team:
        return str(value)
    return f"{TEAM_ABBREVIATIONS[team]} — {team}"


def shorten_team_names(value: object) -> str:
    """Replace full team names in UI text with their official short codes."""
    result = str(value)
    for team in sorted(TEAM_ABBREVIATIONS, key=len, reverse=True):
        result = re.sub(
            rf"(?<![\w]){re.escape(team)}(?![\w])",
            TEAM_ABBREVIATIONS[team],
            result,
            flags=re.IGNORECASE,
        )
    return result


def display_team_columns(frame):
    """Copy a frame and abbreviate values in known team-name columns."""
    display = frame.copy()
    team_columns = {"team", "opponent", "batting_team", "bowling_team"}
    text_columns = {"result", "scorecard"}
    for column in display.columns:
        normalized = str(column).strip().casefold().replace(" ", "_")
        if normalized in team_columns:
            display[column] = display[column].map(team_abbreviation)
        elif normalized in text_columns:
            display[column] = display[column].map(shorten_team_names)
    return display


def team_search_mask(frame, query: str):
    """Search table values and treat a standalone official code as its team."""
    import pandas as pd

    text = query.strip()
    if not text:
        return pd.Series(True, index=frame.index)
    mask = frame.astype(str).apply(
        lambda column: column.str.contains(text, case=False, na=False, regex=False)
    ).any(axis=1)
    teams = {team for team, code in TEAM_ABBREVIATIONS.items() if re.search(rf"(?<!\w){code}(?!\w)", text, re.I)}
    exact_team = canonical_team_name(text)
    if exact_team:
        teams.add(exact_team)
    if teams:
        for column in ("team", "opponent", "batting_team", "bowling_team"):
            if column in frame.columns:
                mask |= frame[column].astype(str).str.casefold().isin({team.casefold() for team in teams})
    return mask
