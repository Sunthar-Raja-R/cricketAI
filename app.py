from __future__ import annotations

import base64
from io import BytesIO
import json
import mimetypes
import os
from pathlib import Path

import pandas as pd
import altair as alt
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from PIL import Image

from cricket_assistant.ai_engine import answer_question
from cricket_assistant.data_store import (
    DATA_DIR,
    append_chat,
    clear_chat_history,
    create_chat_conversation,
    load_bowlers,
    load_api_tables,
    load_chat_history,
    load_chat_conversations,
    load_dataset_metadata,
    load_deliveries,
    load_fielding_stats,
    load_innings,
    load_match_batting,
    load_match_bowling,
    load_matches,
    load_batters,
    load_player_portraits,
    summarize_overs,
    load_team_stats,
)
from cricket_assistant.team_names import (
    TEAM_ABBREVIATIONS,
    style_team_columns,
    team_abbreviation,
    team_colors,
    team_search_mask,
    team_selector_label,
    shorten_team_names,
)


ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")
PLAYER_DISPLAY_NAMES = {
    "V Suryavanshi": "Vaibhav Suryavanshi", "B Sai Sudharsan": "Sai Sudharsan",
    "V Kohli": "Virat Kohli", "H Klaasen": "Heinrich Klaasen", "MR Marsh": "Mitchell Marsh",
    "JC Buttler": "Jos Buttler", "K Rabada": "Kagiso Rabada", "B Kumar": "Bhuvneshwar Kumar",
    "JC Archer": "Jofra Archer", "A Kamboj": "Anshul Kamboj",
}

st.set_page_config(
    page_title="Boundary | Cricket intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="auto",
)

try:
    if st.secrets.get("GEMINI_API_KEY"):
        os.environ.setdefault("GEMINI_API_KEY", st.secrets["GEMINI_API_KEY"])
except Exception:
    pass

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --ink:#15263b; --muted:#63748a; --paper:#f3f7fb; --line:#dce6f0; --blue:#1769aa; --yellow:#f2c94c; --yellow-soft:#fff8df; --surface:#ffffff; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
    .stApp { background:linear-gradient(180deg,#ffffff 0%,var(--paper) 100%); }
    @keyframes boundary-rise { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:translateY(0); } }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stSidebar"] { background:#122a45; border-right:1px solid #294968; }
    [data-testid="stSidebar"] * { color:#f4f8fc; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#c6d8e8; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:9px 11px; border-radius:8px; transition:background .15s ease; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#1d3d5d; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:#24517b; }
    .brand { font:700 27px 'Space Grotesk',sans-serif; color:#fff; margin:8px 0 2px; }
    .brand span { color:var(--yellow); }
    .side-note { color:#b6cbe0; font-size:11px; margin-bottom:22px; }
    .eyebrow { color:var(--blue); text-transform:uppercase; font-size:11px; font-weight:700; letter-spacing:1px; }
    .page-title { font:600 39px 'Space Grotesk',sans-serif; line-height:1.12; margin:5px 0 7px; color:var(--ink); }
    .subhead { color:var(--muted); margin:0 0 22px; font-size:14px; }
    .hero { background:linear-gradient(115deg,#123a60 0%,#175b8a 72%,#244d70 100%); color:#f7fbff; padding:27px 30px; border-radius:10px; position:relative; overflow:hidden; margin:4px 0 22px; animation:boundary-rise .45s ease-out both; }
    .hero:after { content:'BOUNDARY'; position:absolute; right:20px; bottom:-24px; color:rgba(255,255,255,.07); font:700 82px 'Space Grotesk',sans-serif; }
    .hero .eyebrow { color:var(--yellow); }
    .hero h2 { color:#fff; font:600 29px 'Space Grotesk',sans-serif; margin:5px 0 7px; }
    .hero p { color:#e0edf8; margin:0; max-width:620px; font-size:14px; }
    .metric { background:var(--surface); border:1px solid var(--line); border-radius:9px; padding:15px 17px; min-height:94px; box-shadow:0 3px 12px rgba(21,49,78,.045); animation:boundary-rise .45s ease-out both; transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease; }
    .metric:hover { transform:translateY(-3px); border-color:#bfd6e8; box-shadow:0 9px 22px rgba(21,49,78,.10); }
    .metric-label { color:var(--muted); text-transform:uppercase; font-size:10px; font-weight:700; letter-spacing:.7px; }
    .metric-value { color:var(--ink); font:600 27px 'Space Grotesk',sans-serif; margin-top:5px; overflow-wrap:anywhere; }
    .metric-detail { color:var(--muted); font-size:11px; margin-top:1px; }
    .section-title { font:600 20px 'Space Grotesk',sans-serif; margin:20px 0 9px; }
    .panel { background:var(--surface); border:1px solid var(--line); border-radius:9px; padding:16px 18px; animation:boundary-rise .45s ease-out both; transition:transform .2s ease,box-shadow .2s ease; }
    .panel:hover { transform:translateY(-2px); box-shadow:0 8px 20px rgba(21,49,78,.08); }
    .callout { border-left:3px solid var(--yellow); background:var(--yellow-soft); padding:12px 14px; color:#594a20; border-radius:0 7px 7px 0; font-size:13px; }
    div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:8px; overflow:hidden; }
    .stButton button[kind="primary"] { background:var(--blue); border:0; }
    .stButton button { border-radius:7px; transition:transform .16s ease,box-shadow .16s ease; }
    .stButton button:hover { transform:translateY(-1px); box-shadow:0 4px 12px rgba(23,105,170,.12); }
    .stChatMessage { background:var(--surface); border:1px solid var(--line); border-radius:9px; }
    [data-testid="stChatMessage"] { padding:1rem 1.1rem; box-shadow:0 4px 16px rgba(21,49,78,.035); }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { line-height:1.7; }
    [data-testid="stChatInput"] { border-radius:12px; }
    [data-testid="stChatInput"] textarea { min-height:3.2rem; }
    .analyst-intro { background:linear-gradient(120deg,#eaf4fb,#f7faff); border:1px solid #d7e8f5; border-radius:12px; padding:17px 20px; margin:0 0 14px; }
    .analyst-intro strong { font:600 16px 'Space Grotesk',sans-serif; color:var(--ink); }
    .analyst-intro p { margin:4px 0 0; color:var(--muted); font-size:13px; }
    .suggestion-label { color:var(--muted); font-size:11px; font-weight:700; letter-spacing:.07em; text-transform:uppercase; margin:14px 0 6px; }
    [data-testid="stButton"] button[kind="secondary"] { border-color:#d6e3ee; color:#234867; background:#fff; }
    [data-testid="stButton"] button[kind="secondary"]:hover { border-color:#1769aa; color:#1769aa; background:#f5faff; }
    .stCaption { color:var(--muted); }
    .block-container { padding-top:1.75rem; padding-bottom:2.5rem; }
    @media (prefers-reduced-motion: reduce) { *,*::before,*::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; scroll-behavior:auto !important; transition-duration:.01ms !important; } }
    [data-testid="stTextInput"] input, [data-testid="stChatInput"] textarea { color:var(--ink); }
    [data-testid="stTextInput"] input::placeholder, [data-testid="stChatInput"] textarea::placeholder { color:#75817b; opacity:1; }
    @media (max-width:700px) { .block-container {padding-left:1rem; padding-right:1rem;} .page-title {font-size:32px;} .hero {padding:22px 20px;} .hero:after {font-size:48px; right:6px;} }
    </style>
    """,
    unsafe_allow_html=True,
)


def metric(label: str, value: str, detail: str = "") -> None:
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-detail">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def heading(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{kicker}</div><div class="page-title">{title}</div>'
        f'<p class="subhead">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def read_player_image(image_path: str) -> tuple[bytes, str] | None:
    path = Path(str(image_path)).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        return None
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    if mime_type not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
        return None
    return path.read_bytes(), mime_type


@st.cache_data(show_spinner=False)
def _optimized_team_logo(path_text: str, modified_ns: int, size: int) -> tuple[bytes, str]:
    with Image.open(path_text) as source:
        source.thumbnail((256, 256), Image.Resampling.LANCZOS)
        image = source.convert("RGBA" if "A" in source.getbands() else "RGB")
        optimized = BytesIO()
        image.save(optimized, format="PNG", optimize=True)
        return optimized.getvalue(), "image/png"


def read_team_logo(team_code: str) -> tuple[bytes, str] | None:
    for extension in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        path = ROOT / "assets" / "team_logos" / f"{team_code}{extension}"
        if path.is_file():
            file_state = path.stat()
            return _optimized_team_logo(str(path), file_state.st_mtime_ns, file_state.st_size)
    return None


def team_badge_payload(team: str) -> dict[str, str]:
    code = team_abbreviation(team)
    palette = team_colors(team)
    logo = read_team_logo(code)
    return {
        "code": code,
        "background": palette["background"],
        "text": palette["text"],
        "accent": palette["accent"],
        "logo": base64.b64encode(logo[0]).decode("ascii") if logo else "",
        "logo_mime": logo[1] if logo else "image/png",
    }


matches = load_matches()
team_options = ["All teams", *sorted(set(matches["team"].dropna()) | set(matches["opponent"].dropna()))]
batters = load_batters()
bowlers = load_bowlers()
innings = load_innings()
deliveries = load_deliveries()
fielding = load_fielding_stats()
team_stats = load_team_stats()
match_batting = load_match_batting()
match_bowling = load_match_bowling()
dataset_metadata = load_dataset_metadata()
api_tables = load_api_tables()
player_portraits = load_player_portraits()

scorecards: dict[str, str] = {}
for match_id, match_innings in innings.groupby("match_id", sort=False):
    scorecards[str(match_id)] = " · ".join(
        f"{team_abbreviation(row.batting_team)} {int(row.runs)}/{int(row.wickets)} ({row.overs:g} ov)"
        for row in match_innings.sort_values("innings").itertuples(index=False)
    )
match_index = matches.copy()
match_index["scorecard"] = match_index["match_id"].astype(str).map(scorecards).fillna("")

with st.sidebar:
    st.markdown('<div class="brand">BOUNDARY<span>.</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="side-note">IPL 2026 · CRICKET INTELLIGENCE</div>', unsafe_allow_html=True)
    workspace = st.radio("Workspace", ["General", "Ask analyst"], label_visibility="collapsed", key="workspace")
    if workspace == "General":
        st.markdown("**GENERAL**")
        section = st.radio(
            "General pages",
            ["Match centre", "Match index", "Batting Index", "Bowling index", "Team table", "Fielding index"],
            label_visibility="collapsed",
            key="general_page",
        )
    else:
        section = "Ask the analyst"
    st.markdown("---")
    st.markdown("**DATA STATUS**")
    season = dataset_metadata.iloc[0]["season"] if not dataset_metadata.empty else "unavailable"
    st.caption(f"IPL {season} · {len(matches)} matches · {len(batters)} batters · {len(bowlers)} bowlers")
    st.caption(f"{len(deliveries):,} ball-by-ball records · SQLite storage")
    with st.expander("Team abbreviations"):
        st.caption("\n".join(f"{code} — {team}" for team, code in TEAM_ABBREVIATIONS.items()))
    api_sync = api_tables.get("source_metadata", pd.DataFrame())
    if not api_sync.empty:
        synced = api_sync.iloc[0]
        st.caption("Dashboard and Gemini evidence use API-synced SQLite records.")
        st.caption(
            f"Cricket API · {int(synced.get('matches', 0))} matches · "
            f"{int(synced.get('deliveries', 0)):,} deliveries · "
            f"{int(synced.get('match_player_rows', 0)):,} player appearances"
        )
        st.caption(f"Synced {synced.get('synced_at', 'at an unknown time')}")
    else:
        st.caption("Cricket API data not synced yet · run scripts/sync_ipl_2026_api.py")
    st.markdown("---")
    if os.getenv("GEMINI_API_KEY"):
        st.success("Gemini connected", icon="✨")
    else:
        st.warning("Gemini key required", icon="🔑")
    st.caption("Analyst responses are Gemini-generated; there is no local answer fallback.")

if section == "Match centre":
    heading("SEASON OVERVIEW", "IPL 2026", "The season at a glance: league phase, playoffs, scoring, and recent results.")
    st.markdown(
        '<div class="hero"><div class="eyebrow">TATA INDIAN PREMIER LEAGUE</div>'
        '<h2>A season decided at the margins.</h2>'
        '<p>Review the season totals, compare innings output, and keep the latest results in view.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-title">Player spotlight</div>', unsafe_allow_html=True)
    st.caption("Season leaders · Top 10 batters and Top 5 leading wicket-takers")
    spotlight_players: list[dict] = []
    for row in batters.sort_values(["runs", "strike_rate"], ascending=[False, False]).head(10).itertuples(index=False):
        spotlight_players.append({"player": str(row.player), "team": str(row.team), "kind": "batting", "primary": int(row.runs), "primary_label": "Runs", "secondary": f"{float(row.strike_rate):.1f}", "secondary_label": "Strike rate"})
    included_spotlight_names = {player["player"] for player in spotlight_players}
    for row in bowlers.sort_values(["wickets", "economy"], ascending=[False, True]).itertuples(index=False):
        if str(row.bowler) in included_spotlight_names:
            continue
        spotlight_players.append({"player": str(row.bowler), "team": str(row.team), "kind": "bowling", "primary": int(row.wickets), "primary_label": "Wickets", "secondary": f"{float(row.economy):.2f}", "secondary_label": "Economy"})
        included_spotlight_names.add(str(row.bowler))
        if len(spotlight_players) >= 15:
            break

    portrait_lookup = {
        str(row.player): image
        for row in player_portraits.itertuples(index=False)
        if (image := read_player_image(str(row.image_path))) is not None
    }
    if len(portrait_lookup) < len(spotlight_players):
        st.info("Some player images are not in this database yet. Populate the gallery with `python scripts/sync_player_portraits.py`.")
    slideshow_players = []
    for rank, player in enumerate(spotlight_players, start=1):
        image_record = portrait_lookup.get(player["player"])
        slideshow_players.append({
            "name": PLAYER_DISPLAY_NAMES.get(player["player"], player["player"]),
            "team_badge": team_badge_payload(player["team"]), "kind": "BATTER" if player["kind"] == "batting" else "BOWLER",
            "primary_label": player["primary_label"], "primary": f"{player['primary']:,}",
            "secondary_label": player["secondary_label"], "secondary": player["secondary"],
            "image": base64.b64encode(image_record[0]).decode("ascii") if image_record else "",
            "mime": image_record[1] if image_record else "image/jpeg",
            "rank": f"{rank:02d} / {len(spotlight_players):02d}",
        })
    player_payload = json.dumps(slideshow_players, ensure_ascii=True).replace("</", "<\\/")
    carousel_html = r"""<!doctype html>
<html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;padding:3px;font-family:Arial,sans-serif;color:#172b40}
.frame{height:274px;width:100%;display:flex;overflow:hidden;border:1px solid #dce6f0;border-radius:14px;background:#fff;box-shadow:0 7px 25px #18395712;animation:appear .35s ease}
.photo{width:32%;min-width:205px;padding:12px;background:linear-gradient(145deg,#e9f2f8,#dceaf3);display:flex;align-items:center;justify-content:center}
.photo img{width:100%;height:100%;object-fit:cover;object-position:center 30%;border-radius:9px;background:#e5edf3}
.photo .empty{font-size:44px;font-weight:700;color:#fff;background:#285b7b;width:100%;height:100%;border-radius:9px;display:flex;align-items:center;justify-content:center}
.details{flex:1;min-width:0;padding:22px 27px 15px;display:flex;flex-direction:column;justify-content:center}
.eyebrow{font-size:10px;letter-spacing:1.5px;font-weight:700;color:#1970a9;text-transform:uppercase}
h2{font-size:clamp(20px,3vw,30px);line-height:1.12;margin:7px 0 3px;color:#152b40}
.team{margin-top:8px}.team-badge{display:inline-flex;align-items:center;gap:7px;padding:5px 10px;border:1px solid var(--team-accent);border-radius:999px;background:var(--team-bg);color:var(--team-text);font-size:12px;font-weight:700;letter-spacing:.3px}.team-logo{height:19px;width:19px;object-fit:contain;border-radius:50%;background:#fff;padding:1px}
.stats{display:flex;gap:11px;margin-top:17px}.stat{flex:1;border:1px solid #e2ebf2;background:#f6f9fc;border-radius:9px;padding:9px 12px;min-width:0}
.label{font-size:10px;letter-spacing:.6px;text-transform:uppercase;color:#687b8e;font-weight:700}.value{font-size:22px;font-weight:700;margin-top:3px;color:#173957}
.bottom{display:flex;align-items:center;justify-content:space-between;margin-top:auto;padding-top:12px}.rank{font-size:11px;color:#7c8a98;font-weight:600}
.controls{display:flex;align-items:center;gap:8px}.arrow{height:32px;width:32px;border-radius:50%;border:1px solid #d5e2ec;background:#fff;color:#1a5e8b;font-size:19px;line-height:1;cursor:pointer}.arrow:hover{background:#eaf4fb;border-color:#80b5d8}
.dots{display:flex;gap:5px;max-width:210px;overflow:hidden}.dot{border:0;width:7px;height:7px;padding:0;border-radius:8px;background:#cbd8e2;cursor:pointer}.dot.active{width:19px;background:#1769aa}
.progress{height:3px;background:#edf2f6;width:100%;margin-top:7px;border-radius:4px;overflow:hidden}.bar{height:100%;background:#f0bf3e;width:0}
@keyframes appear{from{opacity:.55;transform:translateY(2px)}to{opacity:1;transform:translateY(0)}}
@media(max-width:600px){.frame{height:235px}.photo{width:34%;min-width:125px;padding:8px}.details{padding:15px 12px 11px}.stats{gap:6px;margin-top:12px}.stat{padding:8px}.value{font-size:18px}.dots{max-width:90px}}
</style></head><body>
<div class="frame" role="region" aria-label="IPL 2026 player slideshow">
  <div class="photo" id="photo"></div>
  <div class="details">
    <div class="eyebrow" id="role"></div><h2 id="name"></h2><div class="team" id="team"></div>
    <div class="stats"><div class="stat"><div class="label" id="label1"></div><div class="value" id="value1"></div></div><div class="stat"><div class="label" id="label2"></div><div class="value" id="value2"></div></div></div>
    <div class="bottom"><div class="rank" id="rank"></div><div class="controls"><button class="arrow" id="prev" aria-label="Previous player">‹</button><div class="dots" id="dots"></div><button class="arrow" id="next" aria-label="Next player">›</button></div></div>
    <div class="progress"><div class="bar" id="bar"></div></div>
  </div>
</div>
<script>
const players=__PLAYERS__;let index=0,timer;
const text=(id,value)=>document.getElementById(id).textContent=value;
function show(n){index=(n+players.length)%players.length;const p=players[index];
 const photo=document.getElementById('photo');photo.replaceChildren();
 if(p.image){const img=document.createElement('img');img.src='data:'+p.mime+';base64,'+p.image;img.alt=p.name+' portrait';photo.appendChild(img)}else{const fallback=document.createElement('div');fallback.className='empty';fallback.textContent=p.name.split(' ').map(x=>x[0]).slice(0,2).join('');photo.appendChild(fallback)}
 text('role',p.kind+' · IPL 2026');text('name',p.name);const team=document.getElementById('team');team.replaceChildren();const badge=document.createElement('span');badge.className='team-badge';badge.style.setProperty('--team-bg',p.team_badge.background);badge.style.setProperty('--team-text',p.team_badge.text);badge.style.setProperty('--team-accent',p.team_badge.accent);if(p.team_badge.logo){const logo=document.createElement('img');logo.className='team-logo';logo.src='data:'+p.team_badge.logo_mime+';base64,'+p.team_badge.logo;logo.alt='';badge.appendChild(logo)}badge.appendChild(document.createTextNode(p.team_badge.code));team.appendChild(badge);text('label1',p.primary_label);text('value1',p.primary);text('label2',p.secondary_label);text('value2',p.secondary);text('rank',p.rank);
 const dots=document.getElementById('dots');dots.replaceChildren();players.forEach((_,i)=>{const dot=document.createElement('button');dot.className='dot'+(i===index?' active':'');dot.setAttribute('aria-label','Show player '+(i+1));dot.onclick=()=>show(i);dots.appendChild(dot)});
 const bar=document.getElementById('bar');bar.style.transition='none';bar.style.width='0';requestAnimationFrame(()=>requestAnimationFrame(()=>{bar.style.transition='width 5s linear';bar.style.width='100%'}));
 clearTimeout(timer);timer=setTimeout(()=>show(index+1),5000);
}
document.getElementById('prev').onclick=()=>show(index-1);document.getElementById('next').onclick=()=>show(index+1);show(0);
</script></body></html>""".replace("__PLAYERS__", player_payload)
    components.html(carousel_html, height=286, scrolling=False)
    controls = st.columns([1, 1])
    selected_team = controls[0].selectbox("Team", team_options, format_func=team_selector_label)
    selected_stage = controls[1].selectbox("Stage", ["All stages", "League", "Playoffs"])

    filtered = match_index.copy()
    if selected_team != "All teams":
        filtered = filtered[(filtered["team"] == selected_team) | (filtered["opponent"] == selected_team)]
    if selected_stage != "All stages":
        if selected_stage == "Playoffs":
            filtered = filtered[filtered["stage"].astype(str).str.startswith("Playoffs")]
        else:
            filtered = filtered[filtered["stage"] == selected_stage]

    selected_match_ids = set(filtered["match_id"].astype(str)) if "match_id" in filtered else set()
    filtered_innings = innings[innings["match_id"].astype(str).isin(selected_match_ids)]
    total_runs = int(filtered_innings["runs"].sum()) if not filtered_innings.empty else 0
    avg_rr = float(filtered_innings["run_rate"].mean()) if not filtered_innings.empty else 0.0
    sixes = int(filtered_innings["sixes"].sum()) if not filtered_innings.empty else 0
    league_count = int(matches["stage"].eq("League").sum())
    playoff_count = int(matches["stage"].ne("League").sum())
    cards = st.columns(4)
    cards[0].markdown(f'<div class="metric"><div class="metric-label">FIXTURES</div><div class="metric-value">{len(filtered)}</div><div class="metric-detail">in this view</div></div>', unsafe_allow_html=True)
    cards[1].markdown(f'<div class="metric"><div class="metric-label">RUNS SCORED</div><div class="metric-value">{total_runs:,}</div><div class="metric-detail">both innings</div></div>', unsafe_allow_html=True)
    cards[2].markdown(f'<div class="metric"><div class="metric-label">LEAGUE / PLAYOFFS</div><div class="metric-value">{league_count} / {playoff_count}</div><div class="metric-detail">season fixtures</div></div>', unsafe_allow_html=True)
    cards[3].markdown(f'<div class="metric"><div class="metric-label">SIXES</div><div class="metric-value">{sixes:,}</div><div class="metric-detail">in this view</div></div>', unsafe_allow_html=True)

    left, right = st.columns([1, 1.15])
    with left:
        st.markdown('<div class="section-title">Runs per match</div>', unsafe_allow_html=True)
        if filtered_innings.empty:
            st.info("No matches match those filters.")
        else:
            chart_data = (
                filtered_innings.groupby(["match_id", "date"], as_index=False)
                .agg(total_runs=("runs", "sum"))
                .sort_values("date")
            )
            chart_data["date"] = pd.to_datetime(chart_data["date"], errors="coerce")
            chart_data = chart_data.dropna(subset=["date"])
            if chart_data.empty:
                st.info("No dated match records are available for this chart.")
            else:
                base = alt.Chart(chart_data).encode(
                    x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", labelAngle=-35, tickCount=6)),
                    y=alt.Y(
                        "total_runs:Q", title="Combined innings runs",
                        scale=alt.Scale(domain=[0, float(chart_data["total_runs"].max()) * 1.12], nice=False),
                    ),
                    tooltip=[
                        alt.Tooltip("date:T", title="Match date", format="%B %d, %Y"),
                        alt.Tooltip("total_runs:Q", title="Total runs", format=","),
                    ],
                )
                area = base.mark_area(color="#8bc9e9", opacity=0.2, interpolate="monotone")
                line = base.mark_line(color="#1769aa", strokeWidth=3, interpolate="monotone")
                points = base.mark_point(color="#1769aa", filled=True, size=55)
                average = alt.Chart(pd.DataFrame({"average": [chart_data["total_runs"].mean()]})).mark_rule(
                    color="#e0a927", strokeDash=[5, 4], strokeWidth=1.5
                ).encode(y=alt.Y("average:Q"))
                runs_chart = (area + line + points + average).properties(height=300).configure_axis(
                    gridColor="#e8eef4", domain=False, tickColor="#dce6f0",
                    labelColor="#718096", titleColor="#52677d",
                ).configure_view(strokeOpacity=0).configure(background="#ffffff")
                st.altair_chart(runs_chart, width="stretch")
    with right:
        st.markdown('<div class="section-title">Recent results</div>', unsafe_allow_html=True)
        if filtered.empty:
            st.markdown('<div class="panel">Try widening the filters to see results.</div>', unsafe_allow_html=True)
        else:
            recent = filtered.sort_values("date", ascending=False).head(5)
            recent_matches = [
                {
                    "date": str(row.date), "stage": str(row.stage), "venue": str(row.venue),
                    "team_badge": team_badge_payload(row.team), "opponent_badge": team_badge_payload(row.opponent),
                    "scorecard": shorten_team_names(row.scorecard),
                    "result": shorten_team_names(row.result),
                    "player": str(row.player_of_match),
                }
                for row in recent.itertuples(index=False)
            ]
            recent_payload = json.dumps(recent_matches, ensure_ascii=True).replace("</", "<\\/")
            recent_html = r"""<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;padding:2px;font-family:Arial,sans-serif;color:#172b40}
.card{height:326px;border:1px solid #dce6f0;border-radius:14px;background:linear-gradient(145deg,#fff 0%,#f7fbff 100%);box-shadow:0 7px 25px #18395712;padding:20px 22px;display:flex;flex-direction:column;overflow:hidden}
@keyframes card-enter{from{opacity:.65;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}.card.enter{animation:card-enter .28s ease-out}
.top{display:flex;align-items:center;justify-content:space-between;gap:8px}.badge{font-size:10px;letter-spacing:1.3px;text-transform:uppercase;color:#1769aa;font-weight:700;background:#eaf4fb;padding:6px 9px;border-radius:20px}.date{font-size:12px;color:#738397}
.venue{font-size:12px;color:#738397;margin-top:8px;line-height:1.45;white-space:normal;overflow-wrap:anywhere;min-height:34px}
.teams{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:9px;margin-top:18px}.team{min-width:0}.team:last-child{text-align:right}.team-badge{display:inline-flex;align-items:center;justify-content:flex-start;gap:7px;max-width:100%;min-height:38px;padding:5px 10px;border:2px solid var(--team-accent);border-radius:10px;background:var(--team-bg);color:var(--team-text);font-size:14px;font-weight:700;line-height:1.15;overflow-wrap:anywhere}.team:last-child .team-badge{justify-content:flex-end}.team-logo{width:24px;height:24px;flex:0 0 24px;object-fit:contain;border-radius:50%;background:#fff;padding:2px}.vs{font-size:11px;font-weight:700;color:#8b99a8}
.scores{margin-top:15px;padding:12px 13px;border-radius:9px;background:#f0f5f9;color:#52677d;font-size:12px;line-height:1.65;min-height:54px}
.result{font-size:14px;font-weight:700;color:#1769aa;margin-top:12px;line-height:1.35}.pom{font-size:11px;color:#738397;margin-top:6px}
.bottom{display:flex;align-items:center;justify-content:space-between;margin-top:auto;padding-top:12px}.count{font-size:11px;color:#8291a0;font-weight:600}.controls{display:flex;align-items:center;gap:9px}.arrow{height:31px;width:31px;border:1px solid #d5e2ec;border-radius:50%;background:white;color:#1a5e8b;font-size:18px;cursor:pointer}.arrow:hover{background:#eaf4fb}.dots{display:flex;gap:5px}.dot{border:0;width:7px;height:7px;padding:0;border-radius:8px;background:#cbd8e2;cursor:pointer}.dot.active{width:19px;background:#1769aa}.progress{height:3px;background:#edf2f6;margin-top:7px;border-radius:4px;overflow:hidden}.bar{height:100%;width:0;background:#e8b83f}
@media(max-width:600px){.card{height:326px;padding:16px}.teams{margin-top:14px;gap:5px}.team-badge{gap:4px;padding:4px 6px;font-size:12px}.team-logo{width:20px;height:20px;flex-basis:20px}.scores{font-size:11px}}
</style></head><body><div class="card" role="region" aria-label="Recent match results slideshow">
<div class="top"><span class="badge" id="stage"></span><span class="date" id="date"></span></div><div class="venue" id="venue"></div>
<div class="teams"><div class="team" id="team"></div><span class="vs">VS</span><div class="team" id="opponent"></div></div>
<div class="scores" id="scores"></div><div class="result" id="result"></div><div class="pom" id="pom"></div>
<div class="bottom"><div class="count" id="count"></div><div class="controls"><button class="arrow" id="prev" aria-label="Previous match">‹</button><div class="dots" id="dots"></div><button class="arrow" id="next" aria-label="Next match">›</button></div></div><div class="progress"><div class="bar" id="bar"></div></div>
</div><script>
const matches=__MATCHES__;let index=0,timer;const put=(id,value)=>document.getElementById(id).textContent=value;
function renderTeam(id,data){const root=document.getElementById(id);root.replaceChildren();const badge=document.createElement('span');badge.className='team-badge';badge.style.setProperty('--team-bg',data.background);badge.style.setProperty('--team-text',data.text);badge.style.setProperty('--team-accent',data.accent);if(data.logo){const logo=document.createElement('img');logo.className='team-logo';logo.src='data:'+data.logo_mime+';base64,'+data.logo;logo.alt='';badge.appendChild(logo)}badge.appendChild(document.createTextNode(data.code));root.appendChild(badge)}
function show(n){index=(n+matches.length)%matches.length;const m=matches[index];put('stage',m.stage);put('date',m.date);put('venue',m.venue);renderTeam('team',m.team_badge);renderTeam('opponent',m.opponent_badge);put('scores',m.scorecard);put('result',m.result);put('pom',m.player&&m.player!=='nan'?'Player of the match · '+m.player:'');put('count',String(index+1).padStart(2,'0')+' / '+String(matches.length).padStart(2,'0'));const card=document.querySelector('.card');card.classList.remove('enter');void card.offsetWidth;card.classList.add('enter');const dots=document.getElementById('dots');dots.replaceChildren();matches.forEach((_,i)=>{const d=document.createElement('button');d.className='dot'+(i===index?' active':'');d.setAttribute('aria-label','Show match '+(i+1));d.onclick=()=>show(i);dots.appendChild(d)});const bar=document.getElementById('bar');bar.style.transition='none';bar.style.width='0';requestAnimationFrame(()=>requestAnimationFrame(()=>{bar.style.transition='width 5s linear';bar.style.width='100%'}));clearTimeout(timer);timer=setTimeout(()=>show(index+1),5000)}
document.getElementById('prev').onclick=()=>show(index-1);document.getElementById('next').onclick=()=>show(index+1);show(0);
</script></body></html>""".replace("__MATCHES__", recent_payload)
            components.html(recent_html, height=336, scrolling=False)
    if not filtered_innings.empty:
        st.caption(f"Average innings run rate in this view: {avg_rr:.2f}")

elif section == "Match index":
    heading("FIXTURES · SCORECARDS · BALL BY BALL", "Match index", "Browse every fixture, then open its innings, batting, bowling, over, and delivery details.")
    filters = st.columns([1, 1, 2])
    stage_filter = filters[0].selectbox("Stage", ["All stages", "League", "Playoffs"])
    team_filter = filters[1].selectbox("Team", team_options, format_func=team_selector_label)
    fixture_search = filters[2].text_input("Search fixtures", placeholder="Opponent, venue, player, or date")
    fixture_view = match_index.copy()
    if stage_filter == "League":
        fixture_view = fixture_view[fixture_view["stage"] == "League"]
    elif stage_filter == "Playoffs":
        fixture_view = fixture_view[fixture_view["stage"] != "League"]
    if team_filter != "All teams":
        fixture_view = fixture_view[(fixture_view["team"] == team_filter) | (fixture_view["opponent"] == team_filter)]
    if fixture_search.strip():
        searchable = team_search_mask(fixture_view, fixture_search.strip())
        fixture_view = fixture_view[searchable]
    st.caption(f"{len(fixture_view)} of {len(match_index)} fixtures")
    st.dataframe(
        style_team_columns(fixture_view.sort_values("date", ascending=False)[["date", "stage", "team", "opponent", "scorecard", "result", "player_of_match", "venue"]]),
        width="stretch",
        hide_index=True,
    )
    if fixture_view.empty:
        st.info("No fixtures match these filters.")
    else:
        fixture_options = fixture_view.sort_values("date", ascending=False)
        fixture_labels = {
            str(row.match_id): f"{row.date} · {team_abbreviation(row.team)} v {team_abbreviation(row.opponent)} · {row.venue}"
            for row in fixture_options.itertuples(index=False)
        }
        selected_match_id = st.selectbox(
            "Inspect a match",
            options=list(fixture_labels),
            format_func=fixture_labels.get,
            key="match_detail_selector",
        )
        selected_match = fixture_options[fixture_options["match_id"].astype(str).eq(selected_match_id)].iloc[0]
        selected_innings = innings[innings["match_id"].astype(str).eq(selected_match_id)].sort_values("innings")
        selected_batting = match_batting[match_batting["match_id"].astype(str).eq(selected_match_id)].sort_values(["innings", "runs"], ascending=[True, False])
        selected_bowling = match_bowling[match_bowling["match_id"].astype(str).eq(selected_match_id)].sort_values(["innings", "wickets", "economy"], ascending=[True, False, True])
        selected_deliveries = deliveries[deliveries["match_id"].astype(str).eq(selected_match_id)].sort_values(["innings", "over", "ball"])

        st.markdown('<div class="section-title">Match details</div>', unsafe_allow_html=True)
        st.caption(f"{selected_match['date']} · {selected_match['stage']} · {selected_match['venue']} · {shorten_team_names(selected_match['result'])} · Player of the match: {selected_match['player_of_match']}")
        score_columns = st.columns(max(1, len(selected_innings)))
        for index, row in enumerate(selected_innings.itertuples(index=False)):
            with score_columns[index]:
                metric(
                    f"Innings {row.innings} · {team_abbreviation(row.batting_team)}",
                    f"{int(row.runs)}/{int(row.wickets)}",
                    f"{row.overs:g} overs · RR {row.run_rate:.2f} · {int(row.fours)} fours · {int(row.sixes)} sixes",
                )

        detail_tabs = st.tabs(["Innings", "Batting", "Bowling", "Overs", "Ball by ball"])
        with detail_tabs[0]:
            st.dataframe(
                style_team_columns(selected_innings[["innings", "batting_team", "bowling_team", "runs", "wickets", "overs", "legal_balls", "run_rate", "fours", "sixes", "extras", "dot_balls"]]),
                width="stretch",
                hide_index=True,
            )
        with detail_tabs[1]:
            st.dataframe(style_team_columns(selected_batting), width="stretch", hide_index=True)
        with detail_tabs[2]:
            st.dataframe(style_team_columns(selected_bowling), width="stretch", hide_index=True)
        with detail_tabs[3]:
            over_summary = summarize_overs(selected_deliveries)
            st.dataframe(style_team_columns(over_summary), width="stretch", hide_index=True)
        with detail_tabs[4]:
            delivery_view = selected_deliveries.copy()
            delivery_view["over"] += 1
            delivery_view = delivery_view.rename(columns={
                "innings": "innings", "over": "over_number", "ball": "delivery",
                "batting_team": "batting_team", "bowling_team": "bowling_team",
                "batter": "batter", "bowler": "bowler", "non_striker": "non_striker",
                "batter_runs": "runs_off_bat", "extras": "extras", "total_runs": "total_runs",
                "wides": "wides", "noballs": "no_balls", "byes": "byes",
                "legbyes": "leg_byes", "penalty": "penalty", "is_four": "four",
                "is_six": "six", "wicket_kind": "wicket_kind", "player_out": "player_out",
                "fielders": "fielders",
            })
            delivery_columns = ["innings", "over_number", "delivery", "batting_team", "batter", "bowler", "non_striker", "runs_off_bat", "extras", "total_runs", "wides", "no_balls", "byes", "leg_byes", "penalty", "four", "six", "wicket_kind", "player_out", "fielders"]
            st.caption(f"{len(delivery_view)} deliveries across {len(selected_innings)} innings")
            st.dataframe(style_team_columns(delivery_view[delivery_columns]), width="stretch", hide_index=True)
            st.download_button(
                "Download this match's ball-by-ball CSV",
                data=selected_deliveries.to_csv(index=False).encode("utf-8"),
                file_name=f"ipl_2026_{selected_match_id}_deliveries.csv",
                mime="text/csv",
                key=f"download_deliveries_{selected_match_id}",
            )

elif section == "Ask the analyst":
    heading("GEMINI · IPL 2026", "The analyst", "Ask about match facts, player performance, team trends, or tactical ways to improve a side's chances.")
    st.markdown(
        '<div class="analyst-intro"><strong>Your IPL data, answered by Gemini</strong>'
        '<p>Ask in everyday language. Answers are grounded in the season database and can use follow-up context from this chat.</p></div>',
        unsafe_allow_html=True,
    )
    if not os.getenv("GEMINI_API_KEY"):
        st.markdown('<div class="callout">Gemini is not configured. Add <code>GEMINI_API_KEY</code> to <code>.env</code> or Streamlit secrets to enable generated answers.</div>', unsafe_allow_html=True)
    conversations = load_chat_conversations()
    conversation_ids = set(conversations["id"].astype(str)) if not conversations.empty else set()
    active_chat = st.session_state.get("analyst_chat_picker")
    if active_chat not in conversation_ids:
        active_chat = str(conversations.iloc[0]["id"]) if not conversations.empty else create_chat_conversation()
        st.session_state["analyst_chat_picker"] = active_chat

    conversation_heading, new_action, clear_action = st.columns([2.5, 1, 1])
    with conversation_heading:
        st.markdown('<div class="section-title">Chats</div>', unsafe_allow_html=True)
    with new_action:
        if st.button("New chat", icon="➕", width="stretch"):
            st.session_state["analyst_chat_picker"] = create_chat_conversation()
            st.rerun()

    titles = {
        str(row.id): (str(row.title) if str(row.title) != "New chat" else "New chat")
        for row in conversations.itertuples(index=False)
    }
    if active_chat not in titles:
        titles[active_chat] = "New chat"
    selected_chat = st.selectbox(
        "Choose a conversation",
        options=list(titles),
        format_func=lambda conversation_id: titles[conversation_id],
        key="analyst_chat_picker",
        label_visibility="collapsed",
    )
    chat_history = load_chat_history(selected_chat)
    with clear_action:
        if st.button("Clear chat", icon="🗑️", disabled=chat_history.empty, width="stretch"):
            clear_chat_history(selected_chat)
            st.rerun()
    for item in chat_history.tail(12).itertuples(index=False):
        with st.chat_message("user"):
            st.write(item.question)
        with st.chat_message("assistant"):
            st.write(item.answer)
            st.caption(item.mode)

    st.markdown('<div class="suggestion-label">Try asking</div>', unsafe_allow_html=True)
    suggested_questions = [
        "List all players of Chennai Super Kings",
        "Show the top batters for Punjab Kings",
        "What happened between Chennai and Bengaluru?",
        "Tell me about the Eliminator",
    ]
    suggestion_columns = st.columns(4)
    for index, (column, suggestion) in enumerate(zip(suggestion_columns, suggested_questions)):
        with column:
            if st.button(suggestion, key=f"analyst_suggestion_{index}", width="stretch"):
                st.session_state["analyst_suggested_prompt"] = suggestion
                st.rerun()

    prompt = st.chat_input("Ask about a player, team, match, or statistic...")
    if not prompt:
        prompt = st.session_state.pop("analyst_suggested_prompt", None)
    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Asking Gemini..."):
                try:
                    response, mode = answer_question(
                        prompt, matches, batters, bowlers, chat_history.tail(8),
                        innings=innings, deliveries=deliveries, fielding=fielding,
                        teams=team_stats, match_batting=match_batting,
                        match_bowling=match_bowling, metadata=dataset_metadata,
                        api_tables=api_tables,
                    )
                except Exception as error:
                    api_error = getattr(error, "cause", error)
                    error_stage = getattr(error, "stage", "Gemini request")
                    error_status = str(getattr(api_error, "status", getattr(error, "status", ""))).upper()
                    error_code = str(getattr(api_error, "code", getattr(error, "code", ""))).upper()
                    error_detail = str(api_error).casefold()
                    retryable_error = True
                    if error_status == "DEADLINE_EXCEEDED" or error_code == "504" or "timeout" in type(api_error).__name__.casefold():
                        st.error(f"Gemini {error_stage.lower()} timed out. Try again shortly. The question was not saved as an answer.")
                    elif error_code in {"429", "RESOURCE_EXHAUSTED", "TOO_MANY_REQUESTS"} or error_status in {"429", "RESOURCE_EXHAUSTED", "TOO_MANY_REQUESTS"}:
                        daily_quota = any(marker in error_detail for marker in ("per_day", "per day", "per-day", "free_tier", "free tier", "requests per day"))
                        if daily_quota:
                            st.error(f"Gemini {error_stage.lower()} was rejected because the configured Google AI project has exhausted its daily/free-tier quota. No answer was generated or saved. Wait for that quota to reset, or enable billing / use an API key from a project with available Gemini quota.")
                            st.link_button("Check Gemini usage and limits", "https://aistudio.google.com/rate-limit")
                            retryable_error = False
                        else:
                            st.error(f"Gemini {error_stage.lower()} was rate-limited (HTTP 429). Wait about a minute and retry. If it keeps happening, check that API key project's requests-per-minute and token quotas in Google AI Studio. The answer was not generated or saved.")
                    elif error_status == "UNAVAILABLE" or error_code in {"500", "502", "503"}:
                        st.error(f"Gemini {error_stage.lower()} is temporarily unavailable. Retry shortly; no answer was saved.")
                    else:
                        st.error(f"Gemini {error_stage.lower()} failed ({type(api_error).__name__}). Check the API key, model setting, or connection and try again.")
                    if retryable_error and st.button("Retry this question with Gemini", key=f"retry_gemini_{selected_chat}"):
                        st.session_state["analyst_suggested_prompt"] = prompt
                        st.rerun()
                else:
                    st.write(response)
                    st.caption(mode)
                    append_chat(prompt, response, mode, selected_chat)
                    st.rerun()

elif section == "Batting Index":
    heading("2026 SEASON", "Batting Index", "Batting performance across the 2026 IPL season.")
    search_player = st.text_input("Search batting index", placeholder="Batter name or team")
    player_view = batters.copy()
    if search_player.strip():
        mask = team_search_mask(player_view, search_player.strip())
        player_view = player_view[mask]
    if not player_view.empty:
        best = player_view.sort_values("runs", ascending=False).iloc[0]
        st.markdown(
            f'<div class="hero"><div class="eyebrow">LEADING RUN-SCORER IN THIS VIEW</div>'
            f'<h2>{best["player"]}</h2><p>{int(best["runs"])} runs across {int(best["matches"])} matches · '
            f'{team_abbreviation(best["team"])} · strike rate {float(best["strike_rate"]):.1f}</p></div>',
            unsafe_allow_html=True,
        )
    st.dataframe(style_team_columns(player_view.sort_values("runs", ascending=False)), width="stretch", hide_index=True)
    st.markdown('<div class="section-title">Your local data</div>', unsafe_allow_html=True)
    st.caption("Season records are stored in the local SQLite database.")
elif section == "Bowling index":
    heading("2026 SEASON", "Bowling index", "Compare wicket-taking, control, and innings-level bowling figures.")
    search_bowler = st.text_input("Search bowlers", placeholder="Bowler name or team")
    bowler_view = bowlers.copy()
    if search_bowler.strip():
        mask = team_search_mask(bowler_view, search_bowler.strip())
        bowler_view = bowler_view[mask]
    if not bowler_view.empty:
        leader = bowler_view.sort_values(["wickets", "economy"], ascending=[False, True]).iloc[0]
        wickets_col, economy_col, average_col = st.columns(3)
        wickets_col.markdown(f'<div class="metric"><div class="metric-label">WICKET LEADER</div><div class="metric-value">{leader["bowler"]}</div><div class="metric-detail">{int(leader["wickets"])} wickets · {team_abbreviation(leader["team"])}</div></div>', unsafe_allow_html=True)
        economy_col.markdown(f'<div class="metric"><div class="metric-label">ECONOMY</div><div class="metric-value">{float(leader["economy"]):.2f}</div><div class="metric-detail">leader row economy</div></div>', unsafe_allow_html=True)
        average_col.markdown(f'<div class="metric"><div class="metric-label">BOWLING AVERAGE</div><div class="metric-value">{float(leader["average"]):.2f}</div><div class="metric-detail">runs per wicket</div></div>', unsafe_allow_html=True)
    st.dataframe(style_team_columns(bowler_view.sort_values("wickets", ascending=False)), width="stretch", hide_index=True)
    st.caption("Season records are stored in the local SQLite database.")
elif section == "Team table":
    heading("2026 SEASON", "Team table", "Season standings and run-rate totals derived from recorded match innings.")
    st.dataframe(style_team_columns(team_stats.sort_values(["points", "net_run_rate"], ascending=[False, False])), width="stretch", hide_index=True)
elif section == "Fielding index":
    heading("2026 SEASON", "Fielding index", "Recorded catches, stumpings, and run-outs by player.")
    st.dataframe(style_team_columns(fielding.sort_values(["catches", "stumpings", "run_outs"], ascending=False)), width="stretch", hide_index=True)
