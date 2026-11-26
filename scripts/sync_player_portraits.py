"""Fetch reusable Wikimedia Commons portraits for the season leader gallery."""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from io import BytesIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cricket_assistant.data_store import DATA_DIR, ROOT_DIR, insert_missing_player_portraits, load_batters, load_bowlers
from PIL import Image, ImageDraw, ImageFont


USER_AGENT = "BoundaryIPLGallery/1.0 (local IPL statistics dashboard)"
DISPLAY_NAMES = {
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
LOCAL_PORTRAITS = {
    "V Kohli": ("virat-kohli.jpg", "Virat Kohli", "https://commons.wikimedia.org/wiki/File:Virat_Kohli_in_PMO_New_Delhi.jpg", "Prime Minister's Office, Government of India", "GODL-India", "https://data.gov.in/sites/default/files/Gazette_Notification_OGDL.pdf"),
    "Shubman Gill": ("shubman-gill.jpg", "Shubman Gill", "https://commons.wikimedia.org/wiki/File:Shubman_Gill_2023_(cropped).jpg", "Bollywood Hungama", "CC BY 3.0", "https://creativecommons.org/licenses/by/3.0/"),
}


def _request(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=25) as response:
        return response.read()


def _commons_image(player: str) -> dict | None:
    query = urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": f'{player} cricket',
        "gsrnamespace": 6, "gsrlimit": 20, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": 500, "format": "json",
    })
    payload = json.loads(_request(f"https://commons.wikimedia.org/w/api.php?{query}"))
    pages = (payload.get("query") or {}).get("pages") or {}
    player_terms = set(re.findall(r"[a-z0-9]+", player.casefold()))
    candidates = []
    for page in pages.values():
        title = page.get("title", "")
        title_terms = set(re.findall(r"[a-z0-9]+", title.casefold()))
        overlap = len(player_terms & title_terms)
        # Avoid an unrelated result just because Commons ranked it highly.
        if overlap < max(1, len(player_terms) - 1):
            continue
        info = (page.get("imageinfo") or [{}])[0]
        metadata = info.get("extmetadata") or {}
        license_name = metadata.get("LicenseShortName", {}).get("value", "")
        license_url = metadata.get("LicenseUrl", {}).get("value", "")
        image_url = info.get("thumburl") or info.get("url")
        if not image_url or not license_name:
            continue
        attribution = metadata.get("Attribution", {}).get("value") or metadata.get("Artist", {}).get("value", "Wikimedia Commons contributor")
        source_url = "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"), safe="():,_'-")
        candidates.append((overlap, title, {
            "image_url": image_url,
            "mime_type": "image/jpeg" if ".jpg" in image_url.casefold() or ".jpeg" in image_url.casefold() else "image/png",
            "source_url": source_url,
            "attribution": re.sub(r"<[^>]+>", "", attribution),
            "license_name": re.sub(r"<[^>]+>", "", license_name),
            "license_url": license_url,
        }))
    if not candidates:
        return None
    selected = sorted(candidates, key=lambda value: (-value[0], value[1]))[0][2]
    selected["image"] = _request(selected.pop("image_url"))
    return selected


def _normalize_photo(image_bytes: bytes) -> bytes:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    width, height = image.size
    side = min(width, int(height * 0.78))
    left = max(0, (width - side) // 2)
    top = max(0, int((height - side / 0.78) * 0.25))
    image = image.crop((left, top, min(width, left + side), min(height, top + int(side / 0.78))))
    image = image.resize((480, 620), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format="JPEG", quality=86, optimize=True)
    return output.getvalue()


def _initials_avatar(player: str, index: int) -> bytes:
    """Create a clearly illustrated initials avatar when no licensed portrait is available."""
    palette = [(20, 73, 112), (30, 111, 133), (88, 73, 137), (33, 99, 82), (117, 80, 47)]
    background = palette[index % len(palette)]
    image = Image.new("RGB", (480, 620), tuple(int(channel * 0.55) for channel in background))
    draw = ImageDraw.Draw(image)
    for y in range(620):
        mix = y / 620
        color = tuple(round(channel * (0.55 + mix * 0.45)) for channel in background)
        draw.line((0, y, 480, y), fill=color)
    draw.ellipse((105, 92, 375, 362), fill=(232, 239, 242))
    draw.rounded_rectangle((45, 340, 435, 700), radius=170, fill=(232, 239, 242))
    initials = "".join(word[0] for word in re.findall(r"[A-Za-z]+", DISPLAY_NAMES.get(player, player))[:2]).upper()
    font_path = Path("C:/Windows/Fonts/arialbd.ttf")
    font = ImageFont.truetype(str(font_path), 82) if font_path.exists() else ImageFont.load_default()
    box = draw.textbbox((0, 0), initials, font=font)
    draw.rounded_rectangle((160, 475, 320, 570), radius=22, fill=(255, 255, 255))
    draw.text((240 - (box[2] - box[0]) / 2, 491), initials, fill=background, font=font)
    output = BytesIO()
    image.save(output, format="JPEG", quality=85, optimize=True)
    return output.getvalue()


def main() -> None:
    batters = load_batters().sort_values(["runs", "strike_rate"], ascending=[False, False])
    bowlers = load_bowlers().sort_values(["wickets", "economy"], ascending=[False, True])
    selected: list[tuple[str, str]] = []
    seen: set[str] = set()
    for _, row in batters.iterrows():
        player = str(row["player"])
        if player not in seen:
            selected.append((player, str(row["team"])))
            seen.add(player)
        if len(selected) >= 10:
            break
    for _, row in bowlers.iterrows():
        player = str(row["bowler"])
        if player not in seen:
            selected.append((player, str(row["team"])))
            seen.add(player)
        if len(selected) >= 15:
            break

    portraits = []
    portrait_directory = DATA_DIR / "player_portraits"
    portrait_directory.mkdir(parents=True, exist_ok=True)
    for index, (player, team) in enumerate(selected):
        display_name = DISPLAY_NAMES.get(player, player)
        if player in LOCAL_PORTRAITS:
            filename, attribution, source_url, credit, license_name, license_url = LOCAL_PORTRAITS[player]
            source = {
                "image": (Path(__file__).resolve().parents[1] / "assets" / "player_portraits" / filename).read_bytes(),
                "mime_type": "image/jpeg", "source_url": source_url, "attribution": f"{attribution}; photo by {credit}",
                "license_name": license_name, "license_url": license_url,
            }
        else:
            try:
                source = _commons_image(display_name)
            except Exception as error:
                print(f"Could not fetch {display_name}: {type(error).__name__}: {error}", file=sys.stderr)
                source = None
            time.sleep(1.2)
        if source is None:
            source = {
                "image": _initials_avatar(player, index), "mime_type": "image/jpeg",
                "source_url": "", "attribution": "Original illustrated initials avatar generated for Boundary.",
                "license_name": "Original Boundary artwork", "license_url": "",
            }
            print(f"Using an illustrated initials avatar for {display_name}; no clearly attributable Commons portrait found.")
        else:
            source["image"] = _normalize_photo(source["image"])
            source["mime_type"] = "image/jpeg"
        image_bytes = source["image"]
        safe_name = re.sub(r"[^a-z0-9]+", "-", player.casefold()).strip("-") or "player"
        image_file = portrait_directory / f"{safe_name}.jpg"
        image_file.write_bytes(image_bytes)
        portraits.append({"player": player, "team": team, "image_path": image_file.relative_to(ROOT_DIR).as_posix()})
        print(f"Saved image file for {display_name}")

    insert_missing_player_portraits(portraits)
    print(f"Added paths for {len(portraits)} player images to the SQLite database.")


if __name__ == "__main__":
    main()
