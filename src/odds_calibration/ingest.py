"""Download and normalize historical match data from football-data.co.uk.

Free CSVs, one per league-season, with closing odds from several bookmakers.
Column reference: https://www.football-data.co.uk/notes.txt
"""

import os
import urllib.request

import pandas as pd

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"

# raw column -> our schema
KEEP = {
    "Date": "date",
    "HomeTeam": "home",
    "AwayTeam": "away",
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "FTR": "result",       # H / D / A
    "B365H": "odds_h",     # Bet365 closing odds
    "B365D": "odds_d",
    "B365A": "odds_a",
    "PSH": "ps_h",         # Pinnacle, sharper book, kept for comparison
    "PSD": "ps_d",
    "PSA": "ps_a",
}


def season_code(start_year: int) -> str:
    # 2023 -> "2324"
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


# The site 403s the default urllib User-Agent, so send a browser-like one.
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 " \
     "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"


def fetch_season(start_year: int, league: str = "E0", cache_dir: str = "data/raw") -> str:
    """Download one season's CSV if not already cached. Returns the local path.

    Seasons before ~2000 lack odds columns and some early ones lack Pinnacle;
    load_csv keeps whatever subset of KEEP is present rather than failing.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{league}_{season_code(start_year)}.csv")
    if os.path.exists(path):
        return path

    url = BASE_URL.format(season=season_code(start_year), league=league)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r, open(path, "wb") as f:
            f.write(r.read())
    except Exception:
        if os.path.exists(path):
            os.remove(path)   # never leave a truncated cache file behind
        raise
    return path


def load_csv(path: str) -> pd.DataFrame:
    """Normalize one raw CSV into our schema."""
    raw = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    cols = {k: v for k, v in KEEP.items() if k in raw.columns}
    df = raw[list(cols)].rename(columns=cols)

    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed", errors="coerce")
    for c in df.columns:
        if c.startswith(("odds_", "ps_")) or c.endswith("_goals"):
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # a row without a date, result, or full set of closing odds is unusable
    df = df.dropna(subset=["date", "result", "odds_h", "odds_d", "odds_a"])
    return df


def load_matches(start_years, league: str = "E0", cache_dir: str = "data/raw") -> pd.DataFrame:
    """Fetch + concat several seasons, sorted chronologically with a season tag."""
    frames = []
    for y in start_years:
        try:
            df = load_csv(fetch_season(y, league, cache_dir))
        except Exception as e:
            print(f"  skipping {league} {season_code(y)}: {type(e).__name__} {e}")
            continue
        if df.empty:
            print(f"  skipping {league} {season_code(y)}: no usable rows")
            continue
        df["season"] = y
        frames.append(df)

    if not frames:
        raise RuntimeError("no seasons loaded - check league code and network access")
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values("date").reset_index(drop=True)
