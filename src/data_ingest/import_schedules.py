# pulls games/schedules
import nfl_data_py as nfl
import pandas as pd
from src.utils.config import RAW_DIR
from src.utils.helpers import ensure_dirs

GAMES_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"

def import_schedules(seasons):
    ensure_dirs([RAW_DIR])
    print(f"Loading schedules for seasons: {seasons}")
    frames = []
    failed = []
    for season in sorted(set(int(s) for s in seasons)):
        try:
            frames.append(nfl.import_schedules([season]))
        except Exception as exc:
            print(f"Skipping unavailable schedule for season {season}: {exc}")
            failed.append(season)
    if failed:
        # nfl_data_py's per-season schedule URL may be dead; use the nflverse games file.
        try:
            games = pd.read_csv(GAMES_URL)
            fallback = games[games["season"].isin(failed)]
            if not fallback.empty:
                print(f"Loaded schedules for {sorted(failed)} from {GAMES_URL}")
                frames.append(fallback)
        except Exception as exc:
            print(f"Fallback schedule fetch failed: {exc}")
    if not frames:
        raise ValueError("No schedules are available for the requested seasons.")
    sched = pd.concat(frames, ignore_index=True)
    # Keep regular season + all postseason rounds; drop preseason.
    # nfl_data_py uses game_type values like: REG, WC, DIV, CON, SB, PRE
    sched = sched[sched["game_type"].isin(["REG", "WC", "DIV", "CON", "SB"])].copy()
    # Rename a few columns to keep things clear
    sched = sched.rename(
        columns={
            "home_team": "home_team",
            "away_team": "away_team",
            "home_score": "home_score",
            "away_score": "away_score",
        }
    )
    out_path = RAW_DIR / f"schedules_{min(seasons)}_{max(seasons)}.csv"
    sched.to_csv(out_path, index=False)
    print(f"Saved schedules to {out_path}")
    return sched

