from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
TRACK_DIR = BASE_DIR / "track_id"
TRACK_FILE = TRACK_DIR / "track_id.csv"


def load_table() -> pd.DataFrame:
    if TRACK_FILE.exists():
        return pd.read_csv(TRACK_FILE)
    return pd.DataFrame(columns=["track_id", "song_name"])


def update_tracks(rows: list) -> None:
    """rows = list of dicts, each with 'song_name' + any feature columns.
    New songs get a permanent track_id; existing songs get columns updated."""
    if not rows:
        return

    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    table = load_table().set_index("song_name")
    new = pd.DataFrame(rows).set_index("song_name")

    next_number = len(table) + 1
    ids = []
    for song in new.index:
        if song in table.index:
            ids.append(table.loc[song, "track_id"])
        else:
            ids.append(f"T{next_number:04d}")
            next_number += 1
    new["track_id"] = ids

    table = new.combine_first(table).reset_index()
    first = ["track_id", "song_name"]
    table = table[first + [c for c in table.columns if c not in first]]
    table = table.sort_values("track_id")
    table.to_csv(TRACK_FILE, index=False)