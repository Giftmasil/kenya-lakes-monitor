"""Read DAHITI satellite water-level files (task J3, Juliet).

DAHITI (https://dahiti.dgfi.tum.de) gives free water-level time series for many lakes after
registering. For each study lake that DAHITI covers, download the water-level time series
and save it as  data/raw/dahiti/{lake_id}.csv  (or .txt). This reader accepts the common
layouts: a date column (YYYY-MM-DD, with or without time, or a decimal year like 2015.37)
followed by a water-level column in metres; '#' comment lines and a header row are fine;
separators can be commas, semicolons, tabs or spaces.

Note: data/raw/ is not committed to GitHub. Keep the DAHITI files on the shared Drive under
kenya-lakes/raw/dahiti/ and pass --dahiti-dir when running the ranking.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def _to_datetime(col: pd.Series) -> pd.Series:
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().mean() > 0.9 and num.between(1980, 2035).mean() > 0.9:   # decimal years
        year = np.floor(num)
        start = pd.to_datetime(year.astype("Int64").astype(str) + "-01-01", errors="coerce")
        return start + pd.to_timedelta((num - year) * 365.25, unit="D")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(col, errors="coerce")


def read_dahiti(path) -> pd.DataFrame:
    """Return a DataFrame with columns date (datetime) and height_m (float), sorted by date."""
    lines = [ln.strip() for ln in Path(path).read_text(errors="ignore").splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    rows = [re.split(r"[;,\t]+|\s{2,}|\s(?=[-+]?\d)", ln) for ln in lines]
    rows = [[c.strip() for c in r if c.strip()] for r in rows]
    width = max(len(r) for r in rows)
    df = pd.DataFrame([r + [None] * (width - len(r)) for r in rows])

    date_col, best = None, 0.0
    for c in df.columns:
        ok = _to_datetime(df[c]).notna().mean()
        if ok > best:
            date_col, best = c, ok
    if date_col is None or best < 0.5:
        raise ValueError(f"{path}: could not find a date column")
    dates = _to_datetime(df[date_col])
    height = None
    for c in df.columns:
        if c == date_col:
            continue
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.notna().mean() > 0.5 and vals.median() > 50:      # lake levels are metres above sea level
            height = vals
            break
    if height is None:
        raise ValueError(f"{path}: could not find a water-level column")
    out = pd.DataFrame({"date": dates, "height_m": height}).dropna()
    return out.sort_values("date").reset_index(drop=True)


def yearly_levels(df: pd.DataFrame) -> pd.Series:
    """Mean water level per calendar year."""
    return df.groupby(df.date.dt.year).height_m.mean()


def load_all(dahiti_dir) -> dict[str, pd.Series]:
    """{lake_id: yearly mean level} for every file found in dahiti_dir."""
    out = {}
    if dahiti_dir is None or not Path(dahiti_dir).exists():
        return out
    for f in sorted(Path(dahiti_dir).glob("*")):
        if f.suffix.lower() in {".csv", ".txt", ".dat"}:
            try:
                out[f.stem.lower()] = yearly_levels(read_dahiti(f))
            except ValueError as e:
                print(f"  skipping {f.name}: {e}")
    return out
