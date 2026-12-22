"""Step 1 (Tubes 2): Fast, version-locked, server-verified ingestion of MTA 2026 station-hour data.

Pulls directly aggregated station-hour ridership via SODA API SoQL on a locked Last-Modified
snapshot, verifies 100% daily ridership reconciliation against ungrouped MTA server totals,
runs quality assertions (no nulls, integer ridership >= 1, unique borough per complex,
on-the-hour timestamps, DST exclusion), and saves a compact offline Parquet dataset.
"""
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://data.ny.gov/resource/5wq4-mkjj.csv"
VERSION = "Fri, 18 Dec 2026 20:00:59 GMT"
START = pd.Timestamp("2026-01-01 00:00")
END = pd.Timestamp("2026-12-10 23:00")
DST_HOURS = [pd.Timestamp("2026-03-08 02:00"), pd.Timestamp("2026-11-01 01:00")]

OUT_DIR = Path("/content/tubes2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PARQUET_PATH = OUT_DIR / "mta_station_hour_2026_1218.parquet"
META_PATH = OUT_DIR / "ingestion_meta.json"


def soda(params: dict) -> pd.DataFrame:
    for attempt in range(30):
        try:
            r = requests.get(API, params=params, timeout=600)
            r.raise_for_status()
        except requests.RequestException:
            time.sleep(5)
            continue
        ver = r.headers.get("Last-Modified", "")
        if ver == VERSION:
            return pd.read_csv(io.StringIO(r.text), dtype={"station_complex_id": str})
        if ver and parsedate_to_datetime(ver) > parsedate_to_datetime(VERSION):
            raise RuntimeError(f"Server version advanced to {ver!r} (expected {VERSION!r})")
        time.sleep(5)
    raise RuntimeError(f"Could not lock server version {VERSION!r}")


def between(s: pd.Timestamp, e: pd.Timestamp) -> str:
    return f"transit_timestamp between '{s:%Y-%m-%dT%H:%M:%S}' and '{e:%Y-%m-%dT%H:%M:%S}'"


t0 = time.time()
print(f"Locking MTA snapshot: {VERSION}")
print(f"Period: {START} to {END}")

# 1. Server-side daily reference summary (ungrouped raw totals)
server_daily = soda({
    "$select": "date_trunc_ymd(transit_timestamp) AS day, count(*) AS raw_rows, sum(ridership) AS ridership",
    "$where": between(START, END),
    "$group": "day",
    "$order": "day",
    "$limit": 500,
})
server_daily["day"] = pd.to_datetime(server_daily["day"])
server_daily["raw_rows"] = server_daily["raw_rows"].astype("int64")
server_daily["ridership"] = server_daily["ridership"].round().astype("int64")
print(f"Server reference: {len(server_daily)} days | {server_daily['raw_rows'].sum():,} raw rows | {server_daily['ridership'].sum():,} total ridership")

# 2. Fetch station-hour aggregates in 2-week chunks via SoQL $group (fast, ~140k rows/chunk)
def fetch_chunk(start: pd.Timestamp) -> pd.DataFrame:
    end = min(start + pd.Timedelta(days=14) - pd.Timedelta(hours=1), END)
    df = soda({
        "$select": "transit_timestamp, station_complex_id, borough, sum(ridership) AS ridership",
        "$where": between(start, end),
        "$group": "transit_timestamp, station_complex_id, borough",
        "$order": "transit_timestamp, station_complex_id",
        "$limit": 500_000,
    })
    return df


starts = pd.date_range(START, END, freq="14D")
with ThreadPoolExecutor(max_workers=6) as pool:
    parts = list(pool.map(fetch_chunk, starts))

df = pd.concat(parts, ignore_index=True)
df["transit_timestamp"] = pd.to_datetime(df["transit_timestamp"])
print(f"Fetched {len(parts)} chunks -> {len(df):,} station-hour rows (incl. DST) in {time.time() - t0:.1f}s")

# 3. Also fetch station complex lookup (station_complex_id -> station_complex, borough, lat, lon)
stations_lu = soda({
    "$select": "station_complex_id, max(station_complex) AS station_complex, max(borough) AS borough, max(latitude) AS latitude, max(longitude) AS longitude",
    "$where": between(START, END),
    "$group": "station_complex_id",
    "$order": "station_complex_id",
    "$limit": 1000,
})
stations_lu.to_parquet(OUT_DIR / "stations_lookup.parquet", index=False)
print(f"Stations lookup: {len(stations_lu)} complexes saved.")

# 4. Strict verification against server daily totals & quality rules
assert df.isna().sum().sum() == 0, "Null values found!"
assert (df["ridership"] % 1 == 0).all(), "Non-integer ridership found!"
assert (df["ridership"] >= 1).all(), "Ridership < 1 found!"
assert (df["transit_timestamp"] == df["transit_timestamp"].dt.floor("h")).all(), "Off-hour timestamp found!"
assert df.duplicated(subset=["transit_timestamp", "station_complex_id"]).sum() == 0, "Duplicate (hour, station) keys!"
assert (df.groupby("station_complex_id")["borough"].nunique() == 1).all(), "Station mapped to >1 borough!"

df["ridership"] = df["ridership"].round().astype("int32")

local_daily = df.groupby(df["transit_timestamp"].dt.normalize())["ridership"].sum().rename("local_ridership")
recon = server_daily.merge(local_daily, left_on="day", right_index=True, how="left")
recon["match"] = recon["ridership"] == recon["local_ridership"]
matched_days = int(recon["match"].sum())
print(f"Daily reconciliation vs MTA server: {matched_days} / {len(recon)} days identical")
assert recon["match"].all(), f"Mismatch found: {recon[~recon['match']]}"

# 5. Exclude ambiguous DST double-hour (1 Nov 2026 01:00) consistent with Tubes 1
dst_mask = df["transit_timestamp"].isin(DST_HOURS)
dst_rows_excluded = int(dst_mask.sum())
df_clean = df.loc[~dst_mask].sort_values(["transit_timestamp", "station_complex_id"]).reset_index(drop=True)
df_clean["station_complex_id"] = df_clean["station_complex_id"].astype("category")
df_clean["borough"] = df_clean["borough"].astype("category")
df_clean["log_ridership"] = np.log1p(df_clean["ridership"]).astype("float32")

n_hours = df_clean["transit_timestamp"].nunique()
n_stations = df_clean["station_complex_id"].nunique()
grid_possible = n_hours * n_stations
grid_absent = grid_possible - len(df_clean)

df_clean.to_parquet(PARQUET_PATH, index=False)
size_mb = PARQUET_PATH.stat().st_size / 1e6

meta = {
    "version_last_modified": VERSION,
    "start": str(START),
    "end": str(END),
    "days": int(len(server_daily)),
    "server_raw_rows": int(server_daily["raw_rows"].sum()),
    "server_total_ridership": int(server_daily["ridership"].sum()),
    "reconciled_days": [matched_days, int(len(recon))],
    "station_hours_incl_dst": int(len(df)),
    "dst_station_hours_excluded": dst_rows_excluded,
    "station_hours_modeling": int(len(df_clean)),
    "unique_hours": int(n_hours),
    "unique_stations": int(n_stations),
    "grid_possible": int(grid_possible),
    "grid_absent": int(grid_absent),
    "grid_absent_pct": round(grid_absent / grid_possible * 100, 2),
    "parquet_size_mb": round(size_mb, 2),
    "skew_raw": round(float(df_clean["ridership"].skew()), 2),
    "skew_log": round(float(df_clean["log_ridership"].skew()), 2),
    "elapsed_sec": round(time.time() - t0, 1),
}
META_PATH.write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
print(f"Saved modeling Parquet: {PARQUET_PATH} ({size_mb:.2f} MB)")
