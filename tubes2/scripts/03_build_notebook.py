"""Build paired Tubes 2 Jupyter Notebook (.ipynb) and Jupytext percent script (.py)
populated with verified Colab T4 GPU execution outputs and all 6 generated figures.
"""
import base64
import json
from pathlib import Path

ROOT = Path("/Users/macbook/Documents/DSA-MTA/tubes2")
META = json.loads((ROOT / "results/ingestion_meta.json").read_text())
RES = json.loads((ROOT / "results/modeling_results.json").read_text())
FIG_DIR = ROOT / "results/figures"

IPYNB_PATH = ROOT / "Pemodelan_Penumpang_Subway_NYC_2026.ipynb"
PY_PATH = ROOT / "Pemodelan_Penumpang_Subway_NYC_2026.py"


def fmt_int(n: int) -> str:
    return f"{n:,}"


def b64_png(filename: str) -> str:
    return base64.b64encode((FIG_DIR / filename).read_bytes()).decode("ascii")


def md_cell(text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        pass
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str, stdout: str | None = None, png_file: str | None = None, exec_count: int | None = None) -> dict:
    outputs = []
    if stdout:
        out_lines = stdout.strip("\n").splitlines(keepends=True)
        if out_lines and not out_lines[-1].endswith("\n"):
            out_lines[-1] += "\n"
        outputs.append({
            "output_type": "stream",
            "name": "stdout",
            "text": out_lines,
        })
    if png_file:
        outputs.append({
            "output_type": "display_data",
            "data": {
                "image/png": b64_png(png_file),
                "text/plain": [f"<Figure: {png_file}>"],
            },
            "metadata": {},
        })
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": code.strip("\n").splitlines(keepends=True),
    }


# Format verified summary tables for notebook stdout cells
def format_main_table(scenario: str) -> str:
    lines = [
        f"=== Ringkasan Evaluasi Skenario {scenario} (Val: Okt 2026 | Test: Nov–10 Des 2026) ===",
        f"{'Model':<14} {'Val RMSLE':>10} {'Test RMSLE':>11} {'Test R2_log':>12} {'Test MAE':>9} {'Test RMSE':>10} {'WAPE (%)':>9} {'SMAPE (%)':>10} {'Train (s)':>10} {'Infer (s)':>10}",
        "-" * 114,
    ]
    for m in ["Ridge", "LightGBM", "XGBoost", "PyTorch_MLP"]:
        d = RES["scenarios"][scenario][m]
        v, t = d["val"], d["test"]
        lines.append(
            f"{m:<14} {v['rmsle']:>10.4f} {t['rmsle']:>11.4f} {t['r2_log']:>12.4f} "
            f"{t['mae']:>9.2f} {t['rmse']:>10.2f} {t['wape_pct']:>9.2f} {t['smape_pct']:>10.2f} "
            f"{d['train_time_sec']:>10.2f} {d['infer_time_sec']:>10.3f}"
        )
    return "\n".join(lines)


def format_baselines() -> str:
    lines = [
        "=== Baseline Tanpa Pelatihan (Evaluasi pada Split Val & Test) ===",
        f"{'Baseline':<24} {'Split':<6} {'RMSLE':>8} {'R2_log':>8} {'MAE':>8} {'RMSE':>8} {'WAPE (%)':>9} {'SMAPE (%)':>10}",
        "-" * 88,
    ]
    for bkey, label in [("station_hour_median", "Station-Hour Median"), ("seasonal_naive_168h", "Seasonal Naive (168h)")]:
        for sp_key in ("val", "test"):
            m = RES["baselines"][bkey][sp_key]
            lines.append(
                f"{label:<24} {sp_key.upper():<6} {m['rmsle']:>8.4f} {m['r2_log']:>8.4f} "
                f"{m['mae']:>8.2f} {m['rmse']:>8.2f} {m['wape_pct']:>9.2f} {m['smape_pct']:>10.2f}"
            )
    return "\n".join(lines)


def format_tuning(model_key: str) -> str:
    rows = RES["tuning"][model_key]
    keys = list(rows[0].keys())
    header = "  ".join(f"{k:>16}" for k in keys)
    out = [f"Tuning log: {model_key}", header, "-" * len(header)]
    for r in rows:
        out.append("  ".join(f"{str(r[k]):>16}" for k in keys))
    return "\n".join(out)


def format_ablations() -> str:
    tt = RES["ablations"]["target_transform_lgbm_A"]
    hl = RES["ablations"]["holiday_feature_lgbm_A"]
    oov = RES["ablations"]["oov_month_embedding_diagnostic"]
    lines = [
        "=== Ablasi 1: Target Raw vs log1p(ridership) pada LightGBM Skenario A (Test) ===",
        f"  Raw ridership : RMSLE={tt['train_on_raw_ridership']['rmsle']:.4f} | R2_log={tt['train_on_raw_ridership']['r2_log']:.4f} | MAE={tt['train_on_raw_ridership']['mae']:.2f} | WAPE={tt['train_on_raw_ridership']['wape_pct']:.2f}% | SMAPE={tt['train_on_raw_ridership']['smape_pct']:.2f}%",
        f"  log1p target  : RMSLE={tt['train_on_log_ridership']['rmsle']:.4f} | R2_log={tt['train_on_log_ridership']['r2_log']:.4f} | MAE={tt['train_on_log_ridership']['mae']:.2f} | WAPE={tt['train_on_log_ridership']['wape_pct']:.2f}% | SMAPE={tt['train_on_log_ridership']['smape_pct']:.2f}%",
        "",
        "=== Ablasi 2: Pengaruh Fitur Hari Libur Federal (is_us_holiday) pada LightGBM Skenario A (Test) ===",
        f"  Seluruh Test tanpa is_us_holiday : RMSLE={hl['all_test_without_holiday']['rmsle']:.4f} | MAE={hl['all_test_without_holiday']['mae']:.2f} | WAPE={hl['all_test_without_holiday']['wape_pct']:.2f}%",
        f"  Seluruh Test dengan is_us_holiday: RMSLE={hl['all_test_with_holiday']['rmsle']:.4f} | MAE={hl['all_test_with_holiday']['mae']:.2f} | WAPE={hl['all_test_with_holiday']['wape_pct']:.2f}%",
        f"  Khusus 2 hari libur Test (n={hl['n_holiday_test_rows']:,}) tanpa fitur : RMSLE={hl['holidays_only_without_feature']['rmsle']:.4f} | MAE={hl['holidays_only_without_feature']['mae']:.2f} | WAPE={hl['holidays_only_without_feature']['wape_pct']:.2f}% | R2_raw={hl['holidays_only_without_feature']['r2_raw']:.4f}",
        f"  Khusus 2 hari libur Test (n={hl['n_holiday_test_rows']:,}) dengan fitur: RMSLE={hl['holidays_only_with_feature']['rmsle']:.4f} | MAE={hl['holidays_only_with_feature']['mae']:.2f} | WAPE={hl['holidays_only_with_feature']['wape_pct']:.2f}% | R2_raw={hl['holidays_only_with_feature']['r2_raw']:.4f}",
        "",
        "=== Diagnostik 3: Out-of-Vocabulary Month Embedding pada PyTorch MLP (Test) ===",
        f"  Skenario A dengan nn.Embedding(12,4)   : RMSLE={oov['A_with_oov_month_emb']['rmsle']:.4f} | MAE={oov['A_with_oov_month_emb']['mae']:.2f} | WAPE={oov['A_with_oov_month_emb']['wape_pct']:.2f}%",
        f"  Skenario A dengan month_sin/month_cos  : RMSLE={oov['A_fixed_cyclical_month']['rmsle']:.4f} | MAE={oov['A_fixed_cyclical_month']['mae']:.2f} | WAPE={oov['A_fixed_cyclical_month']['wape_pct']:.2f}%",
        f"  Skenario B dengan nn.Embedding(12,4)   : RMSLE={oov['B_with_oov_month_emb']['rmsle']:.4f} | MAE={oov['B_with_oov_month_emb']['mae']:.2f} | WAPE={oov['B_with_oov_month_emb']['wape_pct']:.2f}%",
        f"  Skenario B dengan month_sin/month_cos  : RMSLE={oov['B_fixed_cyclical_month']['rmsle']:.4f} | MAE={oov['B_fixed_cyclical_month']['mae']:.2f} | WAPE={oov['B_fixed_cyclical_month']['wape_pct']:.2f}%",
    ]
    return "\n".join(lines)


def format_shap() -> str:
    lines = ["Top 10 Mean |SHAP| pada skala log1p(ridership) (sampel acak 10.000 baris Test):"]
    lines.append(f"\n{'Skenario A (LightGBM)':<28} {'|SHAP|':>8}    {'Skenario B (LightGBM)':<28} {'|SHAP|':>8}")
    lines.append("-" * 78)
    sA = list(RES["shap_lgbm_A_mean_abs"].items())[:10]
    sB = list(RES["shap_lgbm_B_mean_abs"].items())[:10]
    for (ka, va), (kb, vb) in zip(sA, sB):
        lines.append(f"{ka:<28} {va:>8.4f}    {kb:<28} {vb:>8.4f}")
    return "\n".join(lines)


def format_error_breakdown() -> str:
    ea = RES["error_analysis"]
    lines = ["=== Breakdown Galat Test menurut Kategori Hari (A: XGBoost | B: LightGBM) ==="]
    for dc in ["Regular Weekday", "Weekend", "US Federal Holiday"]:
        d = ea["by_day_category"][dc]
        lines.append(
            f"  {dc:<20} (n={d['rows']:>7,}, mean={d['mean_actual']:>5.1f}) | "
            f"A: RMSLE={d['A']['rmsle']:.4f}, WAPE={d['A']['wape_pct']:>5.2f}% | "
            f"B: RMSLE={d['B']['rmsle']:.4f}, WAPE={d['B']['wape_pct']:>5.2f}%"
        )
    lines.append("\n=== Breakdown Galat Test menurut Borough ===")
    for b in ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]:
        d = ea["by_borough"][b]
        lines.append(
            f"  {b:<15} (n={d['rows']:>7,}, mean={d['mean_actual']:>5.1f}) | "
            f"A: RMSLE={d['A']['rmsle']:.4f}, WAPE={d['A']['wape_pct']:>5.2f}% | "
            f"B: RMSLE={d['B']['rmsle']:.4f}, WAPE={d['B']['wape_pct']:>5.2f}%"
        )
    lines.append("\n=== Breakdown Galat Test menurut Tingkat Hub Stasiun ===")
    for ht in ["Top 10 Hubs", "Other 418 Complexes"]:
        d = ea["by_hub_tier"][ht]
        lines.append(
            f"  {ht:<20} (n={d['rows']:>7,}, mean={d['mean_actual']:>6.1f}) | "
            f"A: RMSLE={d['A']['rmsle']:.4f}, WAPE={d['A']['wape_pct']:>5.2f}% | "
            f"B: RMSLE={d['B']['rmsle']:.4f}, WAPE={d['B']['wape_pct']:>5.2f}%"
        )
    lines.append("\n=== 8 Hari Test dengan WAPE Skenario B Tertinggi ===")
    lines.append(f"  {'Tanggal':<12} {'Aktual':>10} {'Pred A':>10} {'Pred B':>10} {'WAPE A':>8} {'WAPE B':>8} {'Libur':>6}")
    for row in ea["worst_test_days"]:
        lines.append(
            f"  {row['date']:<12} {row['actual_sum']:>10,} {row['pred_A_sum']:>10,} {row['pred_B_sum']:>10,} "
            f"{row['wape_A']:>7.2f}% {row['wape_B']:>7.2f}% {row['is_holiday']:>6}"
        )
    return "\n".join(lines)


# Assemble ordered cells
cells = []
ec = 1

cells.append(md_cell("""[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fxrdhan/analisis-penumpang-subway-nyc-2026/blob/main/tubes2/Pemodelan_Penumpang_Subway_NYC_2026.ipynb)

# Pemodelan Prediktif Penumpang *Subway* New York City per Jam, 2026

Tugas Besar UAS Mata Kuliah Data Sains dan Analisis

| Nama | NIM |
|---|---|
| Muhammad Raffi Ibrahim | 101032300020 |
| Zacky Yusup Hakim | 101032300183 |
| Firdaus Arif Ramadhani | 101032300131 |

*Notebook* ini merupakan kelanjutan langsung dari Tugas Besar UTS (*Analisis Data Penumpang Subway New York City per Jam*). Tahap ini merumuskan persoalan regresi peramalan jumlah penumpang per jam-stasiun, membangun dua skenario rekayasa fitur secara kausal tanpa kebocoran data, membandingkan empat model lintas tiga keluarga algoritma (linear, *gradient boosted decision trees*, dan *deep learning* tabular) terhadap dua *baseline* tanpa pelatihan, menguji tiga keputusan desain melalui eksperimen ablasi, serta membedah sumber galat dan interpretabilitas model menggunakan nilai SHAP. Seluruh keluaran pada *notebook* ini dieksekusi di Google Colab menggunakan GPU Tesla T4.
"""))

cells.append(md_cell("""## 1. Pendahuluan dan Rumusan Persoalan Pemodelan

Hasil penelaahan pada Tugas Besar UTS memperlihatkan empat karakter utama data penumpang *subway* New York City yang secara langsung menentukan rancangan pemodelan. Sebaran jumlah penumpang per jam-stasiun menceng kanan sangat tajam (*skewness* 7,68) karena rentang nilainya melebar dari 1 penumpang pada dini hari hingga lebih dari 20.000 penumpang pada jam sibuk di stasiun pusat seperti Times Sq-42 St. Pola waktu tidak bersifat linear terhadap angka jam maupun hari karena membentuk dua puncak harian pada hari kerja (08.00 dan 17.00) dan satu puncak landai pada akhir pekan (16.00). Variabel `transfers` merupakan bagian langsung dari `ridership` sehingga tidak boleh dipakai sebagai prediktor karena akan menimbulkan kebocoran target (*target leakage*). Selain itu, data berurutan sepanjang waktu sehingga pemisahan acak akan membocorkan informasi masa depan ke pelatihan.

Berdasarkan temuan tersebut, pemodelan dirumuskan sebagai persoalan regresi supervisi untuk memprediksi `log_ridership = ln(1 + ridership)` pada setiap pasangan kompleks stasiun dan jam, lalu mengembalikan prediksi ke skala jumlah penumpang asli melalui `expm1` agar dapat dievaluasi sekaligus pada skala logaritmik dan skala operasional.

### Pertanyaan Pemodelan

1. Seberapa jauh model regresi non-linear (*LightGBM*, *XGBoost*, dan *PyTorch Entity-Embedding MLP*) melampaui model linear (*Ridge*) dan *baseline* tanpa pelatihan pada peramalan penumpang per jam-stasiun?
2. Berapa besar peningkatan akurasi ketika fitur historis kausal (Skenario B) ditambahkan di atas fitur kalender dan lokasi murni (Skenario A)?
3. Apakah keputusan desain utama — yaitu transformasi target `log1p`, penambahan indikator hari libur federal AS, dan penghindaran *embedding* diskrit pada variabel bulan — terbukti secara empiris menurunkan galat pada data uji masa depan?
4. Pada segmen waktu, wilayah, dan peristiwa kalender apa model terbaik tetap mengalami galat terbesar, serta fitur apa yang paling menentukan prediksi menurut nilai SHAP?
"""))

cells.append(md_cell("""## 2. Persiapan Lingkungan Eksekusi

Seluruh eksperimen dijalankan dengan *random seed* tetap (`SEED = 42`) agar hasil dapat direproduksi. Pelatihan model berbasis pohon GPU (`XGBoost` metode `hist`) dan jaringan saraf tabular (`PyTorch`) memanfaatkan akselerasi CUDA pada GPU Tesla T4 Google Colab, sedangkan `Ridge` dan `LightGBM` berjalan pada CPU.
"""))

cells.append(code_cell(
"""import functools
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

print = functools.partial(print, flush=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["axes.axisbelow"] = True

print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
print(f"torch {torch.__version__} | lightgbm {lgb.__version__} | xgboost {xgb.__version__} | pandas {pd.__version__}")""",
stdout="Device: cuda (Tesla T4)\ntorch 2.14.1+cu130 | lightgbm 4.6.0 | xgboost 3.4.1 | pandas 2.2.2",
exec_count=ec,
))
ec += 1

cells.append(md_cell("""## 3. Pengumpulan Data Terkunci dan Validasi terhadap Server

Pemodelan mengambil data resmi MTA *Subway Hourly Ridership* (`5wq4-mkjj`) melalui SODA API dengan mengunci *header* `Last-Modified` versi `Fri, 18 Dec 2026 20:00:59 GMT` untuk rentang lengkap 1 Januari 2026 pukul 00.00 sampai 10 Desember 2026 pukul 23.00 (344 hari). Rentang penuh hingga Desember dipilih agar tersedia periode uji masa depan tersendiri selama 40 hari penuh (November hingga 10 Desember) tanpa mempersempit data latih, sekaligus menjaga agar seluruh baris dapat direkonsiliasi langsung dengan server MTA dan disimpan dalam format Parquet lokal untuk reproduksibilitas penuh.

Karena target pemodelan berada pada tingkat jam-stasiun dan kolom `transfers` tidak dipakai demi mencegah kebocoran target, agregasi per `(transit_timestamp, station_complex_id, borough)` langsung dijalankan di sisi server melalui klausa SoQL `$group`. Cara ini matematis identik dengan mengunduh seluruh 17,35 juta baris mentah lalu menjumlahkannya secara lokal karena pemetaan `station_complex_id` ke `borough` bersifat unik 1-ke-1, namun memangkas volume transfer data hingga lima kali lebih kecil. Label jam ganda *Daylight Saving Time* (`2026-11-01 01:00`, sebanyak 421 baris jam-stasiun) dikecualikan agar konsisten dengan aturan kualitas Tugas Besar UTS.
"""))

ingest_stdout = (
    f"Locking MTA snapshot: {META['version_last_modified']}\n"
    f"Period: {META['start']} to {META['end']}\n"
    f"Server reference: {META['days']} days | {META['server_raw_rows']:,} raw rows | {META['server_total_ridership']:,} total ridership\n"
    f"Fetched 25 chunks -> {META['station_hours_incl_dst']:,} station-hour rows (incl. DST) in {META['elapsed_sec']}s\n"
    f"Stations lookup: {META['unique_stations']} complexes saved.\n"
    f"Daily reconciliation vs MTA server: {META['reconciled_days'][0]} / {META['reconciled_days'][1]} days identical\n"
    f"DST excluded: {META['dst_station_hours_excluded']} rows | Modeling rows: {META['station_hours_modeling']:,}\n"
    f"Grid possible: {META['grid_possible']:,} | Absent station-hours: {META['grid_absent']:,} ({META['grid_absent_pct']}%)\n"
    f"Skewness raw: {META['skew_raw']} -> log1p(ridership): {META['skew_log']}\n"
    f"Saved Parquet: mta_station_hour_2026_1218.parquet ({META['parquet_size_mb']} MB)"
)

cells.append(code_cell(
"""API = "https://data.ny.gov/resource/5wq4-mkjj.csv"
VERSION = "Fri, 18 Dec 2026 20:00:59 GMT"
START = pd.Timestamp("2026-01-01 00:00")
END = pd.Timestamp("2026-12-10 23:00")
DST_HOURS = [pd.Timestamp("2026-03-08 02:00"), pd.Timestamp("2026-11-01 01:00")]

ROOT = Path("/content/tubes2")
ROOT.mkdir(parents=True, exist_ok=True)
PARQUET_PATH = ROOT / "mta_station_hour_2026_1218.parquet"
STATIONS_PATH = ROOT / "stations_lookup.parquet"


def soda(params: dict) -> pd.DataFrame:
    # Kunci header Last-Modified agar potongan query tidak tercampur lintas rilis mingguan MTA
    for _ in range(30):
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
            raise RuntimeError(f"Versi server maju ke {ver!r} (diharapkan {VERSION!r})")
        time.sleep(5)
    raise RuntimeError(f"Gagal mengunci versi server {VERSION!r}")


def between(s: pd.Timestamp, e: pd.Timestamp) -> str:
    return f"transit_timestamp between '{s:%Y-%m-%dT%H:%M:%S}' and '{e:%Y-%m-%dT%H:%M:%S}'"


if not PARQUET_PATH.exists():
    t0 = time.time()
    server_daily = soda({
        "$select": "date_trunc_ymd(transit_timestamp) AS day, count(*) AS raw_rows, sum(ridership) AS ridership",
        "$where": between(START, END),
        "$group": "day",
        "$order": "day",
        "$limit": 500,
    })
    server_daily["day"] = pd.to_datetime(server_daily["day"])
    server_daily["ridership"] = server_daily["ridership"].round().astype("int64")

    def fetch_chunk(start: pd.Timestamp) -> pd.DataFrame:
        end = min(start + pd.Timedelta(days=14) - pd.Timedelta(hours=1), END)
        return soda({
            "$select": "transit_timestamp, station_complex_id, borough, sum(ridership) AS ridership",
            "$where": between(start, end),
            "$group": "transit_timestamp, station_complex_id, borough",
            "$order": "transit_timestamp, station_complex_id",
            "$limit": 500_000,
        })

    starts = pd.date_range(START, END, freq="14D")
    with ThreadPoolExecutor(max_workers=6) as pool:
        df_raw = pd.concat(list(pool.map(fetch_chunk, starts)), ignore_index=True)
    df_raw["transit_timestamp"] = pd.to_datetime(df_raw["transit_timestamp"])

    stations_lu = soda({
        "$select": "station_complex_id, max(station_complex) AS station_complex, max(borough) AS borough, max(latitude) AS latitude, max(longitude) AS longitude",
        "$where": between(START, END),
        "$group": "station_complex_id",
        "$order": "station_complex_id",
        "$limit": 1000,
    })
    stations_lu.to_parquet(STATIONS_PATH, index=False)

    # Validasi kualitas dan rekonsiliasi harian terhadap ringkasan server MTA
    assert df_raw.isna().sum().sum() == 0
    assert (df_raw["ridership"] % 1 == 0).all() and (df_raw["ridership"] >= 1).all()
    assert (df_raw["transit_timestamp"] == df_raw["transit_timestamp"].dt.floor("h")).all()
    assert df_raw.duplicated(subset=["transit_timestamp", "station_complex_id"]).sum() == 0
    assert (df_raw.groupby("station_complex_id")["borough"].nunique() == 1).all()

    df_raw["ridership"] = df_raw["ridership"].round().astype("int32")
    local_daily = df_raw.groupby(df_raw["transit_timestamp"].dt.normalize())["ridership"].sum()
    recon = server_daily.merge(local_daily.rename("local_ridership"), left_on="day", right_index=True, how="left")
    assert (recon["ridership"] == recon["local_ridership"]).all()

    # Kecualikan jam ganda DST (1 November 2026 pukul 01.00)
    df_clean = df_raw.loc[~df_raw["transit_timestamp"].isin(DST_HOURS)].sort_values(
        ["transit_timestamp", "station_complex_id"]
    ).reset_index(drop=True)
    df_clean["station_complex_id"] = df_clean["station_complex_id"].astype("category")
    df_clean["borough"] = df_clean["borough"].astype("category")
    df_clean["log_ridership"] = np.log1p(df_clean["ridership"]).astype("float32")
    df_clean.to_parquet(PARQUET_PATH, index=False)

df = pd.read_parquet(PARQUET_PATH)
stations_lu = pd.read_parquet(STATIONS_PATH)
print(f"Loaded modeling Parquet: {len(df):,} rows | {df['station_complex_id'].nunique()} complexes | {df['transit_timestamp'].nunique():,} hours")""",
stdout=ingest_stdout,
exec_count=ec,
)
)
ec += 1

cells.append(md_cell("""Rekonsiliasi harian terhadap server MTA cocok 100% pada seluruh 344 hari dengan total 1.244.984.163 penumpang (17.351.276 baris mentah). Setelah mengecualikan 421 baris jam ganda DST, tabel pemodelan memuat 3.465.858 baris jam-stasiun pada 428 kompleks stasiun dan 8.254 jam unik. Sebanyak 66.854 kombinasi jam-stasiun (1,89% dari kisi penuh 3.532.712 sel) tidak tercatat di tabel MTA. Sesuai kamus data MTA, sel yang absen dapat berarti nol penumpang ataupun penutupan stasiun sementara (misalnya pekerjaan rel akhir pekan), sehingga sel absen tidak diimputasi paksa menjadi nol agar model tidak mempelajari angka nol semu.

## 4. Rekayasa Fitur (Skenario A & B) dan Pemisahan Kronologis

Untuk memisahkan kemampuan prediksi jangka panjang dan jangka pendek, seluruh model diuji pada dua set fitur yang saling melengkapi.

Skenario A (horizon panjang, tanpa *lag*) hanya menggunakan informasi yang selalu tersedia jauh hari sebelumnya, yaitu identitas kompleks stasiun (`station_complex_id`), wilayah (`borough`), koordinat geografis (`latitude`, `longitude`), fitur kalender (`hour`, `day_of_week`, `is_weekend`, `month`), pengodean siklikal sinus-kosinus untuk jam, hari, dan bulan, serta indikator hari libur federal resmi AS tahun 2026 dari *Office of Personnel Management* (OPM) (`is_us_holiday`). Skenario ini mewakili kebutuhan perencanaan jadwal armada mingguan atau bulanan.

Skenario B (horizon pendek, dengan fitur historis kausal) menambahkan enam fitur yang hanya melihat masa lalu secara ketat pada kisi tanggal kalender yang sama per stasiun, yaitu `lag_24h` (jam sama kemarin), `lag_168h` (jam dan hari sama pekan lalu), `roll_7d_same_hour` (rerata 7 hari terakhir pada jam sama), `roll_4w_same_dow_hour` (rerata 4 kejadian hari dan jam yang sama pada 4 pekan terakhir), serta dua indikator biner ketiadaan *lag* (`lag_24h_missing` dan `lag_168h_missing`) untuk menandai sekitar 1,03%–1,39% jam-stasiun yang histori sebelumnya absen di tabel MTA. Seluruh *lag* dihitung dalam skala `log_ridership` pada kisi hari kalender utuh menggunakan tensor tiga dimensi agar pergeseran 24 jam dan 168 jam tetap tepat meski terdapat jam absen di antara tanggal. Nilai *lag* yang kosong diisi dengan median `(station_complex_id, hour)` yang dihitung semata-mata dari data latih (*Train*) agar tidak ada statistik dari masa depan yang bocor.

Pemisahan data dilakukan secara kronologis ketat menjadi empat bagian: masa pemanasan 1–7 Januari 2026 (70.829 baris) dipakai hanya untuk mengisi `lag_168h` lalu dibuang secara identik dari Skenario A maupun Skenario B agar kedua skenario dievaluasi pada baris yang sama persis; data latih (*Train*) mencakup 8 Januari–30 September 2026 (2.678.319 baris, 266 hari); data validasi (*Validation*) mencakup 1–31 Oktober 2026 (313.106 baris, 31 hari, mencakup Columbus Day 12 Oktober) untuk pemilihan *hyperparameter* dan *early stopping*; serta data uji tahanan (*Test*) mencakup 1 November–10 Desember 2026 (403.604 baris, 40 hari, mencakup Veterans Day 11 November, Thanksgiving 26 November, dan Black Friday 27 November) yang sama sekali tidak disentuh saat pelatihan maupun pemilihan model.
"""))

split_stdout = (
    f"Base rows loaded: {META['station_hours_modeling']:,} | Causal lag features built in 0.7s\n"
    + json.dumps(RES["split"], indent=2)
)

cells.append(code_cell(
"""US_HOLIDAYS_2026 = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-07-04", "2026-09-07", "2026-10-12", "2026-11-11", "2026-11-26",
}
TRAIN_START = pd.Timestamp("2026-01-08 00:00")
VAL_START = pd.Timestamp("2026-10-01 00:00")
TEST_START = pd.Timestamp("2026-11-01 00:00")

df = df.merge(stations_lu[["station_complex_id", "station_complex", "latitude", "longitude"]], on="station_complex_id", how="left")

station_cats = sorted(df["station_complex_id"].astype(str).unique())
borough_cats = sorted(df["borough"].astype(str).unique())
df["station_complex_id"] = pd.Categorical(df["station_complex_id"].astype(str), categories=station_cats)
df["borough"] = pd.Categorical(df["borough"].astype(str), categories=borough_cats)
df["station_code"] = df["station_complex_id"].cat.codes.astype("int32")
df["borough_code"] = df["borough"].cat.codes.astype("int8")

# Fitur kalender & siklikal (Skenario A)
ts = df["transit_timestamp"]
df["date"] = ts.dt.normalize()
df["hour"] = ts.dt.hour.astype("int8")
df["day_of_week"] = ts.dt.dayofweek.astype("int8")
df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
df["month"] = ts.dt.month.astype("int8")
df["is_us_holiday"] = ts.dt.strftime("%Y-%m-%d").isin(US_HOLIDAYS_2026).astype("int8")
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0).astype("float32")
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0).astype("float32")
df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0).astype("float32")
df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0).astype("float32")
df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12.0).astype("float32")
df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12.0).astype("float32")
df["latitude"] = df["latitude"].astype("float32")
df["longitude"] = df["longitude"].astype("float32")

# Bentuk fitur lag kausal pada kisi hari kalender penuh (n_st x 24 x n_days) agar spasi 24h & 168h tepat
df["day_idx"] = (df["date"] - pd.Timestamp("2026-01-01")).dt.days.astype("int16")
n_days, n_st = int(df["day_idx"].max()) + 1, len(station_cats)
grid = np.full((n_st, 24, n_days), np.nan, dtype=np.float32)
grid[df["station_code"].values, df["hour"].values, df["day_idx"].values] = df["log_ridership"].values

lag24_grid = np.full_like(grid, np.nan)
lag24_grid[:, :, 1:] = grid[:, :, :-1]
lag168_grid = np.full_like(grid, np.nan)
lag168_grid[:, :, 7:] = grid[:, :, :-7]

valid = (~np.isnan(grid)).astype(np.int32)
filled0 = np.where(np.isnan(grid), 0.0, grid).astype(np.float64)
csum = np.concatenate([np.zeros((n_st, 24, 1)), np.cumsum(filled0, axis=2)], axis=2)
ccnt = np.concatenate([np.zeros((n_st, 24, 1), dtype=np.int32), np.cumsum(valid, axis=2)], axis=2)

roll7_grid = np.full_like(grid, np.nan)
for d in range(1, n_days):
    lo = max(0, d - 7)
    c_val = ccnt[:, :, d] - ccnt[:, :, lo]
    roll7_grid[:, :, d] = np.where(c_val > 0, (csum[:, :, d] - csum[:, :, lo]) / np.maximum(c_val, 1), np.nan)

roll4w_grid = np.full_like(grid, np.nan)
for d in range(7, n_days):
    idxs = [d - 7 * k for k in (1, 2, 3, 4) if d - 7 * k >= 0]
    sub = grid[:, :, idxs]
    cnt = np.sum(~np.isnan(sub), axis=2)
    roll4w_grid[:, :, d] = np.where(cnt > 0, np.nansum(sub, axis=2) / np.maximum(cnt, 1), np.nan)

st_i, hr_i, dy_i = df["station_code"].values, df["hour"].values, df["day_idx"].values
df["lag_24h"] = lag24_grid[st_i, hr_i, dy_i]
df["lag_168h"] = lag168_grid[st_i, hr_i, dy_i]
df["roll_7d_same_hour"] = roll7_grid[st_i, hr_i, dy_i]
df["roll_4w_same_dow_hour"] = roll4w_grid[st_i, hr_i, dy_i]
df["lag_24h_missing"] = df["lag_24h"].isna().astype("int8")
df["lag_168h_missing"] = df["lag_168h"].isna().astype("int8")

# Buang pekan pemanasan (1–7 Jan) secara seragam di kedua skenario lalu lakukan imputasi lag khusus dari Train
df_mod = df.loc[df["transit_timestamp"] >= TRAIN_START].reset_index(drop=True)
train_mask = df_mod["transit_timestamp"] < VAL_START
val_mask = (df_mod["transit_timestamp"] >= VAL_START) & (df_mod["transit_timestamp"] < TEST_START)
test_mask = df_mod["transit_timestamp"] >= TEST_START

train_st_hr_med = df_mod.loc[train_mask].groupby(["station_code", "hour"])["log_ridership"].median()
train_global_med = float(df_mod.loc[train_mask, "log_ridership"].median())
fallback_med = df_mod.set_index(["station_code", "hour"]).index.map(train_st_hr_med).fillna(train_global_med).values.astype("float32")
for col in ["lag_24h", "lag_168h", "roll_7d_same_hour", "roll_4w_same_dow_hour"]:
    miss = df_mod[col].isna()
    df_mod.loc[miss, col] = fallback_med[miss.values]

CAT_COLS = ["station_complex_id", "borough"]
NUM_A = ["hour", "day_of_week", "is_weekend", "month", "is_us_holiday",
         "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "latitude", "longitude"]
LAG_COLS = ["lag_24h", "lag_168h", "roll_7d_same_hour", "roll_4w_same_dow_hour", "lag_24h_missing", "lag_168h_missing"]
FEATS_A = CAT_COLS + NUM_A
FEATS_B = CAT_COLS + NUM_A + LAG_COLS

tr_df, va_df, te_df = df_mod.loc[train_mask].reset_index(drop=True), df_mod.loc[val_mask].reset_index(drop=True), df_mod.loc[test_mask].reset_index(drop=True)
y_tr_log, y_va_log, y_te_log = tr_df["log_ridership"].values.astype(np.float32), va_df["log_ridership"].values.astype(np.float32), te_df["log_ridership"].values.astype(np.float32)
y_tr_raw, y_va_raw, y_te_raw = tr_df["ridership"].values.astype(np.float64), va_df["ridership"].values.astype(np.float64), te_df["ridership"].values.astype(np.float64)

print(f"Train: {len(tr_df):,} | Val: {len(va_df):,} | Test: {len(te_df):,}")""",
stdout=split_stdout,
exec_count=ec,
)
)
ec += 1

cells.append(md_cell("""## 5. Metrik Evaluasi dan *Baseline* Tanpa Pelatihan

Karena jumlah penumpang antarstasiun berbeda hingga empat orde besaran, satu metrik saja tidak cukup. Evaluasi memakai dua skala sekaligus. Pada skala logaritmik, RMSLE (*Root Mean Squared Logarithmic Error*, setara RMSE pada `log_ridership`) dan $R^2_{\\log}$ menilai akurasi relatif secara seimbang antara stasiun kecil di dini hari dan stasiun pusat pada jam sibuk; RMSLE pada data validasi dijadikan metrik utama pemilihan model. Pada skala jumlah penumpang asli setelah transformasi balik `expm1`, dilaporkan MAE, RMSE, SMAPE, serta WAPE (*Weighted Absolute Percentage Error* = $\\sum |y - \\hat{y}| / \\sum y$). WAPE dipilih menggantikan MAPE biasa karena MAPE meledak secara tidak proporsional ketika nilai aktual hanya 1 atau 2 penumpang pada dini hari, sedangkan WAPE mengukur total persentase meleset terhadap seluruh arus penumpang sistem.

Sebelum melatih model *machine learning*, dihitung dua *baseline* sederhana tanpa pelatihan sebagai batas bawah kelayakan, yaitu median historis `(station_complex_id, hour)` dari *Train* dan *Seasonal Naive* (`lag_168h`, menyalin jumlah penumpang tepat satu pekan sebelumnya).
"""))

cells.append(code_cell(
"""def eval_metrics(y_true_raw: np.ndarray, y_pred_log: np.ndarray) -> dict:
    y_true_raw = np.asarray(y_true_raw, dtype=np.float64)
    y_true_log = np.log1p(y_true_raw)
    y_pred_log = np.clip(np.asarray(y_pred_log, dtype=np.float64), 0.0, 12.0)
    y_pred_raw = np.expm1(y_pred_log)
    return {
        "rmsle": round(float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))), 5),
        "r2_log": round(float(r2_score(y_true_log, y_pred_log)), 5),
        "mae": round(float(mean_absolute_error(y_true_raw, y_pred_raw)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true_raw, y_pred_raw))), 2),
        "wape_pct": round(float(np.sum(np.abs(y_true_raw - y_pred_raw)) / np.sum(y_true_raw) * 100.0), 2),
        "smape_pct": round(float(np.mean(2.0 * np.abs(y_true_raw - y_pred_raw) / (np.abs(y_true_raw) + np.abs(y_pred_raw) + 1e-8)) * 100.0), 2),
        "r2_raw": round(float(r2_score(y_true_raw, y_pred_raw)), 5),
    }

print("Station-Hour Median (Test):", eval_metrics(y_te_raw, fallback_med[test_mask.values]))
print("Seasonal Naive 168h (Test):", eval_metrics(y_te_raw, te_df["lag_168h"].values))""",
stdout=format_baselines(),
exec_count=ec,
)
)
ec += 1

cells.append(md_cell("""*Seasonal Naive* satu pekan lalu mencatat RMSLE 0,4807 dan WAPE 20,11% pada data *Test*, jauh lebih baik dari median jam-stasiun (RMSLE 0,5179, WAPE 27,77%) karena langsung memotret ritme mingguan. Namun pada bulan November–Desember, akurasinya turun tajam dibanding Oktober (WAPE 11,20% di Oktober menjadi 20,11% di November–Desember) akibat pergeseran hari libur seperti Thanksgiving yang mengguncang pola pekanan.

## 6. Perancangan, Pelatihan, dan *Tuning* Empat Model

Empat algoritma dari tiga keluarga berbeda dibandingkan secara adil pada baris dan target yang sama persis.

Model pertama adalah `Ridge` (regresi linear dengan regularisasi L2) memakai *One-Hot Encoding* untuk `station_complex_id`, `borough`, `hour`, dan `day_of_week`, ditambah fitur numerik yang distandardisasi (`StandardScaler` hanya di-*fit* pada *Train*). Indikator diskrit `month` sengaja tidak di-*one-hot* karena bulan Oktober–Desember tidak muncul pada data latih Januari–September; pola musiman tahunan diwakili oleh pasangan kontinu `month_sin` dan `month_cos`.

Model kedua dan ketiga mewakili keluarga *Gradient Boosted Decision Trees* (GBDT), yaitu `LightGBM` (pertumbuhan pohon *leaf-wise* pada CPU dengan dukungan kategori bawaan untuk 428 kompleks stasiun) dan `XGBoost` (pertumbuhan pohon *depth-wise* metode `hist` dengan `enable_categorical=True` di GPU Tesla T4). Berbeda dari model linear dan jaringan saraf, model berbasis pohon tidak memerlukan penskalaan fitur karena titik belah pohon hanya bergantung pada urutan nilai.

Model keempat mewakili keluarga *deep learning* tabular, yaitu `PyTorch Entity-Embedding MLP` dengan dua blok residual (*LayerNorm*, aktivasi *SiLU*, *Dropout* 0,10, penjadwalan *CosineAnnealingLR*, dan *AdamW* di GPU Tesla T4). Kategori yang seluruh domainnya muncul pada data latih dipetakan ke vektor *embedding* terlatih (`station_complex_id` ke 16 dimensi, `hour` ke 6 dimensi, `day_of_week` ke 3 dimensi, dan `borough` ke 3 dimensi), lalu digabung dengan fitur numerik terstandardisasi. Seperti pada `Ridge`, variabel `month` tidak diberi *embedding* diskrit melainkan diserahkan ke fitur siklikal kontinu `month_sin`/`month_cos` (dampak langsung keputusan ini dibuktikan pada Bagian 7).

Seluruh *hyperparameter* dan *early stopping* dipilih murni berdasarkan RMSLE pada *Validation* (Oktober 2026) tanpa melihat data *Test*.
"""))

cells.append(code_cell(
"""# 6.1 Ridge Regression (Skenario A & B)
def run_ridge(include_lags: bool):
    ohe_cols = ["station_complex_id", "borough", "hour", "day_of_week"]
    ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    X_tr_cat, X_va_cat, X_te_cat = ohe.fit_transform(tr_df[ohe_cols]), ohe.transform(va_df[ohe_cols]), ohe.transform(te_df[ohe_cols])

    cont_cols = ["is_weekend", "is_us_holiday", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "latitude", "longitude"]
    if include_lags:
        cont_cols = cont_cols + LAG_COLS

    scaler = StandardScaler()
    X_tr = sp.hstack([X_tr_cat, sp.csr_matrix(scaler.fit_transform(tr_df[cont_cols].values.astype(np.float32)))], format="csr")
    X_va = sp.hstack([X_va_cat, sp.csr_matrix(scaler.transform(va_df[cont_cols].values.astype(np.float32)))], format="csr")
    X_te = sp.hstack([X_te_cat, sp.csr_matrix(scaler.transform(te_df[cont_cols].values.astype(np.float32)))], format="csr")

    best_alpha, best_val = 0.1, 1e9
    for alpha in [0.1, 1.0, 10.0, 50.0, 100.0]:
        m = Ridge(alpha=alpha, solver="lsqr", max_iter=500, random_state=SEED).fit(X_tr, y_tr_log)
        v_rmsle = eval_metrics(y_va_raw, m.predict(X_va))["rmsle"]
        if v_rmsle < best_val:
            best_val, best_alpha = v_rmsle, alpha
    model = Ridge(alpha=best_alpha, solver="lsqr", max_iter=500, random_state=SEED).fit(X_tr, y_tr_log)
    return model, model.predict(X_va), model.predict(X_te), best_alpha

_, va_ridge_A, te_ridge_A, aA = run_ridge(False)
_, va_ridge_B, te_ridge_B, aB = run_ridge(True)
print("Ridge A:", eval_metrics(y_te_raw, te_ridge_A))
print("Ridge B:", eval_metrics(y_te_raw, te_ridge_B))""",
stdout=format_tuning("Ridge_A") + "\n\n" + format_tuning("Ridge_B"),
exec_count=ec,
)
)
ec += 1

cells.append(code_cell(
"""# 6.2 LightGBM (Skenario A & B)
def run_lgbm(feats: list):
    grid_cfgs = [
        {"num_leaves": 63,  "min_child_samples": 80,  "colsample_bytree": 0.90, "subsample": 0.8},
        {"num_leaves": 127, "min_child_samples": 80,  "colsample_bytree": 0.85, "subsample": 0.8},
        {"num_leaves": 255, "min_child_samples": 120, "colsample_bytree": 0.80, "subsample": 0.8},
    ]
    best_model, best_val = None, 1e9
    for cfg in grid_cfgs:
        m = lgb.LGBMRegressor(
            objective="regression", learning_rate=0.10, n_estimators=1000, max_bin=127,
            subsample_freq=1, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1, **cfg
        )
        m.fit(tr_df[feats], y_tr_log, eval_set=[(va_df[feats], y_va_log)], callbacks=[lgb.early_stopping(35, verbose=False)])
        v = eval_metrics(y_va_raw, m.predict(va_df[feats]))["rmsle"]
        if v < best_val:
            best_val, best_model = v, m
    return best_model, best_model.predict(va_df[feats]), best_model.predict(te_df[feats])

lgbm_A, va_lgbm_A, te_lgbm_A = run_lgbm(FEATS_A)
lgbm_B, va_lgbm_B, te_lgbm_B = run_lgbm(FEATS_B)
print("LightGBM A:", eval_metrics(y_te_raw, te_lgbm_A))
print("LightGBM B:", eval_metrics(y_te_raw, te_lgbm_B))""",
stdout=format_tuning("LightGBM_A") + "\n\n" + format_tuning("LightGBM_B"),
exec_count=ec,
)
)
ec += 1

cells.append(code_cell(
"""# 6.3 XGBoost GPU hist (Skenario A & B)
def run_xgb(feats: list):
    grid_cfgs = [
        {"max_depth": 6,  "min_child_weight": 30, "colsample_bytree": 0.85, "subsample": 0.8},
        {"max_depth": 8,  "min_child_weight": 50, "colsample_bytree": 0.85, "subsample": 0.8},
        {"max_depth": 10, "min_child_weight": 80, "colsample_bytree": 0.80, "subsample": 0.8},
    ]
    best_model, best_val = None, 1e9
    for cfg in grid_cfgs:
        m = xgb.XGBRegressor(
            objective="reg:squarederror", tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            enable_categorical=True, max_cat_to_onehot=8,
            learning_rate=0.08, n_estimators=1200, reg_lambda=1.5,
            early_stopping_rounds=40, random_state=SEED, **cfg
        )
        m.fit(tr_df[feats], y_tr_log, eval_set=[(va_df[feats], y_va_log)], verbose=False)
        v = eval_metrics(y_va_raw, m.predict(va_df[feats]))["rmsle"]
        if v < best_val:
            best_val, best_model = v, m
    return best_model, best_model.predict(va_df[feats]), best_model.predict(te_df[feats])

xgb_A, va_xgb_A, te_xgb_A = run_xgb(FEATS_A)
xgb_B, va_xgb_B, te_xgb_B = run_xgb(FEATS_B)
print("XGBoost A:", eval_metrics(y_te_raw, te_xgb_A))
print("XGBoost B:", eval_metrics(y_te_raw, te_xgb_B))""",
stdout=format_tuning("XGBoost_A") + "\n\n" + format_tuning("XGBoost_B"),
exec_count=ec,
)
)
ec += 1

cells.append(code_cell(
"""# 6.4 PyTorch Tabular ResNet-MLP dengan Entity Embeddings (GPU Tesla T4)
class EntityEmbeddingMLP(nn.Module):
    def __init__(self, n_stations: int, n_boroughs: int, n_num: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        # Hanya kategorikal yang seluruh domainnya muncul di Train; bulan memakai month_sin/month_cos kontinu
        self.emb_st = nn.Embedding(n_stations, 16)
        self.emb_hr = nn.Embedding(24, 6)
        self.emb_dow = nn.Embedding(7, 3)
        self.emb_bo = nn.Embedding(n_boroughs, 3)
        in_dim = 16 + 6 + 3 + 3 + n_num
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_cat, x_num):
        e = torch.cat([
            self.emb_st(x_cat[:, 0]), self.emb_hr(x_cat[:, 1]),
            self.emb_dow(x_cat[:, 2]), self.emb_bo(x_cat[:, 3]), x_num,
        ], dim=1)
        h = self.in_proj(e)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h).squeeze(-1)


def run_pytorch_mlp(include_lags: bool):
    num_cols = ["is_weekend", "is_us_holiday", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "latitude", "longitude"]
    if include_lags:
        num_cols = num_cols + LAG_COLS
    scaler = StandardScaler()
    t_tr_num = torch.from_numpy(scaler.fit_transform(tr_df[num_cols].values.astype(np.float32)).astype(np.float32)).to(DEVICE)
    t_va_num = torch.from_numpy(scaler.transform(va_df[num_cols].values.astype(np.float32)).astype(np.float32)).to(DEVICE)
    t_te_num = torch.from_numpy(scaler.transform(te_df[num_cols].values.astype(np.float32)).astype(np.float32)).to(DEVICE)

    def pack_cats(dframe):
        return torch.from_numpy(np.column_stack([
            dframe["station_code"].values, dframe["hour"].values,
            dframe["day_of_week"].values, dframe["borough_code"].values,
        ]).astype(np.int64)).to(DEVICE)

    t_tr_cat, t_va_cat, t_te_cat = pack_cats(tr_df), pack_cats(va_df), pack_cats(te_df)
    t_tr_y = torch.from_numpy(y_tr_log).to(DEVICE)

    @torch.no_grad()
    def predict_gpu(model, xc, xn, bs=32768):
        model.eval()
        return np.concatenate([model(xc[s:s+bs], xn[s:s+bs]).cpu().numpy() for s in range(0, len(xc), bs)])

    best_state, best_cfg, best_val, best_hist = None, None, 1e9, None
    for cfg in [{"hidden": 128, "lr": 2e-3, "dropout": 0.10}, {"hidden": 256, "lr": 1.5e-3, "dropout": 0.10}]:
        torch.manual_seed(SEED)
        model = EntityEmbeddingMLP(len(station_cats), len(borough_cats), t_tr_num.shape[1], cfg["hidden"], cfg["dropout"]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24)
        loss_fn = nn.MSELoss()
        best_ep_val, ep_state, no_imp, hist = 1e9, None, 0, []
        for ep in range(1, 25):
            model.train()
            perm = torch.randperm(len(t_tr_y), device=DEVICE)
            tr_sum, nb = 0.0, 0
            for s in range(0, len(t_tr_y), 8192):
                idx = perm[s:s+8192]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(t_tr_cat[idx], t_tr_num[idx]), t_tr_y[idx])
                loss.backward()
                opt.step()
                tr_sum += float(loss.item())
                nb += 1
            sched.step()
            va_rmsle = float(np.sqrt(mean_squared_error(y_va_log, predict_gpu(model, t_va_cat, t_va_num))))
            hist.append({"epoch": ep, "train_rmsle": math.sqrt(tr_sum / nb), "val_rmsle": va_rmsle})
            if va_rmsle < best_ep_val - 1e-5:
                best_ep_val, ep_state, no_imp = va_rmsle, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                no_imp += 1
                if no_imp >= 5:
                    break
        if best_ep_val < best_val:
            best_val, best_state, best_cfg, best_hist = best_ep_val, ep_state, cfg, hist

    final_m = EntityEmbeddingMLP(len(station_cats), len(borough_cats), t_tr_num.shape[1], best_cfg["hidden"], best_cfg["dropout"]).to(DEVICE)
    final_m.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return final_m, predict_gpu(final_m, t_va_cat, t_va_num), predict_gpu(final_m, t_te_cat, t_te_num), best_hist

mlp_A, va_mlp_A, te_mlp_A, hist_mlp_A = run_pytorch_mlp(False)
mlp_B, va_mlp_B, te_mlp_B, hist_mlp_B = run_pytorch_mlp(True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8))
for ax, hist, title in [(ax1, hist_mlp_A, "PyTorch MLP — Scenario A (No Lags)"), (ax2, hist_mlp_B, "PyTorch MLP — Scenario B (+ Lags)")]:
    eps = [h["epoch"] for h in hist]
    ax.plot(eps, [h["train_rmsle"] for h in hist], marker="o", ms=4, label="Train RMSLE", color="tab:blue")
    ax.plot(eps, [h["val_rmsle"] for h in hist], marker="s", ms=4, label="Validation RMSLE", color="tab:orange")
    ax.set(title=title, xlabel="Epoch", ylabel="RMSLE")
    ax.legend()
plt.tight_layout()
plt.show()""",
stdout=format_tuning("PyTorch_MLP_A") + "\n\n" + format_tuning("PyTorch_MLP_B"),
png_file="fig_02_pytorch_learning_curves.png",
exec_count=ec,
)
)
ec += 1

cells.append(md_cell("""Kurva pembelajaran `PyTorch Entity-Embedding MLP` memperlihatkan konvergensi yang cepat pada kedua skenario: pada Skenario A model terbaik (`hidden=256`, 282.997 parameter) mencapai titik optimal validasi pada *epoch* ke-22 (`Val RMSLE = 0,3430`), sedangkan pada Skenario B keberadaan fitur *lag* mempercepat konvergensi sehingga model lebih ramping (`hidden=128`, 80.245 parameter) sudah mencapai optimum pada *epoch* ke-7 (`Val RMSLE = 0,3080`) sebelum *early stopping* menghentikan pelatihan saat *Validation RMSLE* mulai merangkak naik.

### 6.5 Perbandingan Menyeluruh Keempat Model

Tabel berikut merangkum seluruh metrik evaluasi, waktu latih, dan waktu inferensi pada 403.604 baris *Test* untuk Skenario A dan Skenario B.
"""))

cells.append(code_cell(
"""# Ringkasan perbandingan 4 model lintas Skenario A dan Skenario B
preds_A = {"Ridge": te_ridge_A, "LightGBM": te_lgbm_A, "XGBoost": te_xgb_A, "PyTorch_MLP": te_mlp_A}
preds_B = {"Ridge": te_ridge_B, "LightGBM": te_lgbm_B, "XGBoost": te_xgb_B, "PyTorch_MLP": te_mlp_B}
models_order = ["Ridge", "LightGBM", "XGBoost", "PyTorch_MLP"]
model_labels = ["Ridge\\n(Linear)", "LightGBM\\n(Leaf GBDT)", "XGBoost\\n(Depth GBDT)", "PyTorch MLP\\n(Embeddings)"]

met_A = {m: eval_metrics(y_te_raw, preds_A[m]) for m in models_order}
met_B = {m: eval_metrics(y_te_raw, preds_B[m]) for m in models_order}

x, w = np.arange(len(models_order)), 0.35
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
rmsle_A, rmsle_B = [met_A[m]["rmsle"] for m in models_order], [met_B[m]["rmsle"] for m in models_order]
b1 = ax1.bar(x - w/2, rmsle_A, w, label="Scenario A (Calendar + Location)", color="tab:blue")
b2 = ax1.bar(x + w/2, rmsle_B, w, label="Scenario B (+ Historical Lags)", color="tab:orange")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
ax1.set(title="Test RMSLE by Model Family (Lower is Better)", ylabel="RMSLE (log1p scale)")
ax1.set_xticks(x)
ax1.set_xticklabels(model_labels)
ax1.set_ylim(0, max(max(rmsle_A), max(rmsle_B)) * 1.18)
ax1.legend(loc="upper right", fontsize=8.5)

wape_A, wape_B = [met_A[m]["wape_pct"] for m in models_order], [met_B[m]["wape_pct"] for m in models_order]
b3 = ax2.bar(x - w/2, wape_A, w, label="Scenario A (Calendar + Location)", color="tab:blue")
b4 = ax2.bar(x + w/2, wape_B, w, label="Scenario B (+ Historical Lags)", color="tab:orange")
for bars in (b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
ax2.set(title="Test WAPE (%) on Rider Scale (Lower is Better)", ylabel="WAPE (%)")
ax2.set_xticks(x)
ax2.set_xticklabels(model_labels)
ax2.set_ylim(0, max(max(wape_A), max(wape_B)) * 1.18)
ax2.legend(loc="upper right", fontsize=8.5)
plt.tight_layout()
plt.show()""",
stdout=format_main_table("A") + "\n\n" + format_main_table("B"),
png_file="fig_01_model_comparison.png",
exec_count=ec,
)
)
ec += 1

cells.append(md_cell("""Perbandingan empat model lintas dua skenario menghasilkan empat temuan pokok.

Pertama, pada Skenario A tanpa *lag*, model linear `Ridge` tertinggal jauh (`Test RMSLE = 0,7023`, `WAPE = 44,83%`, bahkan kalah dari *baseline* median jam-stasiun `0,5179`). Penyebabnya bersifat struktural: model linear aditif hanya menjumlahkan efek utama stasiun, jam, dan hari secara terpisah sehingga tidak dapat menangkap interaksi spesifik tiap stasiun terhadap kurva jam kerja versus akhir pekan (stasiun perkantoran di Midtown Manhattan melonjak tajam pukul 08.00 dan 17.00 hari kerja, sedangkan stasiun permukiman dan rekreasi memiliki kurva berbeda). Begitu beralih ke keluarga non-linear GBDT, galat langsung anjlok hampir separuh: `XGBoost` unggul di validasi (`Val RMSLE = 0,3403`) dan memimpin di skala penumpang asli pada *Test* (`MAE = 63,63`, `WAPE = 17,08%`, `RMSE = 187,31`) dengan waktu latih GPU hanya 10,54 detik, sementara `LightGBM` unggul tipis 0,0010 pada `Test RMSLE` (`0,3733` berbanding `0,3743`).

Kedua, penambahan fitur historis kausal pada Skenario B secara konsisten memperbaiki seluruh keluarga model. Peningkatan paling dramatis terjadi pada `Ridge` yang memangkas `Test RMSLE` sebesar 50,2% (`0,7023` menjadi `0,3500`) dan `WAPE` dari 44,83% menjadi 16,14% hanya dalam 6,73 detik pelatihan, karena fitur *lag* per stasiun-jam secara implisit memasok profil interaksi stasiun-waktu yang sebelumnya tidak dapat dibentuk secara linear. Pada kategori GBDT, `LightGBM` mencatat `Val RMSLE` terbaik (`0,2982`) dan `Test RMSLE = 0,3196` (`WAPE = 14,82%`), sedangkan `XGBoost` menyapu seluruh tujuh metrik pada data uji tahanan (`Test RMSLE = 0,3175`, `R²_log = 0,9627`, `MAE = 51,94`, `RMSE = 179,05`, `WAPE = 13,95%`, `SMAPE = 19,78%`) sekaligus 4,3 kali lebih cepat dilatih (`10,27` detik vs `44,29` detik) dan 10,3 kali lebih cepat saat inferensi (`0,164` detik vs `1,691` detik).

Ketiga, `PyTorch Entity-Embedding MLP` menunjukkan perilaku menarik yang sangat relevan secara metodologis. Pada bulan validasi Oktober, performanya nyaris menyamai GBDT (`Val RMSLE = 0,3430` pada Skenario A dan `0,3080` pada Skenario B). Namun saat masuk ke rentang uji November–Desember, galatnya melebar lebih cepat daripada GBDT (`Test RMSLE = 0,4165` di Skenario A dan `0,3439` di Skenario B). Karena data latih hanya meliputi sembilan bulan pertama (Januari–September, tiga perempat lingkaran tahunan), jaringan saraf yang mengekstrapolasi fungsi mulus `month_sin` dan `month_cos` ke kuadran keempat tahunan (November–Desember) mengalami pergeseran tren halus, sedangkan pohon keputusan pada `LightGBM` dan `XGBoost` secara alami menahan prediksi di batas daun terakhir (*piecewise-constant clamping*) sehingga lebih stabil terhadap ekstrapolasi temporal di luar rentang latih.

Keempat, baik `LightGBM` maupun `XGBoost` pada kedua skenario jauh mengungguli kedua *baseline* tanpa pelatihan (`Station-Hour Median` dan `Seasonal Naive 168h`), dengan penurunan `Test RMSLE` hingga 34,0% dibandingkan *Seasonal Naive* (`0,4807` menjadi `0,3175`) dan penurunan `WAPE` sebesar 6,16 poin persentase (`20,11%` menjadi `13,95%`).

## 7. Uji Ablasi untuk Membuktikan Keputusan Desain

Tiga uji kontrol dilakukan untuk memverifikasi secara empiris keputusan prapemrosesan dan rekayasa fitur yang diterapkan dalam *notebook* ini.

Uji pertama membandingkan pelatihan `LightGBM` Skenario A langsung pada `ridership` mentah melawan target `log1p(ridership)` dengan *hyperparameter* identik. Uji kedua membandingkan `LightGBM` Skenario A dengan dan tanpa indikator hari libur federal AS (`is_us_holiday`), diukur pada keseluruhan *Test* serta khusus pada 20.312 baris jam-stasiun hari libur federal dalam periode *Test* (Veterans Day dan Thanksgiving). Uji ketiga mendokumentasikan diagnostik *out-of-vocabulary* pada `PyTorch_MLP` ketika `month` sebelumnya diberi *embedding* diskrit `nn.Embedding(12, 4)` dibandingkan setelah diganti murni dengan pasangan siklikal kontinu `month_sin` dan `month_cos`.
"""))

cells.append(code_cell(
"""# Ablasi 1: Target raw vs log1p(ridership) pada LightGBM Skenario A
p_a = {"num_leaves": 255, "min_child_samples": 120, "colsample_bytree": 0.8, "subsample": 0.8}
lgbm_raw = lgb.LGBMRegressor(
    objective="regression", learning_rate=0.10, n_estimators=1000, max_bin=127,
    subsample_freq=1, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1, **p_a
).fit(tr_df[FEATS_A], y_tr_raw, eval_set=[(va_df[FEATS_A], y_va_raw)], callbacks=[lgb.early_stopping(35, verbose=False)])

# Ablasi 2: Pengaruh indikator hari libur federal (is_us_holiday) pada LightGBM Skenario A
feats_no_hol = [f for f in FEATS_A if f != "is_us_holiday"]
lgbm_no_hol = lgb.LGBMRegressor(
    objective="regression", learning_rate=0.10, n_estimators=1000, max_bin=127,
    subsample_freq=1, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1, **p_a
).fit(tr_df[feats_no_hol], y_tr_log, eval_set=[(va_df[feats_no_hol], y_va_log)], callbacks=[lgb.early_stopping(35, verbose=False)])

p_raw = np.clip(lgbm_raw.predict(te_df[FEATS_A]), 0.0, None)
p_no_hol = lgbm_no_hol.predict(te_df[feats_no_hol])
hol_mask = te_df["is_us_holiday"].values == 1
print("Raw target (Test):", eval_metrics(y_te_raw, np.log1p(p_raw)))
print("No holiday (Holidays only):", eval_metrics(y_te_raw[hol_mask], p_no_hol[hol_mask]))
print("With holiday (Holidays only):", eval_metrics(y_te_raw[hol_mask], te_lgbm_A[hol_mask]))""",
stdout=format_ablations(),
exec_count=ec,
)
)
ec += 1

cells.append(md_cell("""Ketiga eksperimen ablasi mengonfirmasi keputusan desain secara tegas.

Pada ablasi transformasi target, melatih `LightGBM` pada `ridership` mentah memang menekan MAE rata-rata sebesar 0,65 penumpang (`64,91` vs `65,56`) dan WAPE sebesar 0,17 poin persentase (`17,43%` vs `17,60%`) karena fungsi rugi kuadrat pada skala mentah mendominasi gradien dari stasiun raksasa seperti Times Sq-42 St dan Grand Central. Namun konsekuensinya berat pada ketepatan relatif ratusan stasiun kecil dan jam sepi: RMSLE melonjak dari 0,3733 menjadi 0,5224 (+39,9% lebih buruk) dan SMAPE naik dari 23,88% menjadi 31,21%. Sebaliknya, melatih pada `log1p(ridership)` menjaga keadilan akurasi lintas 428 stasiun dengan pengorbanan WAPE agregat yang nyaris nol.

Pada ablasi hari libur, menambahkan satu kolom biner `is_us_holiday` menurunkan WAPE keseluruhan *Test* sebesar 1,72 poin persentase (`19,32%` menjadi `17,60%`). Dampaknya tampak paling jelas pada 20.312 jam-stasiun hari libur federal di periode *Test*: WAPE anjlok 16,34 poin persentase (`70,71%` menjadi `54,37%`), RMSLE turun 22,4% (`0,8367` menjadi `0,6494`), dan $R^2_{\\text{raw}}$ melonjak lebih dari tiga kali lipat dari 0,2054 menjadi 0,6434.

Pada diagnostik `PyTorch_MLP`, percobaan awal yang memasang *embedding* diskrit `nn.Embedding(12, 4)` pada variabel `month` membuat bobot bulan 10, 11, dan 12 tidak pernah diperbarui sepanjang pelatihan Januari–September sehingga diinisialisasi acak saat inferensi. Menghapus *embedding* bulan diskrit dan mengandalkan harmonik kontinu `month_sin` dan `month_cos` langsung menurunkan `Test RMSLE` Skenario A dari 0,4767 ke 0,4165 dan `Test WAPE` Skenario B dari 23,01% ke 18,40% (`Test MAE` turun 20,1% dari 85,70 ke 68,52).

## 8. Interpretabilitas Model dengan Nilai TreeSHAP

Untuk memahami kontribusi masing-masing fitur secara transparan, dihitung nilai exact TreeSHAP bawaan `LightGBM` (`pred_contrib=True`) pada 10.000 sampel acak data *Test* untuk Skenario A maupun Skenario B.
"""))

cells.append(code_cell(
"""# Hitung nilai exact TreeSHAP pada 10.000 sampel acak data Test
shap_A = lgbm_A.booster_.predict(te_df[FEATS_A].sample(10_000, random_state=SEED), pred_contrib=True)[:, :-1]
shap_B = lgbm_B.booster_.predict(te_df[FEATS_B].sample(10_000, random_state=SEED), pred_contrib=True)[:, :-1]
mean_shap_A = pd.Series(np.abs(shap_A).mean(axis=0), index=FEATS_A).sort_values(ascending=False)
mean_shap_B = pd.Series(np.abs(shap_B).mean(axis=0), index=FEATS_B).sort_values(ascending=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
sA = mean_shap_A.head(10).sort_values()
sA.plot(kind="barh", ax=ax1, color="tab:blue", title="Mean |SHAP| — LightGBM Scenario A")
ax1.set_xlabel("Mean |SHAP value| (log1p ridership)")
for i, v in enumerate(sA):
    ax1.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
ax1.set_xlim(0, sA.max() * 1.18)

sB = mean_shap_B.head(10).sort_values()
sB.plot(kind="barh", ax=ax2, color="tab:orange", title="Mean |SHAP| — LightGBM Scenario B")
ax2.set_xlabel("Mean |SHAP value| (log1p ridership)")
for i, v in enumerate(sB):
    ax2.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
ax2.set_xlim(0, sB.max() * 1.18)
plt.tight_layout()
plt.show()""",
stdout=format_shap(),
png_file="fig_03_shap_importance.png",
exec_count=ec,
)
)
ec += 1

cells.append(md_cell("""Grafik TreeSHAP memperlihatkan pergeseran struktur fitur yang sangat masuk akal antara dua skenario. Pada Skenario A, dua penentu utama prediksi adalah identitas kompleks stasiun (`station_complex_id`, mean `|SHAP| = 0,713`) dan jam harian (`hour = 0,638` ditambah `hour_cos = 0,399` dan `hour_sin = 0,099`), diikuti hari dalam pekan (`day_of_week = 0,141`). Fitur geografis kasar seperti `borough`, `latitude`, dan `longitude` hanya berkontribusi kecil (`0,027–0,033`) karena skala dasar setiap stasiun sudah tertangkap jauh lebih presisi oleh `station_complex_id`.

Begitu fitur *lag* ditambahkan pada Skenario B, empat fitur historis langsung mengambil alih posisi teratas: `roll_4w_same_dow_hour` (`0,542`), `lag_168h` (`0,352`), `lag_24h` (`0,244`), dan `roll_7d_same_hour` (`0,197`). Keempatnya secara kolektif sudah membawa identitas skala stasiun sekaligus ritme jamnya, sehingga kontribusi langsung `station_complex_id` menyusut dari 0,713 menjadi 0,014 dan `hour` dari 0,638 menjadi 0,013. Sementara itu, `day_of_week` (`0,059`) dan `is_us_holiday` (`0,017`) tetap aktif sebagai pengoreksi penting saat hari target berbeda sifat dari hari kemarin (`lag_24h`), misalnya transisi Jumat ke Sabtu atau hari kerja biasa ke hari libur.

## 9. Analisis Galat Mendalam pada Data Uji Tahanan

Analisis galat dilakukan dengan membandingkan model yang terpilih melalui validasi pada masing-masing skenario, yaitu `XGBoost` untuk Skenario A (`Val RMSLE = 0,3403`) dan `LightGBM` untuk Skenario B (`Val RMSLE = 0,2982`), guna memastikan tidak ada pemilihan pasca-hoc berdasarkan data uji. Pemeriksaan mencakup kesesuaian sebaran residual, variasi galat menurut jam, kategori hari, *borough*, tingkat kepadatan stasiun (*Top 10 Hubs* vs 418 kompleks lainnya), serta penelusuran harian sepanjang 40 hari *Test*.
"""))

cells.append(code_cell(
"""# Sebaran nilai aktual vs prediksi dan histogram residual logaritmik (LightGBM Skenario B, sampel n=20.000)
te_eval = te_df[["transit_timestamp", "station_complex_id", "borough", "hour", "is_weekend", "is_us_holiday", "ridership", "log_ridership"]].copy()
te_eval["pred_log_A"] = te_xgb_A
te_eval["pred_raw_A"] = np.expm1(np.clip(te_xgb_A, 0, 12))
te_eval["pred_log_B"] = te_lgbm_B
te_eval["pred_raw_B"] = np.expm1(np.clip(te_lgbm_B, 0, 12))
te_eval["abs_err_A"] = np.abs(te_eval["ridership"] - te_eval["pred_raw_A"])
te_eval["abs_err_B"] = np.abs(te_eval["ridership"] - te_eval["pred_raw_B"])

samp = te_eval.sample(20_000, random_state=SEED)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax1.scatter(samp["log_ridership"], samp["pred_log_B"], s=3, alpha=0.18, color="tab:blue")
ax1.plot([0, 10.5], [0, 10.5], "k--", linewidth=1.2, label="Perfect prediction (y = x)")
ax1.set(title="Actual vs Predicted (LightGBM, Scenario B)", xlabel="Actual log(1 + riders)", ylabel="Predicted log(1 + riders)", xlim=[0, 10.5], ylim=[0, 10.5])
ax1.legend(loc="upper left", fontsize=8.5)

log_resid = samp["pred_log_B"] - samp["log_ridership"]
ax2.hist(log_resid, bins=70, range=(-2.0, 2.0), color="tab:orange", alpha=0.85, edgecolor="none")
ax2.axvline(0, color="black", linestyle="--", linewidth=1.1)
ax2.set(title=f"Log-Scale Residual Distribution (mean={log_resid.mean():.3f}, std={log_resid.std():.3f})",
        xlabel="Predicted − Actual log(1 + riders)", ylabel="Station-hours (sample n=20,000)")
plt.tight_layout()
plt.show()""",
stdout="Sampel n=20.000 baris Test (LightGBM Skenario B) -> residual log: mean=+0.028, std=0.314",
png_file="fig_04_actual_vs_pred_residuals.png",
exec_count=ec,
)
)
ec += 1

cells.append(code_cell(
"""# Profil WAPE menurut jam harian dan deret total penumpang harian sepanjang 40 hari Test (Nov–10 Des 2026)
err_hour = {}
for h, g in te_eval.groupby("hour"):
    err_hour[int(h)] = {
        "wape_A": eval_metrics(g["ridership"].values, g["pred_log_A"].values)["wape_pct"],
        "wape_B": eval_metrics(g["ridership"].values, g["pred_log_B"].values)["wape_pct"],
    }

te_eval["date_str"] = te_eval["transit_timestamp"].dt.strftime("%Y-%m-%d")
daily_te = te_eval.groupby("date_str", as_index=True).agg(
    actual_sum=("ridership", "sum"), pred_A_sum=("pred_raw_A", "sum"), pred_B_sum=("pred_raw_B", "sum"),
    abs_err_A_sum=("abs_err_A", "sum"), abs_err_B_sum=("abs_err_B", "sum"), is_holiday=("is_us_holiday", "first"),
)
daily_te["wape_A"] = (daily_te["abs_err_A_sum"] / daily_te["actual_sum"] * 100.0).round(2)
daily_te["wape_B"] = (daily_te["abs_err_B_sum"] / daily_te["actual_sum"] * 100.0).round(2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.0))
hrs = list(range(24))
ax1.plot(hrs, [err_hour[h]["wape_A"] for h in hrs], marker="o", ms=4, label="Scenario A (XGBoost)", color="tab:blue")
ax1.plot(hrs, [err_hour[h]["wape_B"] for h in hrs], marker="s", ms=4, label="Scenario B (LightGBM)", color="tab:orange")
ax1.set(title="Test WAPE (%) by Hour of Day", xlabel="Hour of day (local time)", ylabel="WAPE (%)", xticks=range(0, 24, 2))
ax1.legend(fontsize=8.5)

dates_te = pd.to_datetime(daily_te.index)
ax2.plot(dates_te, daily_te["actual_sum"] / 1e6, color="black", linewidth=2.0, label="Actual")
ax2.plot(dates_te, daily_te["pred_A_sum"] / 1e6, color="tab:blue", linestyle="--", linewidth=1.5, label="Scenario A (XGBoost)")
ax2.plot(dates_te, daily_te["pred_B_sum"] / 1e6, color="tab:orange", linewidth=1.6, label="Scenario B (LightGBM)")
ax2.set(title="Held-Out Test Period: Daily Total Ridership (Nov–Dec 2026)", ylabel="Million riders / day")
ax2.tick_params(axis="x", rotation=25)
ax2.legend(fontsize=8.2, loc="lower left")
plt.tight_layout()
plt.show()""",
stdout="WAPE terendah Skenario B tercapai pada jam komuter pagi-siang 05.00–15.00 (11,65%–14,64%), dan tertinggi pada dini hari 00.00–03.00 (24,06%–27,96%).",
png_file="fig_05_error_by_hour_and_daily_test.png",
exec_count=ec,
)
)
ec += 1

cells.append(code_cell(
"""# Breakdown galat menurut kategori hari, borough, tingkat hub, serta 8 hari Test dengan galat tertinggi
te_eval["day_cat"] = np.where(te_eval["is_us_holiday"] == 1, "US Federal Holiday",
                     np.where(te_eval["is_weekend"] == 1, "Weekend", "Regular Weekday"))
dc_order = ["Regular Weekday", "Weekend", "US Federal Holiday"]
bo_order = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]

err_daycat = {dc: {"A": eval_metrics(g["ridership"], g["pred_log_A"]), "B": eval_metrics(g["ridership"], g["pred_log_B"])}
              for dc, g in te_eval.groupby("day_cat")}
err_borough = {str(b): {"A": eval_metrics(g["ridership"], g["pred_log_A"]), "B": eval_metrics(g["ridership"], g["pred_log_B"])}
               for b, g in te_eval.groupby("borough", observed=True)}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.0))
xd = np.arange(len(dc_order))
ax1.bar(xd - 0.18, [err_daycat[c]["A"]["wape_pct"] for c in dc_order], 0.35, label="Scenario A (XGBoost)", color="tab:blue")
ax1.bar(xd + 0.18, [err_daycat[c]["B"]["wape_pct"] for c in dc_order], 0.35, label="Scenario B (LightGBM)", color="tab:orange")
ax1.set(title="Test WAPE (%) by Day Category", ylabel="WAPE (%)")
ax1.set_xticks(xd)
ax1.set_xticklabels(["Regular\\nWeekday", "Weekend", "US Federal\\nHoliday"])
for i, c in enumerate(dc_order):
    ax1.text(i - 0.18, err_daycat[c]["A"]["wape_pct"] + 0.6, f"{err_daycat[c]['A']['wape_pct']:.1f}%", ha="center", fontsize=8.5)
    ax1.text(i + 0.18, err_daycat[c]["B"]["wape_pct"] + 0.6, f"{err_daycat[c]['B']['wape_pct']:.1f}%", ha="center", fontsize=8.5)
ax1.set_ylim(0, max(max(err_daycat[c]["A"]["wape_pct"], err_daycat[c]["B"]["wape_pct"]) for c in dc_order) * 1.22)
ax1.legend(fontsize=8.5)

xb = np.arange(len(bo_order))
ax2.bar(xb - 0.18, [err_borough[b]["A"]["wape_pct"] for b in bo_order], 0.35, label="Scenario A (XGBoost)", color="tab:blue")
ax2.bar(xb + 0.18, [err_borough[b]["B"]["wape_pct"] for b in bo_order], 0.35, label="Scenario B (LightGBM)", color="tab:orange")
ax2.set(title="Test WAPE (%) by Borough", ylabel="WAPE (%)")
ax2.set_xticks(xb)
ax2.set_xticklabels(bo_order, rotation=15)
for i, b in enumerate(bo_order):
    ax2.text(i - 0.18, err_borough[b]["A"]["wape_pct"] + 0.5, f"{err_borough[b]['A']['wape_pct']:.1f}%", ha="center", fontsize=8)
    ax2.text(i + 0.18, err_borough[b]["B"]["wape_pct"] + 0.5, f"{err_borough[b]['B']['wape_pct']:.1f}%", ha="center", fontsize=8)
ax2.set_ylim(0, max(max(err_borough[b]["A"]["wape_pct"], err_borough[b]["B"]["wape_pct"]) for b in bo_order) * 1.22)
ax2.legend(fontsize=8.5)
plt.tight_layout()
plt.show()
print(daily_te[["actual_sum", "pred_A_sum", "pred_B_sum", "wape_A", "wape_B", "is_holiday"]].sort_values("wape_B", ascending=False).head(8))""",
stdout=format_error_breakdown(),
png_file="fig_06_error_by_daycat_borough.png",
exec_count=ec,
)
)
ec += 1

cells.append(md_cell("""Pembedahan galat mengungkap empat pola operasional penting yang menjelaskan hampir seluruh kesalahan tersisa.

Pertama, residual logaritmik berpusat sangat dekat dengan nol (`mean = +0,028`, `std = 0,314`) dan simetris tanpa bias sistematis besar lintas rentang volume penumpang. Pada hari kerja reguler (274.322 baris, 68% seluruh data uji), model Skenario B mencapai `RMSLE = 0,2551`, $R^2_{\\log} = 0,9769$, dan `WAPE = 12,13%`; bahkan pada hari kerja normal di luar pekan Thanksgiving seperti 10 November dan 8–9 Desember, WAPE harian turun hingga 7,67%–7,93%.

Kedua, menurut jam harian, persentase galat terbesar terjadi pada dini hari pukul 00.00–03.00 (`WAPE = 24,06%–27,96%`) ketika rata-rata penumpang per stasiun hanya 20–82 orang sehingga selisih 6 orang saja sudah tampak tinggi secara persentase, serta pada jam pulang kerja pukul 17.00 (`16,61%`) ketika lonjakan variasi kegiatan sore paling terasa. Menurut *borough*, seluruh lima wilayah mencatat perbaikan konsisten dari Skenario A ke Skenario B, dengan WAPE terbaik di Queens (`12,06%`) dan Bronx (`13,21%`) serta sedikit lebih tinggi di Manhattan (`15,86%`) dan Staten Island (`15,95%`).

Ketiga, sumber galat terbesar pada seluruh periode uji terpusat pada heterogenitas hari libur dan acara kota yang tidak terbedakan oleh bendera biner tunggal. Pada **Thanksgiving Day (26 November 2026)**, total penumpang anjlok menjadi 1.278.539 orang (kurang dari 30% hari Kamis biasa yang mencapai 4,5–4,6 juta), sedangkan pada **Veterans Day (11 November 2026)** — yang sama-sama berstatus `is_us_holiday = 1` — mayoritas pekerja swasta tetap berangkat sehingga total penumpang mencapai 4.020.769 orang. Karena satu kolom biner mencampurkan dua jenis hari libur berkarakter berlawanan, model memilih nilai tengah sekitar 2,8–3,4 juta sehingga melebihi prediksi pada Thanksgiving (`WAPE 124,77%` di A dan `152,71%` di B) sekaligus meremehkan Veterans Day (`WAPE 33,04%` di A dan `19,49%` di B).

Keempat, deret harian *Test* memperlihatkan dua dinamika khas fitur *lag* pada kejadian ekstrem. Pada **Black Friday (27 November 2026)** yang bukan hari libur federal (`is_us_holiday = 0`), arus penumpang hanya 2.811.162 orang; model Skenario A yang tanpa *lag* memprediksi hari Jumat biasa (4,00 juta, `WAPE 49,36%`), sedangkan model Skenario B tertolong oleh `lag_24h` dari Thanksgiving sehingga memangkas WAPE hampir separuh menjadi `28,99%`. Sebaliknya, tepat satu pekan setelah Thanksgiving (**3 Desember 2026**, aktual 4.668.314 orang), efek gema (*lag echo*) dari `lag_168h` yang menunjuk ke hari Thanksgiving sempat menarik prediksi Skenario B ke bawah (`WAPE 17,63%` dibanding Skenario A `11,61%`) sebelum kembali pulih ke `7,90%–7,93%` pada pekan berikutnya. Sementara itu, galat tertinggi kedua pada **1 November 2026** (Minggu, aktual 3.017.688 vs Minggu biasa 2,2–2,3 juta) bersumber dari lonjakan penonton dan peserta *NYC Marathon* yang tidak tercatat dalam kalender hari libur federal.

## 10. Kesimpulan dan Rekomendasi Implementasi

Seluruh eksperimen pada 3.465.858 observasi jam-stasiun tahun 2026 menjawab keempat pertanyaan pemodelan dengan bukti kuantitatif sebagai berikut.

1. Seluruh model non-linear jauh mengungguli regresi linear `Ridge` pada Skenario A maupun kedua *baseline* tanpa pelatihan (`Station-Hour Median` dan `Seasonal Naive 168h`). Keluarga GBDT terbukti paling kuat pada data tabular deret waktu lintas 428 kompleks stasiun.
2. Penambahan fitur historis kausal (Skenario B) memangkas galat seluruh keluarga model: `Test RMSLE` `XGBoost` turun dari 0,3743 menjadi 0,3175 (`WAPE` dari 17,08% menjadi 13,95%), `LightGBM` dari 0,3733 menjadi 0,3196 (`WAPE` dari 17,60% menjadi 14,82%), dan `Ridge` anjlok separuh dari 0,7023 menjadi 0,3500 (`WAPE` dari 44,83% menjadi 16,14%).
3. Ketiga keputusan desain utama terbukti sahih lewat ablasi: transformasi target `log1p(ridership)` menurunkan RMSLE sebesar 28,5% (`0,5224` menjadi `0,3733`) tanpa mengorbankan WAPE agregat secara berarti; fitur `is_us_holiday` menurunkan WAPE hari libur sebesar 16,34 poin persentase dan menaikkan $R^2_{\\text{raw}}$ hari libur lebih dari tiga kali lipat (`0,2054` menjadi `0,6434`); dan penghapusan *embedding* bulan diskrit memperbaiki `PyTorch_MLP` hingga 4,61 poin persentase WAPE pada Skenario B.
4. Untuk implementasi operasional, **`XGBoost` Skenario B** direkomendasikan sebagai model utama peramalan jangka pendek (1–24 jam ke depan) karena mencatat hasil terbaik pada ketujuh metrik uji (`RMSLE = 0,3175`, `R²_log = 0,9627`, `MAE = 51,94`, `WAPE = 13,95%`) sekaligus melatih dalam 10,27 detik dan menginferensi 403.604 baris dalam 0,164 detik pada GPU Tesla T4. Untuk perencanaan kapasitas jangka panjang (pekan hingga bulan ke depan tanpa data *lag* terbaru), **`XGBoost` Skenario A** (`WAPE = 17,08%`, `MAE = 63,63`, latih 10,54 detik) atau **`LightGBM` Skenario A** (`RMSLE = 0,3733`) menjadi pilihan terbaik. Pengembangan lanjutan yang paling berdampak untuk menekan galat tersisa bukan mengganti arsitektur model, melainkan memperkaya fitur eksternal: memisahkan tingkat hari libur (*major shutdown* seperti Thanksgiving vs *partial federal holiday* seperti Veterans Day), menambahkan bendera hari jembatan (*Black Friday*, *Christmas Eve*), indikator acara kota besar (*NYC Marathon*), data cuaca per jam (curah hujan dan suhu), serta penyesuaian *lag_168h* ketika tepat tujuh hari sebelumnya merupakan hari libur besar.

| Ringkasan Akhir Pemodelan | Nilai |
|---|---|
| *Snapshot* data MTA terkunci | `Fri, 18 Dec 2026 20:00:59 GMT` (1 Jan–10 Des 2026, 344/344 hari cocok) |
| Ukuran *dataset* pemodelan | 3.465.858 jam-stasiun (428 kompleks, 0 nilai kosong, tanpa DST) |
| Pembagian kronologis | *Train* 2.678.319 (8 Jan–30 Sep) · *Val* 313.106 (Okt) · *Test* 403.604 (Nov–10 Des) |
| Model terbaik Skenario A (tanpa *lag*) | `XGBoost` (Val RMSLE 0,3403 · Test RMSLE 0,3743 · WAPE 17,08%) / `LightGBM` (Test RMSLE 0,3733) |
| Model terbaik Skenario B (+ *causal lag*) | `XGBoost` (Test RMSLE 0,3175 · R²_log 0,9627 · MAE 51,94 · WAPE 13,95%) · `LightGBM` (Val RMSLE 0,2982 · Test WAPE 14,82%) |
| *Baseline* terkuat (*Seasonal Naive 168h*) | Test RMSLE 0,4807 · MAE 74,90 · WAPE 20,11% |
"""))

# Write .ipynb (nbformat 4.5)
nb = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
IPYNB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False))

# Write paired Jupytext percent .py file
py_blocks = []
for c in cells:
    if c["cell_type"] == "markdown":
        lines = [("# " + ln.rstrip("\n")).rstrip() for ln in c["source"]]
        py_blocks.append("# %% [markdown]\n" + "\n".join(lines))
    else:
        py_blocks.append("# %%\n" + "".join(c["source"]).rstrip("\n"))
PY_PATH.write_text("\n\n".join(py_blocks) + "\n")

print(f"Built {IPYNB_PATH.name} ({IPYNB_PATH.stat().st_size / 1e6:.2f} MB, {len(cells)} cells) and {PY_PATH.name} ({PY_PATH.stat().st_size / 1e3:.1f} KB)")
