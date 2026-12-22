# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fxrdhan/analisis-penumpang-subway-nyc-2026/blob/main/Analisis_Penumpang_Subway_NYC_2026.ipynb)
#
# # Analisis Data Penumpang *Subway* New York City per Jam, Januari–November 2026
#
# **Tugas Besar UTS — Mata Kuliah Data Sains dan Analisis**
#
# | Nama | NIM |
# |---|---|
# | Muhammad Raffi Ibrahim | 101032300020 |
# | Zacky Yusup Hakim | 101032300183 |
# | Firdaus Arif Ramadhani | 101032300131 |
#
# ### Peta Alur *Notebook*
#
# | Tahap | Fokus |
# |---|---|
# | 1. Pengumpulan & Validasi Server | Mengunduh data resmi MTA lewat SODA API pada versi yang dikunci lalu mencocokkan ringkasan hariannya dengan server. |
# | 2. Pemeriksaan & Pembersihan Data | Memeriksa aturan kualitas, konsistensi atribut stasiun, serta efek peralihan jam musim panas (DST), lalu memperbaikinya tanpa membuang baris. |
# | 3. Eksplorasi Data (*EDA*) | Memetakan sebaran penumpang, nilai *outlier*, pola jam/hari/bulan, distribusi *borough* dan kompleks tersibuk, cara bayar, serta korelasi. |
# | 4. Persiapan *Dataset* Pemodelan | Menyusun tabel jam-stasiun bersih lengkap dengan fitur waktu, target transformasi logaritma, dan *one-hot encoding* *borough* ke format Parquet. |
#
# > Seluruh angka dan kesimpulan di *notebook* ini bersandar langsung pada keluaran sel di atasnya atau pada dokumentasi resmi yang ditautkan.

# %% [markdown]
# ## 1. Pendahuluan
#
# Metropolitan Transportation Authority (MTA) mempublikasikan perkiraan jumlah penumpang yang masuk ke setiap kompleks stasiun *subway* New York City untuk setiap jam. Karena data mentahnya sangat besar (hampir 18 juta baris pada periode 2026 ini) dan berpotensi mengalami revisi atau anomali pencatatan, data perlu dikumpulkan secara terukur, diperiksa kelengkapannya terhadap server, lalu dibersihkan sebelum polanya disimpulkan.
#
# ### Pertanyaan Penelitian
#
# 1. **Kelengkapan:** Apakah data yang dikumpulkan lengkap dan sama persis dengan data di server MTA?
# 2. **Kualitas data:** Masalah kualitas apa saja yang ada pada data mentah, dan bagaimana penanganannya?
# 3. **Sebaran & *outlier*:** Bagaimana sebaran jumlah penumpang, termasuk kuartil dan nilai *outlier*-nya?
# 4. **Pola waktu & lokasi:** Pada jam, hari, bulan, dan stasiun mana penumpang paling banyak?
# 5. **Korelasi:** Bagaimana korelasi antarvariabel numerik pada data?
#
# ### Istilah Kunci
#
# | Istilah | Penjelasan Singkat |
# |---|---|
# | **Kompleks stasiun** | Satu lokasi pintu masuk stasiun; kompleks besar seperti Times Sq-42 St dilayani beberapa jalur kereta sekaligus. |
# | ***Borough*** | Lima wilayah kota New York City: Manhattan, Brooklyn, Queens, Bronx, dan Staten Island. |
# | **OMNY & MetroCard** | Dua sistem pembayaran MTA: **OMNY** (*tap* nirsentuh/*contactless*) dan **MetroCard** (kartu gesek). |
# | **Kuartil & IQR** | Q1 (25%), Q2/median (50%), dan Q3 (75%) membagi data terurut menjadi empat bagian; jarak `Q3 − Q1` disebut IQR (*interquartile range*). |
# | ***Outlier* (NIST)** | Menurut [NIST/SEMATECH e-Handbook](https://www.itl.nist.gov/div898/handbook/prc/section1/prc16.htm), nilai di luar `Q1 − 1,5 × IQR` atau `Q3 + 1,5 × IQR` adalah *outlier* ringan, dan di luar `Q1 − 3 × IQR` atau `Q3 + 3 × IQR` adalah *outlier* ekstrem. |
# | **DST** | *Daylight Saving Time* (jam musim panas): jam dimajukan 1 jam pada bulan Maret dan dimundurkan 1 jam pada bulan November. |

# %% [markdown]
# ## 2. Persiapan
#
# Kita memuat pustaka untuk mengolah data (`pandas`, `numpy`), membuat grafik (`matplotlib`), mengambil data dari API (`requests`), serta mengekspor hasil ke Parquet (`pyarrow`), lalu mencetak versinya agar lingkungan eksekusi tercatat jelas.

# %%
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow
import requests

print(f"Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__}")
print(f"matplotlib {matplotlib.__version__} | requests {requests.__version__} | pyarrow {pyarrow.__version__}")

# %% [markdown]
# Mengatur format tampilan tabel (pemisah ribuan, dua angka desimal, dan teks kolom tidak dipotong) serta ukuran baku grafik `10 × 4` inci dengan garis bantu (*grid*) di belakang elemen grafik (`axes.axisbelow = True`). Khusus matriks korelasi nanti memakai ukuran lebih lebar (`14 × 6`).

# %%
pd.set_option("display.float_format", "{:,.2f}".format)
pd.set_option("display.max_colwidth", None)
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["axes.axisbelow"] = True

# %% [markdown]
# ## 3. Pengumpulan Data
#
# ### 3.1 Sumber data
#
# | Keterangan | Isi |
# |---|---|
# | *Dataset* | MTA Subway Hourly Ridership: Beginning 2025 |
# | Pemilik | Metropolitan Transportation Authority (MTA), New York |
# | Halaman | [data.ny.gov/d/5wq4-mkjj](https://data.ny.gov/d/5wq4-mkjj) |
# | Akses | SODA API, `https://data.ny.gov/resource/5wq4-mkjj.csv`, tanpa autentikasi |
# | Isi | Perkiraan jumlah penumpang (MTA menyebutnya *ridership estimates*) yang masuk dengan *tap* OMNY atau gesek MetroCard, per jam |
# | Dokumentasi | [*Overview*](https://data.ny.gov/api/views/5wq4-mkjj/files/fecde4fe-54f3-4233-9b4f-b9ff58d0402e?download=true&filename=MTA_SubwayHourlyRidership_Overview.pdf) dan [kamus data](https://data.ny.gov/api/views/5wq4-mkjj/files/3ad6ff48-c4f5-474c-8c5d-2a51173bd554?download=true&filename=MTA_SubwayHourlyRidership_DataDictionary.pdf) |
#
# - **Penguncian versi data (`Last-Modified`):** Data diambil dengan *query* SoQL lewat HTTP. Menurut halaman *dataset*, data diperbarui setiap pekan, dan menurut *overview* MTA, data yang sudah terbit dapat direvisi bila ada transaksi yang terlambat masuk. Agar hasil tidak berubah-ubah, *notebook* ini mengunci satu versi data melalui *header* `Last-Modified`, yang menurut [dokumentasi Socrata](https://dev.socrata.com/docs/response-codes) menandai kapan *dataset* di balik jawaban server terakhir diperbarui.
# - **Periode analisis:** 1 Januari 2026 pukul 00.00 sampai 11 November 2026 pukul 23.00. Versi data ini sudah memuat jam sesudahnya (lihat Bagian 3.2), tetapi periodenya dibuat sama dengan analisis versi pertama (versi data 18 November 2026) agar hasil keduanya dapat dibandingkan.

# %%
API = "https://data.ny.gov/resource/5wq4-mkjj.csv"
VERSION = "Wed, 25 Nov 2026 15:25:38 GMT"
START = pd.Timestamp("2026-01-01 00:00")
END = pd.Timestamp("2026-11-11 23:00")

# %% [markdown]
# Fungsi bantu `soda()` mengirim satu *query* SoQL dan menjaga konsistensi versi data selama pengunduhan:
#
# - **Coba ulang otomatis:** Permintaan diulang jika koneksi terputus atau jika jawaban berasal dari versi yang lebih lama daripada `VERSION`.
# - **Berhenti cepat (*fail fast*):** Jika server sudah menjawab dengan versi yang lebih baru daripada `VERSION`, `soda()` langsung berhenti sambil menampilkan versi baru tersebut agar potongan data tidak tercampur antarversi.
# - **Kode stasiun sebagai teks:** `station_complex_id` dibaca sebagai `str` karena kamus data menyebut tipenya *alphanumeric* (ada kode berhuruf seperti `TRAM1`).
#
# > **Ingin menjalankan pada versi terbaru?** Salin nilai versi baru dari pesan galat ke `VERSION`, lalu jalankan ulang *notebook*; periode tetap dibatasi oleh `START` dan `END`. Angka yang dihasilkan dapat sedikit berbeda dari keluaran tersimpan di *notebook* ini karena MTA dapat merevisi data yang sudah terbit.

# %%
def soda(params):
    """Runs one SoQL query on the fixed data version and returns the CSV answer as a DataFrame."""
    for _ in range(30):
        try:
            response = requests.get(API, params=params, timeout=900)
            response.raise_for_status()
        except requests.RequestException:
            time.sleep(10)
            continue
        version = response.headers.get("Last-Modified", "")
        if version == VERSION:
            return pd.read_csv(io.StringIO(response.text), dtype={"station_complex_id": str})
        if version and parsedate_to_datetime(version) > parsedate_to_datetime(VERSION):
            raise RuntimeError(f"The server now serves data version {version!r}, newer than VERSION; see section 3.1")
        time.sleep(10)
    raise RuntimeError(f"The server did not answer with data version {VERSION}")


def between(start, end):
    """SoQL condition for the hours from start to end."""
    return f"transit_timestamp between '{start:%Y-%m-%dT%H:%M:%S}' and '{end:%Y-%m-%dT%H:%M:%S}'"

# %% [markdown]
# ### 3.2 Isi server pada versi data ini
#
# Sebelum mengunduh data tahun 2026, kita cek terlebih dahulu jam paling awal, jam paling akhir, dan total seluruh baris yang ada di server pada versi ini.

# %%
soda({"$select": "min(transit_timestamp) AS first_hour, max(transit_timestamp) AS last_hour, count(*) AS rows"})

# %% [markdown]
# Selanjutnya, kita meminta server menghitung ringkasan harian untuk periode 2026 (jumlah baris serta total `ridership` dan `transfers`). Ringkasan yang dihitung langsung oleh server ini akan menjadi acuan validasi data unduhan di Bagian 5.1.

# %%
server_daily = soda({
    "$select": "date_trunc_ymd(transit_timestamp) AS day, count(*) AS rows, "
               "sum(ridership) AS ridership, sum(transfers) AS transfers",
    "$where": between(START, END), "$group": "day", "$order": "day", "$limit": 1000,
})
server_daily["day"] = pd.to_datetime(server_daily["day"])
print(f"{len(server_daily)} days | {server_daily['rows'].sum():,} rows on the server")

# %% [markdown]
# ### 3.3 Mengunduh data
#
# Agar tiap permintaan tetap ringan dan tidak mudah terputus, data diunduh per minggu (sekitar 350–430 ribu baris per minggu). Empat minggu diunduh paralel memakai `ThreadPoolExecutor`, lalu digabungkan menjadi satu tabel `raw`.

# %%
def download_week(start):
    """All rows of the 7 days that begin at `start`."""
    end = min(start + pd.Timedelta(days=7) - pd.Timedelta(hours=1), END)
    return soda({"$where": between(start, end), "$order": ":id", "$limit": 1_000_000})


weeks = pd.date_range(START, END, freq="7D")
with ThreadPoolExecutor(max_workers=4) as pool:
    parts = list(pool.map(download_week, weeks))
print(f"{len(parts)} weeks | smallest week {min(map(len, parts)):,} rows | largest week {max(map(len, parts)):,} rows")

# %%
raw = pd.concat(parts, ignore_index=True)
del parts
raw["transit_timestamp"] = pd.to_datetime(raw["transit_timestamp"])
print(f"Downloaded {len(raw):,} rows x {raw.shape[1]} columns")

# %% [markdown]
# ## 4. Pemahaman Data
#
# ### 4.1 Kolom dan tipe data
#
# Memeriksa nama kolom dan tipe data awal hasil pembacaan CSV pada tabel `raw`.

# %%
raw.dtypes

# %% [markdown]
# Penjelasan tiap kolom mengacu pada kamus data resmi MTA (kecuali kolom `georeference` yang tidak tercantum di kamus data, sehingga artinya dibaca langsung dari isinya):
#
# | Kolom | Arti |
# |---|---|
# | `transit_timestamp` | Jam masuk dalam waktu lokal New York, dibulatkan ke bawah ke jam penuh (masuk pukul 13.37 dicatat 13.00) |
# | `transit_mode` | Moda: `subway`, `staten_island_railway` (Staten Island Railway), atau `tram` (Roosevelt Island Tramway) |
# | `station_complex_id` | Kode unik kompleks stasiun |
# | `station_complex` | Nama kompleks stasiun beserta jalur yang berhenti di sana |
# | `borough` | Wilayah kota tempat stasiun berada |
# | `payment_method` | Cara bayar saat masuk: `omny` atau `metrocard` |
# | `fare_class_category` | Kelompok jenis tarif, misalnya `OMNY - Full Fare` |
# | `ridership` | Jumlah penumpang yang masuk pada jam, kompleks stasiun, dan jenis tarif tersebut |
# | `transfers` | Bagian dari `ridership` yang masuk lewat transfer gratis dari bus ke *subway* atau dari luar jaringan (*out-of-network*); perpindahan jalur di dalam satu kompleks tidak tercatat di sini |
# | `latitude`, `longitude` | Koordinat kompleks stasiun |
# | `georeference` | Koordinat yang sama dalam bentuk teks `POINT (bujur lintang)` |

# %% [markdown]
# ### 4.2 Contoh baris
#
# Melihat 5 baris pertama untuk mengenali struktur dan nilai awal pada tabel `raw`.

# %%
raw.head()

# %% [markdown]
# Penting diperhatikan: **satu baris hanya memuat penumpang untuk satu jenis tarif saja**, bukan seluruh penumpang sebuah stasiun dalam satu jam. Sebagai contoh, penumpang yang masuk ke Times Sq-42 St pada 11 November 2026 pukul 08.00 tersebar ke beberapa baris berikut:

# %%
is_station = raw["station_complex_id"] == "611"
is_hour = raw["transit_timestamp"] == "2026-11-11 08:00"
example = raw[is_station & is_hour].sort_values("ridership", ascending=False)
example[["payment_method", "fare_class_category", "ridership", "transfers"]]

# %%
print("Riders entering this station complex in this hour:", example["ridership"].sum())

# %% [markdown]
# ### 4.3 Cakupan data
#
# Meringkas rentang jam, jumlah hari, jumlah kompleks stasiun, dan total entri penumpang yang berhasil diunduh.

# %%
print("First hour        :", raw["transit_timestamp"].min())
print("Last hour         :", raw["transit_timestamp"].max())
print("Days              :", raw["transit_timestamp"].dt.normalize().nunique())
print("Station complexes :", raw["station_complex_id"].nunique())
print(f"Total ridership   : {raw['ridership'].sum():,.0f}")

# %% [markdown]
# > **Ringkasan Temuan — Bagian 4:**
# > - **Ukuran & cakupan:** Data hasil unduhan berisi **17.586.768 baris** dan **12 kolom** untuk **315 hari** (1 Januari–11 November 2026) di **428 kompleks stasiun**, dengan total `ridership` **1.156.440.030**.
# > - **Tipe data:** `ridership` dan `transfers` masih tersimpan sebagai bilangan desimal (`float64`) walaupun menyatakan hitungan orang.
# > - **Granularitas baris:** Satu baris mewakili satu jenis tarif; misalnya, **10.830** penumpang Times Sq-42 St pada 11 November 2026 pukul 08.00 tersebar di **7 baris**, dengan **10.092** di antaranya memakai `OMNY - Full Fare`.
# > - **Arti hitungan:** Yang dicatat adalah setiap kali penumpang masuk (*entry*), sehingga orang yang sama terhitung lagi setiap kali memasuki stasiun.

# %% [markdown]
# ## 5. Validasi Data dengan *Query*
#
# ### 5.1 Kelengkapan dibandingkan dengan server
#
# Data hasil unduhan diringkas per hari dengan rumus yang sama seperti *query* server di Bagian 3.2, lalu dicocokkan hari demi hari untuk memastikan tidak ada baris yang hilang atau terpotong saat pengunduhan.

# %%
local_daily = raw.groupby(raw["transit_timestamp"].dt.normalize()).agg(
    rows=("ridership", "size"), ridership=("ridership", "sum"), transfers=("transfers", "sum"))
check = server_daily.merge(local_daily, left_on="day", right_index=True, how="left", suffixes=("_server", "_local"))
check["same"] = ((check["rows_server"] == check["rows_local"])
                 & (check["ridership_server"] == check["ridership_local"])
                 & (check["transfers_server"] == check["transfers_local"]))
print(f"Days identical to the server: {check['same'].sum()} of {len(check)}")
assert check["same"].all() and len(local_daily) == len(check), "Downloaded data differs from the server"

# %% [markdown]
# ### 5.2 Aturan kualitas dengan `DataFrame.query`
#
# Setiap aturan ditulis sebagai ekspresi *query* yang memilih baris **pelanggar** (hasil ideal = `0` baris). Kesembilan aturan diturunkan langsung dari dokumentasi MTA:
#
# - **Hitungan orang:** `ridership ≥ 1`, `transfers ≥ 0`, `transfers ≤ ridership` (karena transfer merupakan bagian dari penumpang masuk), serta keduanya harus berupa bilangan bulat.
# - **Format waktu:** `transit_timestamp` harus tepat pada jam penuh (`:00:00`).
# - **Nilai kategori & kesesuaian tarif:** `payment_method`, `transit_mode`, dan `borough` hanya boleh berisi nilai sah menurut dokumentasi (`Staten Island` diikutkan karena *overview* mencakup Staten Island Railway). Selain itu, bagian awal `fare_class_category` sebelum tanda `' - '` (dalam huruf kecil) harus sama dengan `payment_method`.

# %%
RULES = {
    "ridership below 1": "ridership < 1",
    "negative transfers": "transfers < 0",
    "transfers above ridership": "transfers > ridership",
    "non-integer counts": "ridership % 1 != 0 or transfers % 1 != 0",
    "timestamp not on the hour": "transit_timestamp != transit_timestamp.dt.floor('h')",
    "unknown payment method": "payment_method not in ['omny', 'metrocard']",
    "fare class not matching payment": "fare_class_category.str.split(' - ').str[0].str.lower() != payment_method",
    "unknown transit mode": "transit_mode not in ['subway', 'staten_island_railway', 'tram']",
    "unknown borough": "borough not in ['Bronx', 'Brooklyn', 'Manhattan', 'Queens', 'Staten Island']",
}
violations = pd.Series({name: len(raw.query(rule)) for name, rule in RULES.items()}, name="rows")
violations

# %% [markdown]
# **Menelusuri transfer negatif:** Aturan di atas mendeteksi 294 baris dengan `transfers < 0`. Kita kelompokkan per kompleks stasiun untuk melihat sebaran nilai dan rentang waktunya:

# %%
negative = raw.query("transfers < 0")
negative.groupby("station_complex").agg(
    rows=("transfers", "size"), lowest=("transfers", "min"), total=("transfers", "sum"),
    first_hour=("transit_timestamp", "min"), last_hour=("transit_timestamp", "max"))

# %% [markdown]
# **Konsistensi atribut kompleks stasiun:** Atribut tetap stasiun (nama, *borough*, moda, dan koordinat) seharusnya tunggal untuk setiap `station_complex_id`. Kita hitung berapa kode stasiun yang memiliki lebih dari satu nilai:

# %%
station_attributes = raw.groupby("station_complex_id").agg(
    names=("station_complex", "nunique"), boroughs=("borough", "nunique"), modes=("transit_mode", "nunique"),
    latitudes=("latitude", "nunique"), longitudes=("longitude", "nunique"))
(station_attributes > 1).sum()

# %% [markdown]
# **Rincian stasiun bermoda ganda:** Menelusuri isi baris pada satu kode stasiun yang memiliki lebih dari satu nilai `transit_mode`:

# %%
multi_mode = station_attributes.index[station_attributes["modes"] > 1]
raw[raw["station_complex_id"].isin(multi_mode)].groupby(["station_complex", "transit_mode"]).size()

# %% [markdown]
# **Redundansi kolom koordinat:** Mengecek apakah kolom `georeference` selalu identik dengan pasangan `latitude` dan `longitude` pada semua lokasi unik:

# %%
places = raw[["latitude", "longitude", "georeference"]].drop_duplicates()
expected = "POINT (" + places["longitude"].astype(str) + " " + places["latitude"].astype(str) + ")"
print(f"Unique places: {len(places)} | georeference different from latitude/longitude: {(places['georeference'] != expected).sum()}")

# %% [markdown]
# **Kelengkapan jam kalender (cek DST musim semi):** Membandingkan daftar seluruh jam kalender pada periode analisis dengan jam yang tercatat di `raw`:

# %%
all_hours = pd.date_range(START, END, freq="h")
missing_hours = all_hours.difference(raw["transit_timestamp"].unique())
print(f"Hours in the period: {len(all_hours):,} | hours without rows: {len(missing_hours)}")
print(missing_hours.tolist())

# %% [markdown]
# **Cek jam ganda (DST musim gugur):** Pada Minggu, 1 November 2026, waktu dimundurkan dari pukul 02.00 ke 01.00 sehingga rentang 01.00–01.59 terjadi dua kali. Kita bandingkan total penumpang label `2026-11-01 01:00` dengan jam yang sama sepekan sebelum dan sesudahnya:

# %%
for hour in ["2026-10-25 01:00", "2026-11-01 01:00", "2026-11-08 01:00"]:
    print(f"{hour}: {raw.loc[raw['transit_timestamp'] == hour, 'ridership'].sum():,.0f} riders")

# %% [markdown]
# > **Ringkasan Temuan — Bagian 5:**
# > - **Utuh terhadap server:** Ringkasan harian data unduhan identik dengan ringkasan server pada **315 dari 315 hari** (jumlah baris, total `ridership`, dan total `transfers`).
# > - **Transfer negatif:** Dari sembilan aturan, hanya satu yang dilanggar—**294 baris** memiliki `transfers < 0`, seluruhnya dari 4 kompleks (Beach 67 St, 14 St/6 Av, Metropolitan Av/Lorimer St, dan Woodhaven Blvd) antara **17 Mei–31 Oktober 2026**, dengan nilai terendah **−30** dan jumlah **−366**.
# > - **Moda tidak konsisten:** Nama, *borough*, dan koordinat selalu tunggal per kode stasiun; anomali hanya ada pada **St George (SIR)** dengan **2 baris** tercatat `subway` dibanding **44.573 baris** `staten_island_railway`.
# > - **Koordinat ganda:** Ke-**428** kombinasi unik `latitude`/`longitude` cocok persis dengan `georeference`, sehingga kolom teks tersebut redundan.
# > - **Waktu & jenis tarif valid:** Seluruh jam tercatat tepat di jam penuh dan awalan setiap `fare_class_category` cocok dengan `payment_method`.
# > - **Efek DST Maret & November:** Dari **7.560 jam** kalender, hanya **8 Maret 2026 pukul 02.00** yang kosong—sesuai [aturan DST Amerika Serikat](https://www.nist.gov/pml/time-and-frequency-division/popular-links/daylight-saving-time-dst), jam dimajukan langsung dari 02.00 ke 03.00. Sebaliknya pada **1 November 2026**, pukul 01.00–01.59 terjadi dua kali namun hanya tercatat satu label `01.00` berisi **134.690** penumpang (lebih dari empat kali lipat pekan sebelumnya **29.625** dan sesudahnya **28.616**), tanpa keterangan bagaimana kedua jam itu digabungkan.

# %% [markdown]
# ## 6. *Pre-processing*
#
# ### 6.1 Nilai kosong dan baris ganda
#
# Langkah awal pembersihan adalah memastikan tidak ada nilai kosong (`NaN`) pada ke-12 kolom.

# %%
raw.isna().sum()

# %% [markdown]
# Menurut deskripsi *dataset*, setiap baris mewakili satu kombinasi jam, kompleks stasiun, cara bayar, dan jenis tarif (`KEY`). Kita periksa apakah ada kunci kombinasi yang berulang maupun baris yang identik di seluruh kolom.

# %%
KEY = ["transit_timestamp", "station_complex_id", "payment_method", "fare_class_category"]
print("Rows with a repeated key :", raw.duplicated(subset=KEY).sum())
print("Fully identical rows     :", raw.duplicated().sum())

# %% [markdown]
# Hasil pemeriksaan menunjukkan **0 nilai kosong** dan **0 baris ganda**, sehingga tidak ada baris yang perlu dihapus.
#
# **Rencana penanganan temuan Bagian 5:**
#
# | Temuan | Kolom | Penanganan | Alasan |
# |---|---|---|---|
# | 294 nilai negatif | `transfers` | Diubah menjadi 0 (`clip(lower=0)`) | Menurut kamus data, `transfers` adalah jumlah orang sehingga tidak mungkin negatif; 0 adalah nilai sah terkecil, dan `ridership` pada baris yang sama tetap |
# | 2 baris St George bermoda `subway` | `transit_mode` | Diganti moda terbanyak kompleks itu, `staten_island_railway` | Nama kompleksnya `St George (SIR)`, dan 44.573 baris lainnya tercatat sebagai Staten Island Railway |
# | Hitungan bertipe desimal | `ridership`, `transfers` | Diubah ke bilangan bulat `int32` | Tidak ada nilai pecahan (aturan `non-integer counts` bernilai 0) |
# | Koordinat tersimpan dua kali | `georeference` | Kolom dihapus | Isinya selalu sama dengan `latitude` dan `longitude` |
# | Label jam DST | `transit_timestamp` | Ditandai kolom baru `is_dst_transition` dan tidak diikutkan pada analisis per jam | Penumpangnya tercatat, tetapi jam masuk yang sebenarnya tidak dapat dipastikan |

# %% [markdown]
# ### 6.2 Membersihkan data
#
# `DST_HOURS` memuat kedua jam peralihan DST (8 Maret 02.00 memang tidak punya baris sehingga yang tertandai hanya 1 November 01.00). Untuk moda stasiun, setiap kompleks diseragamkan ke moda yang paling sering muncul (*mode*) pada kompleks tersebut.

# %%
DST_HOURS = [pd.Timestamp("2026-03-08 02:00"), pd.Timestamp("2026-11-01 01:00")]
station_mode = raw.groupby("station_complex_id")["transit_mode"].agg(lambda modes: modes.mode()[0])

clean = raw.drop(columns="georeference")
clean["transit_mode"] = clean["station_complex_id"].map(station_mode)
clean["transfers"] = clean["transfers"].clip(lower=0)
clean[["ridership", "transfers"]] = clean[["ridership", "transfers"]].astype("int32")
clean["is_dst_transition"] = clean["transit_timestamp"].isin(DST_HOURS)
print(f"Rows flagged is_dst_transition: {clean['is_dst_transition'].sum():,}")

# %% [markdown]
# ### 6.3 Validasi ulang
#
# Menjalankan ulang kesembilan aturan validasi pada tabel `clean` untuk memastikan seluruh pelanggaran sudah tertangani.

# %%
violations_after = pd.Series({name: len(clean.query(rule)) for name, rule in RULES.items()}, name="rows")
pd.DataFrame({"before": violations, "after": violations_after})

# %% [markdown]
# **Pemeriksaan ulang atribut stasiun:** Memastikan setelah perbaikan St George (SIR), tidak ada lagi `station_complex_id` yang memiliki lebih dari satu nama, *borough*, moda, atau koordinat:

# %%
attributes_after = clean.groupby("station_complex_id")[
    ["station_complex", "borough", "transit_mode", "latitude", "longitude"]].nunique()
(attributes_after > 1).sum()

# %% [markdown]
# **Perbandingan sebelum vs sesudah pembersihan:** Memastikan jumlah baris dan total `ridership` tetap sama, serta memverifikasi selisih total `transfers` akibat perubahan 294 nilai negatif menjadi 0:

# %%
summary = pd.DataFrame({
    "before": [len(raw), raw["ridership"].sum(), raw["transfers"].sum()],
    "after": [len(clean), clean["ridership"].sum(), clean["transfers"].sum()],
}, index=["rows", "total ridership", "total transfers"]).astype("int64")
summary["difference"] = summary["after"] - summary["before"]
summary

# %% [markdown]
# **Struktur akhir tabel `clean`:** Memeriksa daftar kolom, tipe data baru, dan penggunaan memori:

# %%
clean.info()

# %% [markdown]
# > **Ringkasan Temuan — Bagian 6:**
# > - **Validasi ulang lolos:** Kesembilan aturan kini mencatat **0 pelanggaran**, dan setiap kode stasiun hanya memiliki satu moda.
# > - **Integritas hitungan:** Jumlah baris tetap **17.586.768** dan total `ridership` tetap **1.156.440.030**; total `transfers` naik **366**, tepat sebesar nilai mutlak transfer negatif yang diubah menjadi 0.
# > - **Penanda DST:** Sebanyak **1.826 baris** pada label 1 November 2026 pukul 01.00 ditandai `is_dst_transition = True`.
# > - **Skema bersih:** Tabel `clean` terdiri atas **12 kolom** (`georeference` dihapus, `is_dst_transition` ditambahkan, dan `ridership` serta `transfers` bertipe `int32`).

# %% [markdown]
# ## 7. Eksplorasi Data (*Exploratory Data Analysis*)
#
# ### 7.1 Statistik deskriptif per baris
#
# Pada data mentah per jenis tarif, kebanyakan baris bernilai kecil karena satu jam-stasiun terpecah ke beberapa tarif. Fungsi `describe_counts()` menambahkan IQR, modus, dan *skewness* pada `describe()` (*skewness* positif berarti ekor sebaran memanjang ke arah nilai besar).

# %%
def describe_counts(frame):
    """describe() with Q1-Q3 labels, IQR, mode, and skewness."""
    stats = frame.describe().T.rename(columns={"25%": "Q1", "50%": "Q2 (median)", "75%": "Q3"})
    stats["count"] = stats["count"].astype("int64")
    stats["IQR"] = stats["Q3"] - stats["Q1"]
    stats["mode"] = frame.mode().iloc[0]
    stats["skewness"] = frame.skew()
    return stats


describe_counts(clean[["ridership", "transfers"]])

# %% [markdown]
# ### 7.2 Penumpang per stasiun per jam
#
# Semua baris pada jam dan kompleks stasiun yang sama dijumlahkan menjadi tabel `station_hour`, sehingga satu baris mencerminkan seluruh penumpang yang masuk ke satu kompleks dalam satu jam. Baris bertanda `is_dst_transition` dikecualikan agar jam ganda 1 November pukul 01.00 tidak mendistorsi sebaran per jam.

# %%
stations = clean.drop_duplicates("station_complex_id")[
    ["station_complex_id", "station_complex", "transit_mode", "borough", "latitude", "longitude"]]
station_hour = (clean[~clean["is_dst_transition"]]
                .groupby(["transit_timestamp", "station_complex_id"], as_index=False)[["ridership", "transfers"]].sum())
station_hour = station_hour.merge(stations, on="station_complex_id")
print(f"{len(station_hour):,} station-hours from {len(stations)} station complexes")

# %% [markdown]
# **Jam-stasiun yang tidak memiliki baris:** Karena data MTA tidak pernah mencatat baris bernilai nol penumpang, tidak semua kombinasi jam dan kompleks hadir di `station_hour`. Mari hitung berapa banyak kombinasi yang absen:

# %%
hours_in_table = station_hour["transit_timestamp"].nunique()
possible = hours_in_table * len(stations)
absent = possible - len(station_hour)
print(f"{hours_in_table:,} hours x {len(stations)} station complexes = {possible:,} possible station-hours")
print(f"Station-hours without any row: {absent:,} ({absent / possible:.2%})")

# %% [markdown]
# **Statistik deskriptif tingkat jam-stasiun:** Ringkasan distribusi `ridership` dan `transfers` setelah digabung per kompleks stasiun per jam:

# %%
describe_counts(station_hour[["ridership", "transfers"]])

# %% [markdown]
# > **Ringkasan Temuan — Bagian 7.1 & 7.2:**
# > - **Tingkat baris (per tarif):** `ridership` memiliki Q1 = **2**, median **7**, Q3 = **27**, modus **1**, dan rata-rata **65,76**. Median `transfers` = **0** (sedikitnya separuh baris tidak memuat transfer).
# > - **Tingkat jam-stasiun:** Agregasi (tanpa label jam DST) menghasilkan **3.187.735 baris** dengan Q1 = **40**, median **140**, Q3 = **378** (IQR = **338**), dan maksimum **25.147** penumpang.
# > - **Jam-stasiun absen:** Dari **3.234.824** kombinasi yang mungkin (`7.558 jam × 428 kompleks`), sebanyak **47.089 jam-stasiun (1,46%)** tidak memiliki baris. Karena dokumentasi tidak menjelaskan apakah itu berarti nol penumpang atau stasiun tutup, statistik jam-stasiun hanya mencakup jam yang tercatat.
# > - **Ketimpangan (*skewness*):** Bernilai positif tinggi di kedua tingkat (**17,79** per baris dan **7,67** per jam-stasiun), menandakan ekor panjang ke arah nilai besar.

# %% [markdown]
# ### 7.3 Analisis *outlier* dengan IQR
#
# Menggunakan definisi pagar (*fence*) NIST dari Bagian 1, dua sel berikut menghitung batas kuartil `station_hour["ridership"]` lalu mengelompokkan setiap jam-stasiun menjadi `none`, `mild`, atau `extreme`.

# %%
q1, q3 = station_hour["ridership"].quantile([0.25, 0.75])
iqr = q3 - q1
fences = pd.Series({
    "lower outer fence (Q1 - 3 IQR)": q1 - 3 * iqr, "lower inner fence (Q1 - 1.5 IQR)": q1 - 1.5 * iqr,
    "upper inner fence (Q3 + 1.5 IQR)": q3 + 1.5 * iqr, "upper outer fence (Q3 + 3 IQR)": q3 + 3 * iqr,
}, name="riders")
fences

# %%
riders = station_hour["ridership"]
station_hour["outlier"] = np.select(
    [(riders > q3 + 3 * iqr) | (riders < q1 - 3 * iqr), (riders > q3 + 1.5 * iqr) | (riders < q1 - 1.5 * iqr)],
    ["extreme", "mild"], "none")
counts = station_hour["outlier"].value_counts()
pd.DataFrame({"station_hours": counts.map("{:,}".format), "share_pct": counts / len(station_hour) * 100})

# %% [markdown]
# Perbandingan *box plot* pada skala asli dan skala logaritma natural `ln(1 + x)` (`np.log1p`, transformasi yang juga dipakai di Bagian 7.4 dan 8). Titik di luar garis *whisker* adalah nilai di luar `Q1 − 1,5 × IQR` atau `Q3 + 1,5 × IQR` yang dihitung pada skala masing-masing panel.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.boxplot(station_hour["ridership"], flierprops={"markersize": 2, "alpha": 0.3})
ax1.set(title="Riders per station-hour", ylabel="riders", xticks=[])
ax2.boxplot(np.log1p(station_hour["ridership"]), flierprops={"markersize": 2, "alpha": 0.3})
ax2.set(title="log(1 + riders) per station-hour", ylabel="log(1 + riders)", xticks=[])
plt.tight_layout()
plt.show()

# %% [markdown]
# **Kompleks penyumbang *outlier* ekstrem:** Mari lihat 10 kompleks stasiun dengan frekuensi *outlier* ekstrem terbanyak. Kolom `share_of_station_hours_pct` menunjukkan berapa persen dari seluruh jam tercatat kompleks tersebut yang masuk kategori *outlier* ekstrem:

# %%
extreme = station_hour[station_hour["outlier"] == "extreme"]
top_extreme = extreme["station_complex"].value_counts().head(10).to_frame("extreme_station_hours")
hours_per_station = station_hour["station_complex"].value_counts()
top_extreme["share_of_station_hours_pct"] = top_extreme["extreme_station_hours"] / hours_per_station[top_extreme.index] * 100
print(f"Extreme outliers: {len(extreme):,} station-hours at {extreme['station_complex_id'].nunique()} station complexes")
print(f"Share held by the 10 complexes below: {top_extreme['extreme_station_hours'].sum() / len(extreme):.1%}")
top_extreme

# %% [markdown]
# **Nilai puncak di data:** Untuk memastikan angka ekstrem bukan kesalahan pencatatan, berikut 5 jam-stasiun dengan jumlah penumpang tertinggi pada tabel `station_hour`:

# %%
station_hour.nlargest(5, "ridership")[["transit_timestamp", "station_complex", "ridership", "transfers"]]

# %% [markdown]
# **Sebaran jam terjadinya *outlier* ekstrem:** Melihat jumlah *outlier* ekstrem pada setiap jam sepanjang 24 jam (jam bernilai 0 tetap ditampilkan), diikuti 6 jam dengan porsi terbesar:

# %%
extreme_hours = extreme["transit_timestamp"].dt.hour.value_counts().reindex(range(24), fill_value=0)
extreme_hours.plot(kind="bar", rot=0, title="Extreme outliers by hour of day", xlabel="hour of day",
                   ylabel="station-hours")
plt.show()

# %%
(extreme_hours.sort_values(ascending=False) / len(extreme) * 100).head(6).rename_axis("hour").to_frame("share_pct")

# %% [markdown]
# > **Ringkasan Temuan — Bagian 7.3:**
# > - **Hanya di sisi atas:** Kedua batas bawah bernilai negatif sehingga tidak ada *outlier* bawah. Sebanyak **137.787** jam-stasiun (**4,32%**) tergolong *outlier* ringan (`> 885`) dan **159.667** (**5,01%**) tergolong *outlier* ekstrem (`> 1.392`).
# > - **Terkumpul di stasiun hub besar:** *Outlier* ekstrem muncul di **169 kompleks**, dengan **31,2%** berasal dari 10 kompleks teratas. Pada **Times Sq-42 St**, **81,56%** dari seluruh jamnya tergolong *outlier* ekstrem—artinya batas IQR global ini terutama menandai ukuran stasiun besar, bukan semata anomali sesaat.
# > - **Jam & puncak tertinggi:** *Outlier* ekstrem paling sering terjadi pukul **17.00 (11,87%)**, **16.00 (10,74%)**, dan **08.00 (10,36%)**. Kelima jam-stasiun terbesar terjadi di **Grand Central-42 St pukul 17.00**, dengan puncak **25.147** penumpang pada **15 Juli 2026**.
# > - **Keputusan penanganan:** Pada *box plot* skala `ln(1 + x)` pun titik di luar *whisker* hanya berada di sisi atas. Karena seluruh nilai ini sah dan mencerminkan jam sibuk di stasiun besar, *outlier* **dipertahankan** sebagai data asli; kemiringannya ditangani dengan transformasi logaritma di Bagian 8.

# %% [markdown]
# ### 7.4 Bentuk sebaran
#
# Membandingkan histogram penumpang per jam-stasiun pada skala asli vs setelah transformasi logaritma natural `ln(1 + x)`, lalu menghitung perubahan nilai *skewness*-nya.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
station_hour["ridership"].plot(kind="hist", bins=60, ax=ax1, title="Riders per station-hour")
np.log1p(station_hour["ridership"]).plot(kind="hist", bins=60, ax=ax2, title="log(1 + riders) per station-hour")
for ax, label in [(ax1, "riders"), (ax2, "log(1 + riders)")]:
    ax.set(xlabel=label, ylabel="thousand station-hours")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value / 1000:,.0f}")
plt.tight_layout()
plt.show()

# %%
print(f"Skewness of riders per station-hour : {station_hour['ridership'].skew():.2f}")
print(f"Skewness after log1p transformation : {np.log1p(station_hour['ridership']).skew():.2f}")

# %% [markdown]
# > **Ringkasan Temuan — Bagian 7.4:**
# > - **Skala asli:** Sebagian besar jam-stasiun menumpuk di sisi kiri dengan ekor sangat panjang ke kanan (*skewness* **7,67**).
# > - **Skala `ln(1 + x)`:** Transformasi menurunkan *skewness* menjadi **−0,26** dan menghasilkan sebaran yang mendekati simetris.

# %% [markdown]
# ### 7.5 Pola waktu
#
# **Profil per jam (hari kerja vs akhir pekan):** Total penumpang seluruh stasiun per jam dirata-ratakan menurut jam hari, tanpa label jam ganda DST 1 November pukul 01.00. Hari kerja berarti Senin–Jumat (termasuk hari libur pada hari tersebut), sedangkan akhir pekan berarti Sabtu–Minggu.

# %%
hourly = clean[~clean["is_dst_transition"]].groupby("transit_timestamp")["ridership"].sum().to_frame()
hourly["hour"] = hourly.index.hour
hourly["day_type"] = ["Weekend" if day >= 5 else "Weekday" for day in hourly.index.dayofweek]
hour_profile = hourly.groupby(["hour", "day_type"])["ridership"].mean().unstack() / 1000
ax = hour_profile.plot(marker="o", xticks=range(0, 24, 2), title="Average riders per hour, all stations",
                       xlabel="hour of day (local time)", ylabel="thousand riders")
ax.legend(title="")
plt.show()

# %%
hour_profile

# %% [markdown]
# **Pola antarhari dalam seminggu:** Total harian dihitung dari seluruh baris `clean` (termasuk `is_dst_transition`, karena tanggal barisnya tetap benar), lalu dirata-ratakan menurut nama hari agar jumlah kemunculan hari yang berbeda tetap setara:

# %%
daily = clean.groupby(clean["transit_timestamp"].dt.normalize())["ridership"].sum()
daily.index.name = "date"
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
by_weekday = daily.groupby(daily.index.day_name()).agg(days="count", average_riders="mean")
by_weekday = by_weekday.reindex(DAY_ORDER).rename_axis("day")
by_weekday

# %%
(by_weekday["average_riders"] / 1e6).plot(kind="bar", rot=0, title="Average riders per day, by day of week",
                                         xlabel="", ylabel="million riders")
plt.show()

# %% [markdown]
# **Pola antarbulan:** Berikutnya kita hitung rata-rata penumpang harian per bulan sepanjang 2026. Grafik batang hanya menampilkan 10 bulan penuh (Januari–Oktober) karena November baru berjalan 11 hari:

# %%
monthly = daily.groupby(daily.index.to_period("M")).agg(days="count", average_riders="mean").rename_axis("month")
monthly

# %%
full_months = monthly[monthly["days"] == monthly.index.days_in_month]
(full_months["average_riders"] / 1e6).plot(kind="bar", rot=0, title="Average riders per day, full months of 2026",
                                           xlabel="", ylabel="million riders")
plt.show()

# %% [markdown]
# **Tren harian sepanjang 2026:** Menampilkan total penumpang harian bersama rata-rata bergerak 7 hari (*7-day rolling average*) untuk melihat pola mingguan dan penurunan tajam:

# %%
ax = (daily / 1e6).plot(alpha=0.4, label="daily total", title="Riders per day, all stations", ylabel="million riders")
(daily.rolling(7, center=True).mean() / 1e6).plot(ax=ax, label="7-day average", xlabel="")
ax.legend()
plt.show()

# %% [markdown]
# **Hari-hari tersepi:** Grafik tren di atas memperlihatkan beberapa penurunan tajam. Pertama, kita lihat 5 hari dengan total penumpang paling sedikit di seluruh periode:

# %%
lowest_days = daily.nsmallest(5).to_frame("riders")
lowest_days["day"] = lowest_days.index.day_name()
lowest_days["riders"] = lowest_days["riders"].map("{:,}".format)
lowest_days

# %% [markdown]
# **Peran hari libur pada hari kerja:** Untuk mengecek penyebab turunnya penumpang di hari kerja, kita saring 10 hari Senin–Jumat tersepi lalu bandingkan dengan kalender hari libur resmi AS:

# %%
weekdays = daily[daily.index.dayofweek < 5]
lowest_weekdays = weekdays.nsmallest(10).to_frame("riders")
lowest_weekdays["day"] = lowest_weekdays.index.day_name()
lowest_weekdays["riders"] = lowest_weekdays["riders"].map("{:,}".format)
lowest_weekdays

# %% [markdown]
# > **Ringkasan Temuan — Bagian 7.5:**
# > - **Puncak hari kerja:** Membentuk dua puncak komuter pada pukul **17.00 (413,52 ribu)** dan **08.00 (381,79 ribu)**, dengan lembah tengah hari pada pukul **11.00 (158,36 ribu)**.
# > - **Pola akhir pekan:** Tanpa puncak pagi; jumlah penumpang naik perlahan hingga memuncak pukul **16.00 (197,38 ribu)**, dengan kisaran **187–197 ribu** pada pukul 14.00–17.00.
# > - **Jam dini hari:** Paling sepi pukul **02.00** pada hari kerja (**7,15 ribu**) dan pukul **03.00** pada akhir pekan (**11,06 ribu**). Pukul **00.00** akhir pekan jauh lebih ramai (**52,17 ribu**) dibanding hari kerja (**27,65 ribu**).
# > - **Hari teramai:** Setiap hari dalam seminggu muncul tepat **45 kali**, sehingga rata-ratanya setara. Selasa–Kamis paling tinggi dan hampir setara (**4,30–4,38 juta/hari**), disusul Jumat (**3,99 juta**), Senin (**3,67 juta**), Sabtu (**2,83 juta**), dan Minggu (**2,20 juta**).
# > - **Tren bulanan:** Di antara 10 bulan penuh, rata-rata harian terendah terjadi pada **Januari (3,29 juta)** dan tertinggi pada **Oktober (4,02 juta)**, dengan **Agustus (3,42 juta)** lebih rendah daripada Juli dan September.
# > - **Hari tersepi & hari libur:** Hari tersepi keseluruhan adalah Minggu, **25 Januari 2026 (850.416)**, disusul Senin, **23 Februari (861.364)**—keduanya berdampingan dengan Senin 26 Januari dan Minggu 22 Februari yang juga sepi (penyebabnya tidak tercatat di data). Tujuh dari 10 hari Senin–Jumat tersepi bertepatan dengan hari libur federal menurut [kalender OPM](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/) (1 Jan, 19 Jan, 16 Feb, 25 Mei, 3 Jul, 7 Sep, dan 12 Okt 2026), sedangkan 3 sisanya (23 Feb, 26 Jan, dan 2 Jan) bukan hari libur federal.

# %% [markdown]
# ### 7.6 *Borough* dan kompleks stasiun
#
# **Komposisi moda:** *Dataset* ini tidak hanya berisi kereta bawah tanah (*subway*). Sebelum membandingkan wilayah dan stasiun, mari periksa pembagian 428 kompleks menurut `transit_mode` beserta rincian kompleks non-*subway*:

# %%
stations["transit_mode"].value_counts()

# %%
stations.loc[stations["transit_mode"] != "subway", ["station_complex_id", "station_complex", "transit_mode", "borough"]]

# %% [markdown]
# **Distribusi menurut *borough*:** Total penumpang per *borough* dan per stasiun dihitung dari seluruh tabel `clean` (termasuk `is_dst_transition`, karena tanggal dan stasiunnya tetap benar), lalu dibagi 315 hari untuk memperoleh rata-rata harian:

# %%
boroughs = clean.groupby("borough").agg(stations=("station_complex_id", "nunique"), riders=("ridership", "sum"))
boroughs["riders_million"] = boroughs["riders"] / 1e6
boroughs["share_pct"] = boroughs["riders"] / boroughs["riders"].sum() * 100
boroughs["per_station_per_day"] = boroughs["riders"] / boroughs["stations"] / len(daily)
boroughs.drop(columns="riders").sort_values("riders_million", ascending=False)

# %%
b = boroughs.sort_values("share_pct", ascending=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8))

b["share_pct"].plot(kind="barh", ax=ax1, title="Share of total ridership by borough")
ax1.set(xlabel="share of riders (%)", ylabel="", xlim=(0, 82))
for i, (pct, m) in enumerate(zip(b["share_pct"], b["riders_million"])):
    ax1.text(pct + 1.0, i, f"{pct:.2f}% ({m:.1f}M)", va="center", fontsize=9)

b["per_station_per_day"].plot(kind="barh", ax=ax2, color="tab:orange", title="Average riders per station per day")
ax2.set(xlabel="riders / station / day", ylabel="", xlim=(0, 21500))
ax2.set_yticklabels([f"{int(s)} st." for s in b["stations"]])
for i, val in enumerate(b["per_station_per_day"]):
    ax2.text(val + 320, i, f"{val:,.0f}", va="center", fontsize=9)

plt.tight_layout()
plt.show()

# %% [markdown]
# **Kompleks stasiun tersibuk:** Grafik dan tabel 10 kompleks dengan rata-rata penumpang harian tertinggi, beserta porsi penumpang yang terkumpul di 10 dan 50 kompleks teratas:

# %%
per_station = clean.groupby(["station_complex", "borough"])["ridership"].sum() / len(daily)
per_station = per_station.sort_values(ascending=False)
top10 = per_station.head(10).droplevel("borough") / 1000
ax = top10.sort_values().plot(kind="barh", title="Top 10 station complexes, average riders per day")
ax.set_xlabel("thousand riders per day")
ax.set_ylabel("")
plt.show()

# %%
per_station.head(10).to_frame("riders_per_day")

# %%
print(f"Top 10 complexes : {per_station.head(10).sum() / per_station.sum():.1%} of all riders")
print(f"Top 50 complexes : {per_station.head(50).sum() / per_station.sum():.1%} of all riders")

# %% [markdown]
# > **Ringkasan Temuan — Bagian 7.6:**
# > - **Tiga moda dalam 428 kompleks:** Terdiri atas **424** kompleks *subway*, **2** kompleks Staten Island Railway (`St George (SIR)` dan `Tompkinsville (SIR)` sebagai satu-satunya kompleks di Staten Island), dan **2** kompleks Roosevelt Island Tramway (tercatat di Manhattan).
# > - **Dominasi Manhattan:** Dengan **123** dari 428 kompleks, Manhattan menyumbang **56,13%** total penumpang. Rata-rata satu kompleks di Manhattan dimasuki **16.754** penumpang/hari, sekitar **4,6 kali** kompleks di Bronx (**3.613**).
# > - **Wilayah lain:** Brooklyn memiliki kompleks terbanyak (**156**, porsi **22,40%**), sementara Staten Island hanya **0,17%**.
# > - **Konsentrasi stasiun hub:** **Times Sq-42 St (134.629/hari)** dan **Grand Central-42 St (103.670/hari)** jauh melampaui kompleks lain. Delapan dari 10 kompleks teratas berada di Manhattan dan dua di Queens (*34 St-Penn Station* terhitung sebagai dua kompleks terpisah: jalur A,C,E dan 1,2,3). Sepuluh kompleks teratas menyumbang **18,5%** penumpang, dan 50 kompleks teratas **45,4%**.

# %% [markdown]
# ### 7.7 Cara bayar
#
# Melihat tren bulanan pangsa OMNY dibanding MetroCard serta rincian porsi ke-12 jenis tarif (`fare_class_category`). Seluruh persentase dihitung dari jumlah penumpang (`ridership`), bukan jumlah baris.

# %%
month = clean["transit_timestamp"].dt.to_period("M")
payment = clean.groupby([month, "payment_method"])["ridership"].sum().unstack() / 1e6
payment["omny_pct"] = payment["omny"] / (payment["omny"] + payment["metrocard"]) * 100
payment.rename(columns={"omny": "omny_million", "metrocard": "metrocard_million"}).rename_axis("month")

# %%
by_fare = clean.groupby("fare_class_category")["ridership"].sum().sort_values(ascending=False)
(by_fare / by_fare.sum() * 100).to_frame("share_pct")

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8))

x = range(len(payment))
ax1.plot(x, payment["omny_pct"], marker="o", color="tab:orange", linewidth=2)
ax1.set(title="Monthly OMNY share (2026)", ylabel="OMNY share (%)", xlabel="month (*1–11 Nov 2026)", ylim=(96.8, 100.48))
ax1.set_xticks(list(x))
ax1.set_xticklabels([p.strftime("%b") + ("*" if p.month == 11 else "") for p in payment.index])
ax1.annotate(f"{payment['omny_pct'].iloc[0]:.2f}%", (0, payment["omny_pct"].iloc[0]), xytext=(0.25, 97.02), fontsize=9)
ax1.annotate(f"{payment['omny_pct'].iloc[-1]:.2f}%", (len(payment) - 1, payment["omny_pct"].iloc[-1]), xytext=(8.2, 100.09), fontsize=9, fontweight="bold")

fare_pct = by_fare / by_fare.sum() * 100
omny_fares = fare_pct[fare_pct.index.str.startswith("OMNY")].rename(lambda s: s.replace("OMNY - ", "OMNY "))
metro_total = pd.Series({"MetroCard (7 fares)": fare_pct[fare_pct.index.str.startswith("Metrocard")].sum()})
fare_summary = pd.concat([omny_fares, metro_total]).sort_values(ascending=True)
colors = ["tab:orange" if k.startswith("MetroCard") else "tab:blue" for k in fare_summary.index]
fare_summary.plot(kind="barh", ax=ax2, color=colors, title="Fare class composition (% of riders)")
ax2.set(xlabel="share of riders (%)", ylabel="", xlim=(0, 100))
for i, val in enumerate(fare_summary):
    ax2.text(val + 1.2, i, f"{val:.2f}%", va="center", fontsize=9)

plt.tight_layout()
plt.show()

# %% [markdown]
# > **Ringkasan Temuan — Bagian 7.7:**
# > - **Dominasi OMNY:** OMNY sudah menguasai **97,31%** penumpang pada Januari 2026 dan terus meningkat setiap bulan hingga **99,76%** pada November (1–11 November).
# > - **Jenis tarif:** `OMNY - Full Fare` mencakup **81,29%** seluruh penumpang, sedangkan setiap kategori tarif MetroCard masing-masing berada di bawah **1%**.

# %% [markdown]
# ### 7.8 Korelasi
#
# Menghitung matriks korelasi pada tabel `station_hour` untuk tujuh variabel numerik (`ridership`, `transfers`, `latitude`, `longitude`, `hour`, `day_of_week` dengan Senin = 0, dan `month`) dengan dua ukuran bernilai −1 sampai 1:
#
# - **Pearson:** Mengukur kekuatan hubungan linear.
# - **Spearman:** Mengukur hubungan monoton berdasarkan peringkat, sehingga lebih tahan terhadap nilai ekstrem.

# %%
variables = station_hour[["ridership", "transfers", "latitude", "longitude"]].copy()
variables["hour"] = station_hour["transit_timestamp"].dt.hour
variables["day_of_week"] = station_hour["transit_timestamp"].dt.dayofweek
variables["month"] = station_hour["transit_timestamp"].dt.month
pearson = variables.corr()
spearman = variables.corr(method="spearman")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
for ax, (name, matrix) in zip(axes, [("Pearson", pearson), ("Spearman", spearman)]):
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set(title=f"{name} correlation", xticks=range(len(matrix)), yticks=range(len(matrix)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(matrix.index)
    ax.grid(False)
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            value = round(matrix.iloc[i, j], 2) + 0  # + 0 turns -0.00 into 0.00
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > 0.6 else "black")
fig.colorbar(image, ax=axes, shrink=0.8)
plt.show()

# %%
pd.DataFrame({"pearson": pearson["ridership"], "spearman": spearman["ridership"]}).drop("ridership")

# %% [markdown]
# **Diagram pencar `ridership` vs `transfers`:** Karena pasangan ini memiliki korelasi tertinggi sekaligus selisih paling lebar antara Pearson (0,35) dan Spearman (0,73), kita plot **20.000 baris acak** (`random_state=0`) agar sebarannya terbaca jelas (angka korelasi di atas tetap dihitung dari seluruh baris):

# %%
sample = station_hour.sample(20_000, random_state=0)
sample.plot(kind="scatter", x="ridership", y="transfers", s=4, alpha=0.3,
            title="Riders and transfers per station-hour (20,000 random rows)")
plt.show()

# %% [markdown]
# > **Ringkasan Temuan — Bagian 7.8:**
# > - **Korelasi terkuat (`transfers`):** Pearson **0,35** dan Spearman **0,73**. Sebagian hubungan ini bersifat definisi karena `transfers` adalah bagian dari `ridership` (Bagian 4.1). Selisih besar antara keduanya sejalan dengan banyaknya nilai ekstrem (Bagian 7.3) yang lebih menekan Pearson daripada Spearman; diagram pencar juga menunjukkan transfer umumnya naik bersama penumpang dengan sebaran yang lebar.
# > - **Pola non-monotonik (`hour` & `day_of_week`):** `hour` hanya berkorelasi lemah (**0,14** Pearson; **0,30** Spearman) karena polanya memiliki dua puncak (pagi dan sore), bukan naik atau turun searah. Hal serupa terjadi pada `day_of_week` (**−0,07** / **−0,09**), karena rata-rata harian naik dari Senin ke Selasa–Kamis lalu turun hingga Minggu.
# > - **Variabel lain sangat lemah (|r| ≤ 0,24):** `longitude` (**−0,19** / **−0,24**), `latitude` (**0,05** / **0,13**), dan `month` (**0,01** / **0,02**).

# %% [markdown]
# ## 8. Persiapan Data untuk Pemodelan
#
# Tabel `station_hour` (yang sudah bebas dari label jam DST di Bagian 7.2) disiapkan menjadi *dataset* siap model dengan satu baris per jam-stasiun yang tercatat.
#
# **Yang disiapkan:**
# 1. **Fitur waktu:** `hour`, `day_of_week`, `is_weekend`, dan `month` diturunkan dari `transit_timestamp` karena pola penumpang sangat bergantung pada jam, hari, dan bulan (Bagian 7.5).
# 2. **Target logaritmik:** `log_ridership = ln(1 + ridership)` ditambahkan sebagai target bersebaran mendekati simetris (Bagian 7.4).
# 3. ***One-hot encoding* `borough`:** Diubah menjadi kolom biner agar bisa dibaca model numerik, dengan spasi pada `Staten Island` diganti garis bawah (`borough_Staten_Island`).
# 4. **Identitas stasiun:** `station_complex_id` disimpan sebagai tipe `category`; pilihan pengodeannya untuk 428 stasiun ditentukan pada tahap pemodelan sesuai algoritma yang dipakai.
#
# **Yang sengaja tidak dilakukan di tahap ini:**
# - **`transfers` dikeluarkan:** Karena merupakan bagian dari `ridership`, memakainya sebagai fitur akan menyebabkan kebocoran target (*data leakage*).
# - ***Outlier* dipertahankan:** Nilai besar mencerminkan stasiun sibuk yang sah (Bagian 7.3).
# - **Normalisasi skala ditunda:** Kebutuhannya bergantung pada jenis model yang akan dipilih nanti.

# %%
prepared = station_hour[["transit_timestamp", "station_complex_id", "borough", "ridership"]].copy()
prepared["station_complex_id"] = prepared["station_complex_id"].astype("category")
prepared["hour"] = prepared["transit_timestamp"].dt.hour
prepared["day_of_week"] = prepared["transit_timestamp"].dt.dayofweek
prepared["is_weekend"] = (prepared["day_of_week"] >= 5).astype("int8")
prepared["month"] = prepared["transit_timestamp"].dt.month
prepared["log_ridership"] = np.log1p(prepared["ridership"])
prepared["borough"] = prepared["borough"].str.replace(" ", "_")
prepared = pd.get_dummies(prepared, columns=["borough"], prefix="borough", dtype="int8")
prepared.head()

# %%
print(f"Rows: {len(prepared):,} | columns: {prepared.shape[1]} | missing values: {prepared.isna().sum().sum()}")
prepared.dtypes

# %% [markdown]
# Menyimpan *dataset* bersih ke berkas Parquet menggunakan `pyarrow`.
#
# > **Catatan Colab:** Berkas `mta_subway_station_hour_2026.parquet` tersimpan di disk sementara *runtime* (panel **Files**) dan akan hilang saat *runtime* berakhir. Unduh berkasnya terlebih dahulu jika hendak dipakai di luar sesi ini.

# %%
prepared.to_parquet("mta_subway_station_hour_2026.parquet", index=False)
print(f"Saved mta_subway_station_hour_2026.parquet ({len(prepared):,} rows)")

# %% [markdown]
# ## 9. Kesimpulan
#
# Menjawab kelima pertanyaan penelitian dari Bagian 1:
#
# 1. **Kelengkapan data:** Data 2026 yang diunduh (**17.586.768 baris**, 1 Januari–11 November 2026) sama persis dengan ringkasan server MTA pada seluruh **315 hari**.
# 2. **Kualitas & penanganan:** Ditemukan **294** nilai `transfers` negatif, **2** baris St George bermoda keliru, kolom `georeference` duplikat, tipe `float64` untuk hitungan, dan label jam ganda DST. Semuanya ditangani tanpa membuang baris, validasi ulang mencatat **0 pelanggaran**, dan label DST dikeluarkan dari analisis per jam.
# 3. **Sebaran & *outlier*:** Pada tingkat jam-stasiun (tanpa **47.089** jam-stasiun yang tidak memiliki baris), penumpang memiliki **Q1 = 40**, **median = 140**, **Q3 = 378**, dan *skewness* **7,67**. Sekitar **9,3%** berada di atas pagar IQR karena aktivitas normal stasiun besar pada jam sibuk sehingga dipertahankan, dan transformasi `ln(1 + x)` menurunkan *skewness* menjadi **−0,26**.
# 4. **Waktu & lokasi teramai:** Hari kerja memuncak pukul **08.00** dan **17.00**, akhir pekan pukul **16.00**; Selasa–Kamis adalah hari teramai dan **Oktober** bulan lengkap teramai. **Manhattan** menyumbang **56,13%** penumpang dengan **Times Sq-42 St** sebagai kompleks tersibuk (**134.629/hari**).
# 5. **Korelasi:** Hanya `transfers` yang berkorelasi cukup kuat dengan `ridership` (Spearman **0,73**), sedangkan pengaruh `hour` dan `day_of_week` tidak tercermin pada koefisien korelasi karena bentuknya tidak searah.
#
# | Ringkasan Akhir | Nilai |
# |---|---|
# | Data mentah terverifikasi | 17.586.768 baris × 12 kolom (315 hari, 428 kompleks) |
# | Data jam-stasiun (`station_hour`) | 3.187.735 baris (tanpa DST & jam tanpa baris) |
# | *Dataset* pemodelan (`prepared`) | **3.187.735 baris × 13 kolom**, **0** nilai kosong (`mta_subway_station_hour_2026.parquet`) |
