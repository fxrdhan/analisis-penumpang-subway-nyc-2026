# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fxrdhan/analisis-penumpang-subway-nyc-2026/blob/main/Analisis_Penumpang_Subway_NYC_2026.ipynb)
#
# # Analisis Data Penumpang *Subway* New York City per Jam, Januari–November 2026
#
# Tugas Besar UTS Mata Kuliah Data Sains dan Analisis
#
# | Nama | NIM |
# |---|---|
# | Muhammad Raffi Ibrahim | 101032300020 |
# | Zacky Yusup Hakim | 101032300183 |
# | Firdaus Arif Ramadhani | 101032300131 |
#
# *Notebook* ini terdiri atas empat tahap, yaitu pengumpulan data dari API resmi MTA beserta validasinya terhadap server, pemeriksaan dan pembersihan data (*pre-processing*), penelaahan data (*exploratory data analysis*), serta persiapan *dataset* untuk tahap pemodelan. Seluruh angka dan kesimpulan bersandar langsung pada keluaran sel di atasnya atau pada dokumentasi resmi yang ditautkan.

# %% [markdown]
# ## 1. Pendahuluan
#
# Metropolitan Transportation Authority (MTA) mengelola jaringan kereta bawah tanah (*subway*) New York City beserta Staten Island Railway dan Roosevelt Island Tramway, lalu menerbitkan perkiraan jumlah penumpang yang masuk ke setiap kompleks stasiun pada setiap jam melalui portal data terbuka Negara Bagian New York. Karena ukuran datanya sangat besar, isinya dapat direvisi setelah terbit, dan sebagian nilainya melanggar definisi kamus datanya sendiri, data perlu dikumpulkan secara terukur, diperiksa kelengkapannya terhadap server, dan dibersihkan sebelum polanya disimpulkan.
#
# ### Rumusan Masalah
#
# 1. Apakah data yang dikumpulkan lengkap dan sama dengan data di server MTA?
# 2. Masalah kualitas apa saja yang terdapat pada data dan bagaimana penanganannya?
# 3. Bagaimana sebaran jumlah penumpang, termasuk kuartil dan *outlier*-nya?
# 4. Pada jam, hari, bulan, dan stasiun mana penumpang paling banyak?
# 5. Bagaimana korelasi antarvariabel numerik pada data?
#
# ### Istilah yang Dipakai
#
# | Istilah | Penjelasan |
# |---|---|
# | Kompleks stasiun | Satu lokasi pintu masuk stasiun; kompleks besar seperti Times Sq-42 St dilayani beberapa jalur kereta sekaligus. |
# | *Borough* | Lima wilayah kota New York City, yaitu Manhattan, Brooklyn, Queens, Bronx, dan Staten Island. |
# | OMNY dan MetroCard | Dua sistem pembayaran MTA; OMNY adalah pembayaran nirsentuh (*contactless*), sedangkan MetroCard adalah kartu yang digesek. |
# | Kuartil dan IQR | Q1 (25%), Q2 atau median (50%), dan Q3 (75%) membagi data terurut menjadi empat bagian, sedangkan selisih `Q3 − Q1` disebut IQR (*interquartile range*). |
# | *Outlier* | Menurut [NIST/SEMATECH e-Handbook](https://www.itl.nist.gov/div898/handbook/prc/section1/prc16.htm), nilai di luar `Q1 − 1,5 × IQR` atau `Q3 + 1,5 × IQR` adalah *outlier* ringan, dan nilai di luar `Q1 − 3 × IQR` atau `Q3 + 3 × IQR` adalah *outlier* ekstrem. |
# | DST | *Daylight Saving Time* (jam musim panas); jam dimajukan satu jam pada bulan Maret dan dimundurkan satu jam pada bulan November. |

# %% [markdown]
# ## 2. Persiapan
#
# Pustaka yang dipakai adalah `pandas` dan `numpy` untuk mengolah data, `matplotlib` untuk visualisasi, `requests` untuk mengambil data dari API, serta `pyarrow` untuk menyimpan *dataset* hasil dalam format Parquet. Versi masing-masing pustaka dicetak agar lingkungan eksekusi tercatat.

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
# Angka desimal ditampilkan dengan pemisah ribuan dan dua angka di belakang koma, teks dalam tabel tidak dipotong, dan seluruh grafik memakai ukuran baku `10 × 4` inci dengan garis bantu di belakang elemen grafik (`axes.axisbelow = True`). Matriks korelasi pada bagian akhir memakai ukuran lebih lebar (`14 × 6`).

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
# Data diambil melalui SODA API menggunakan *query* SoQL lewat HTTP. Menurut halaman *dataset*, data diperbarui setiap pekan, dan menurut *overview* MTA, data yang sudah terbit dapat direvisi apabila ada transaksi yang terlambat masuk. Agar hasilnya tetap konsisten, *notebook* ini mengunci satu versi data melalui *header* `Last-Modified`, yang menurut [dokumentasi Socrata](https://dev.socrata.com/docs/response-codes) menunjukkan waktu pembaruan terakhir *dataset* di balik jawaban server.
#
# Periode analisis mencakup 1 Januari 2026 pukul 00.00 sampai 11 November 2026 pukul 23.00. Versi data ini sebenarnya sudah memuat data hingga 19 November 2026 (lihat Bagian 3.2), tetapi periodenya disamakan dengan analisis versi pertama (versi data 18 November 2026) agar hasil keduanya dapat dibandingkan secara langsung.

# %%
API = "https://data.ny.gov/resource/5wq4-mkjj.csv"
VERSION = "Wed, 25 Nov 2026 15:25:38 GMT"
START = pd.Timestamp("2026-01-01 00:00")
END = pd.Timestamp("2026-11-11 23:00")

# %% [markdown]
# Fungsi `soda()` mengirim satu *query* SoQL dan mengembalikan hasilnya sebagai tabel `pandas`. Setiap jawaban server diperiksa terlebih dahulu nilai `Last-Modified`-nya agar potongan data tidak tercampur antarversi. Permintaan diulang bila koneksi terputus atau jawaban berasal dari versi yang lebih lama, sedangkan bila server sudah menyajikan versi yang lebih baru, fungsi langsung berhenti (*fail fast*) sambil menampilkan versi baru tersebut. Kolom `station_complex_id` dibaca sebagai `str` karena kamus data menyebut tipenya *alphanumeric* (memuat kode berhuruf seperti `TRAM1`).
#
# Bila ingin menjalankan ulang pada versi server yang lebih baru, salin nilai versi dari pesan galat ke variabel `VERSION` lalu jalankan kembali *notebook*; periode tetap dibatasi oleh `START` dan `END`, namun angka yang dihasilkan dapat berbeda karena MTA merevisi data yang sudah terbit.

# %%
def soda(params):
    """Runs one SoQL query on the fixed data version and returns the CSV answer as a DataFrame."""
    for _ in range(30):
        try:
            response = requests.get(API, params=params, timeout=900)
            response.raise_for_status()
        except requests.RequestException:
            # Ulangi permintaan sementara bila koneksi terputus atau timeout
            time.sleep(10)
            continue
        version = response.headers.get("Last-Modified", "")
        if version == VERSION:
            # Baca kode stasiun sebagai teks karena ada ID alfanumerik (mis. TRAM1)
            return pd.read_csv(io.StringIO(response.text), dtype={"station_complex_id": str})
        if version and parsedate_to_datetime(version) > parsedate_to_datetime(VERSION):
            # Fail-fast agar potongan data tidak tercampur dengan rilis mingguan yang lebih baru
            raise RuntimeError(f"The server now serves data version {version!r}, newer than VERSION; see section 3.1")
        time.sleep(10)
    raise RuntimeError(f"The server did not answer with data version {VERSION}")


def between(start, end):
    """SoQL condition for the hours from start to end."""
    return f"transit_timestamp between '{start:%Y-%m-%dT%H:%M:%S}' and '{end:%Y-%m-%dT%H:%M:%S}'"

# %% [markdown]
# ### 3.2 Isi server pada versi data ini
#
# Sebelum mengunduh data tahun 2026, sel berikut memeriksa jam paling awal, jam paling akhir, dan jumlah total baris yang tersedia di server pada versi yang dikunci.

# %%
soda({"$select": "min(transit_timestamp) AS first_hour, max(transit_timestamp) AS last_hour, count(*) AS rows"})

# %% [markdown]
# Server kemudian diminta menghitung ringkasan harian untuk periode analisis, berupa jumlah baris serta total `ridership` dan `transfers`. Ringkasan yang dihitung langsung oleh server ini dipakai sebagai acuan validasi kelengkapan pada Bagian 5.1.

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
# Data diunduh per minggu agar ukuran tiap permintaan tetap wajar (sekitar 350 hingga 430 ribu baris per minggu). Empat minggu diunduh secara paralel menggunakan `ThreadPoolExecutor`, lalu seluruh potongannya digabungkan menjadi satu tabel `raw`.

# %%
def download_week(start):
    """All rows of the 7 days that begin at `start`."""
    # Batasi potongan terakhir tepat pada END agar tidak melewati periode analisis
    end = min(start + pd.Timedelta(days=7) - pd.Timedelta(hours=1), END)
    return soda({"$where": between(start, end), "$order": ":id", "$limit": 1_000_000})


# Unduh 45 potongan mingguan secara paralel (4 thread) agar lebih cepat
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
# Pemeriksaan nama kolom dan tipe data hasil pembacaan awal CSV pada tabel `raw`.

# %%
raw.dtypes

# %% [markdown]
# Arti setiap kolom mengacu pada kamus data resmi MTA, kecuali kolom `georeference` yang tidak tercantum di kamus data sehingga artinya dibaca dari isinya.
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
# Lima baris pertama tabel `raw` untuk melihat struktur dan contoh nilainya.

# %%
raw.head()

# %% [markdown]
# Satu baris tidak mewakili seluruh penumpang sebuah stasiun dalam satu jam, melainkan hanya satu jenis tarif. Sebagai contoh, penumpang yang masuk ke Times Sq-42 St pada 11 November 2026 pukul 08.00 tersebar ke beberapa baris berikut.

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
# Ringkasan rentang waktu, jumlah hari, jumlah kompleks stasiun, dan total `ridership` pada data hasil unduhan.

# %%
print("First hour        :", raw["transit_timestamp"].min())
print("Last hour         :", raw["transit_timestamp"].max())
print("Days              :", raw["transit_timestamp"].dt.normalize().nunique())
print("Station complexes :", raw["station_complex_id"].nunique())
print(f"Total ridership   : {raw['ridership'].sum():,.0f}")

# %% [markdown]
# Dari pemeriksaan pada Bagian 4, hasil unduhan berisi 17.586.768 baris dan 12 kolom yang mencakup 315 hari (1 Januari sampai 11 November 2026) di 428 kompleks stasiun dengan total `ridership` sebesar 1.156.440.030. Kolom `ridership` dan `transfers` masih terbaca sebagai bilangan desimal (`float64`) meskipun menyatakan jumlah orang. Pada contoh Times Sq-42 St tanggal 11 November 2026 pukul 08.00, sebanyak 10.830 penumpang tersebar dalam 7 baris menurut jenis tarifnya (10.092 di antaranya memakai `OMNY - Full Fare`). Selain itu, `ridership` menghitung setiap kali penumpang masuk (*entry*), bukan jumlah orang yang berbeda.

# %% [markdown]
# ## 5. Validasi Data dengan *Query*
#
# ### 5.1 Kelengkapan dibandingkan dengan server
#
# Data hasil unduhan diringkas per hari dengan rumus yang sama seperti *query* server pada Bagian 3.2, lalu dicocokkan hari demi hari untuk memastikan tidak ada baris yang hilang atau terpotong selama pengunduhan.

# %%
# Ringkas data unduhan per hari untuk dicocokkan terhadap agregat server MTA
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
# Setiap aturan ditulis sebagai ekspresi `DataFrame.query` yang memilih baris pelanggarnya, sehingga aturan dinyatakan terpenuhi apabila hasilnya bernilai nol. Kesembilan aturan diturunkan dari dokumentasi resmi MTA. Karena `ridership` dan `transfers` menyatakan jumlah orang, keduanya harus berupa bilangan bulat, `ridership` minimal 1, `transfers` tidak boleh negatif, dan `transfers` tidak boleh melebihi `ridership`. Setiap `transit_timestamp` harus tepat pada jam penuh (`:00:00`). Selain itu, `payment_method`, `transit_mode`, dan `borough` hanya boleh berisi nilai yang disebut dokumentasi (`Staten Island` diikutkan karena *overview* mencakup Staten Island Railway), dan awalan `fare_class_category` sebelum tanda `' - '` harus cocok dengan `payment_method`.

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
# Aturan di atas mendeteksi 294 baris dengan nilai `transfers < 0`. Sel berikut mengelompokkan baris-baris tersebut per kompleks stasiun untuk melihat nilai terendah, jumlahnya, serta rentang waktunya.

# %%
negative = raw.query("transfers < 0")
negative.groupby("station_complex").agg(
    rows=("transfers", "size"), lowest=("transfers", "min"), total=("transfers", "sum"),
    first_hour=("transit_timestamp", "min"), last_hour=("transit_timestamp", "max"))

# %% [markdown]
# Atribut tetap sebuah kompleks stasiun (nama, *borough*, moda, dan koordinat) seharusnya tunggal untuk setiap `station_complex_id`. Sel berikut menghitung jumlah kode stasiun yang memiliki lebih dari satu nilai pada tiap atribut.

# %%
station_attributes = raw.groupby("station_complex_id").agg(
    names=("station_complex", "nunique"), boroughs=("borough", "nunique"), modes=("transit_mode", "nunique"),
    latitudes=("latitude", "nunique"), longitudes=("longitude", "nunique"))
(station_attributes > 1).sum()

# %% [markdown]
# Rincian baris pada satu kode kompleks stasiun yang memiliki lebih dari satu nilai `transit_mode`.

# %%
multi_mode = station_attributes.index[station_attributes["modes"] > 1]
raw[raw["station_complex_id"].isin(multi_mode)].groupby(["station_complex", "transit_mode"]).size()

# %% [markdown]
# Pemeriksaan apakah isi kolom teks `georeference` selalu identik dengan pasangan `latitude` dan `longitude` pada seluruh lokasi unik.

# %%
places = raw[["latitude", "longitude", "georeference"]].drop_duplicates()
expected = "POINT (" + places["longitude"].astype(str) + " " + places["latitude"].astype(str) + ")"
print(f"Unique places: {len(places)} | georeference different from latitude/longitude: {(places['georeference'] != expected).sum()}")

# %% [markdown]
# Pemeriksaan kelengkapan jam kalender dengan membandingkan seluruh jam pada periode analisis terhadap jam yang tercatat di tabel `raw`.

# %%
all_hours = pd.date_range(START, END, freq="h")
missing_hours = all_hours.difference(raw["transit_timestamp"].unique())
print(f"Hours in the period: {len(all_hours):,} | hours without rows: {len(missing_hours)}")
print(missing_hours.tolist())

# %% [markdown]
# Pada Minggu, 1 November 2026, jam di New York dimundurkan dari pukul 02.00 ke 01.00 sehingga pukul 01.00–01.59 terjadi dua kali. Sel berikut membandingkan total penumpang pada label `2026-11-01 01:00` dengan jam yang sama sepekan sebelum dan sesudahnya.

# %%
for hour in ["2026-10-25 01:00", "2026-11-01 01:00", "2026-11-08 01:00"]:
    print(f"{hour}: {raw.loc[raw['transit_timestamp'] == hour, 'ridership'].sum():,.0f} riders")

# %% [markdown]
# Validasi pada Bagian 5 memperlihatkan bahwa ringkasan harian data unduhan identik dengan server MTA pada seluruh 315 dari 315 hari, baik pada jumlah baris maupun total `ridership` dan `transfers`. Dari sembilan aturan kualitas, hanya satu yang dilanggar, yaitu 294 baris dengan `transfers < 0` yang seluruhnya berasal dari empat kompleks (Beach 67 St, 14 St/6 Av, Metropolitan Av/Lorimer St, dan Woodhaven Blvd) antara 17 Mei sampai 31 Oktober 2026 dengan nilai terendah −30 dan total −366.
#
# Pada pemeriksaan atribut stasiun, nama, *borough*, dan koordinat selalu tunggal per kode stasiun; satu-satunya ketidakkonsistenan terdapat pada St George (SIR) yang mencatat 2 baris `subway` dibanding 44.573 baris `staten_island_railway`. Ke-428 pasangan unik `latitude` dan `longitude` cocok seluruhnya dengan `georeference`, sehingga kolom teks tersebut hanya mengulang informasi koordinat. Dari 7.560 jam kalender, hanya 8 Maret 2026 pukul 02.00 yang tidak memiliki baris karena menurut [aturan DST Amerika Serikat](https://www.nist.gov/pml/time-and-frequency-division/popular-links/daylight-saving-time-dst), jam dimajukan langsung dari 02.00 ke 03.00. Sebaliknya, pada 1 November 2026 pukul 01.00 hanya tersedia satu label berisi 134.690 penumpang (jauh di atas 29.625 sepekan sebelumnya dan 28.616 sepekan sesudahnya) tanpa keterangan bagaimana kedua jam itu digabungkan.

# %% [markdown]
# ## 6. *Pre-processing*
#
# ### 6.1 Nilai kosong dan baris ganda
#
# Pemeriksaan nilai kosong (`NaN`) pada seluruh 12 kolom tabel `raw`.

# %%
raw.isna().sum()

# %% [markdown]
# Menurut deskripsi *dataset*, setiap baris mewakili satu kombinasi unik jam, kompleks stasiun, cara bayar, dan jenis tarif (`KEY`). Sel berikut memeriksa apakah terdapat kunci yang berulang maupun baris yang identik di seluruh kolom.

# %%
KEY = ["transit_timestamp", "station_complex_id", "payment_method", "fare_class_category"]
print("Rows with a repeated key :", raw.duplicated(subset=KEY).sum())
print("Fully identical rows     :", raw.duplicated().sum())

# %% [markdown]
# Data tidak mengandung nilai kosong maupun baris ganda sehingga tidak ada baris yang perlu dihapus. Penanganan difokuskan pada lima temuan validasi dari Bagian 5 sebagai berikut.
#
# | Temuan | Kolom | Penanganan | Alasan |
# |---|---|---|---|
# | 294 nilai negatif | `transfers` | Diubah menjadi 0 (`clip(lower=0)`) | Menurut kamus data, `transfers` adalah jumlah orang sehingga tidak mungkin negatif; 0 adalah nilai sah terkecil dan `ridership` pada baris yang sama tetap dipertahankan |
# | 2 baris St George bermoda `subway` | `transit_mode` | Diganti moda terbanyak kompleks itu, `staten_island_railway` | Nama kompleksnya `St George (SIR)` dan 44.573 baris lainnya tercatat sebagai Staten Island Railway |
# | Hitungan bertipe desimal | `ridership`, `transfers` | Diubah ke bilangan bulat `int32` | Tidak ada nilai pecahan (aturan `non-integer counts` bernilai 0) |
# | Koordinat tersimpan dua kali | `georeference` | Kolom dihapus | Isinya selalu sama dengan `latitude` dan `longitude` |
# | Label jam DST | `transit_timestamp` | Ditandai kolom baru `is_dst_transition` dan tidak diikutkan pada analisis per jam | Penumpangnya tercatat, tetapi jam masuk yang sebenarnya tidak dapat dipastikan dari label |

# %% [markdown]
# ### 6.2 Membersihkan data
#
# `DST_HOURS` memuat kedua jam peralihan DST (8 Maret 02.00 tidak memiliki baris sehingga yang tertandai hanya 1 November 01.00). Moda tiap kompleks stasiun diseragamkan ke moda yang paling sering muncul (*mode*) pada kompleks tersebut.

# %%
DST_HOURS = [pd.Timestamp("2026-03-08 02:00"), pd.Timestamp("2026-11-01 01:00")]
# Tentukan moda terbanyak per kompleks untuk memperbaiki anomali 2 baris St George (SIR)
station_mode = raw.groupby("station_complex_id")["transit_mode"].agg(lambda modes: modes.mode()[0])

clean = raw.drop(columns="georeference")  # redundan dengan latitude & longitude
clean["transit_mode"] = clean["station_complex_id"].map(station_mode)
clean["transfers"] = clean["transfers"].clip(lower=0)  # ubah 294 transfer negatif ke batas sah 0
clean[["ridership", "transfers"]] = clean[["ridership", "transfers"]].astype("int32")
clean["is_dst_transition"] = clean["transit_timestamp"].isin(DST_HOURS)  # tandai jam ganda DST
print(f"Rows flagged is_dst_transition: {clean['is_dst_transition'].sum():,}")

# %% [markdown]
# ### 6.3 Validasi ulang
#
# Kesembilan aturan kualitas dijalankan kembali pada tabel `clean` untuk memastikan seluruh pelanggaran telah tertangani.

# %%
violations_after = pd.Series({name: len(clean.query(rule)) for name, rule in RULES.items()}, name="rows")
pd.DataFrame({"before": violations, "after": violations_after})

# %% [markdown]
# Pemeriksaan ulang atribut stasiun untuk memastikan tidak ada lagi `station_complex_id` yang memiliki lebih dari satu nama, *borough*, moda, atau koordinat.

# %%
attributes_after = clean.groupby("station_complex_id")[
    ["station_complex", "borough", "transit_mode", "latitude", "longitude"]].nunique()
(attributes_after > 1).sum()

# %% [markdown]
# Perbandingan jumlah baris, total `ridership`, dan total `transfers` sebelum dan sesudah pembersihan untuk memverifikasi bahwa hanya nilai transfer negatif yang berubah.

# %%
summary = pd.DataFrame({
    "before": [len(raw), raw["ridership"].sum(), raw["transfers"].sum()],
    "after": [len(clean), clean["ridership"].sum(), clean["transfers"].sum()],
}, index=["rows", "total ridership", "total transfers"]).astype("int64")
summary["difference"] = summary["after"] - summary["before"]
summary

# %% [markdown]
# Struktur akhir tabel `clean`, meliputi daftar kolom, tipe data, dan penggunaan memori.

# %%
clean.info()

# %% [markdown]
# Setelah pembersihan, kesembilan aturan mencatat 0 pelanggaran dan setiap kode stasiun hanya memiliki satu moda. Jumlah baris tetap 17.586.768 dan total `ridership` tetap 1.156.440.030, sedangkan total `transfers` bertambah 366 sesuai nilai mutlak 294 transfer negatif yang diubah menjadi 0. Sebanyak 1.826 baris berlabel 1 November 2026 pukul 01.00 ditandai `is_dst_transition = True`. Tabel `clean` kini terdiri atas 12 kolom dengan `ridership` dan `transfers` bertipe `int32`.

# %% [markdown]
# ## 7. Penelaahan Data (*Exploratory Data Analysis*)
#
# ### 7.1 Statistik deskriptif per baris
#
# Pada tingkat baris mentah per jenis tarif, sebagian besar angka bernilai kecil karena penumpang dalam satu jam-stasiun terpecah ke beberapa tarif. Fungsi `describe_counts()` menambahkan IQR, modus, dan *skewness* pada keluaran `describe()`, dengan *skewness* positif menandakan ekor sebaran yang memanjang ke arah nilai besar.

# %%
def describe_counts(frame):
    """describe() with Q1-Q3 labels, IQR, mode, and skewness."""
    stats = frame.describe().T.rename(columns={"25%": "Q1", "50%": "Q2 (median)", "75%": "Q3"})
    stats["count"] = stats["count"].astype("int64")
    # Tambahkan ukuran sebaran non-parametrik (IQR, modus) dan kemiringan (skewness)
    stats["IQR"] = stats["Q3"] - stats["Q1"]
    stats["mode"] = frame.mode().iloc[0]
    stats["skewness"] = frame.skew()
    return stats


describe_counts(clean[["ridership", "transfers"]])

# %% [markdown]
# ### 7.2 Penumpang per stasiun per jam
#
# Seluruh baris pada jam dan kompleks stasiun yang sama dijumlahkan menjadi tabel `station_hour`, sehingga satu baris mencerminkan total penumpang yang masuk ke satu kompleks dalam satu jam. Baris bertanda `is_dst_transition` tidak diikutkan agar jam ganda 1 November pukul 01.00 tidak mendistorsi sebaran per jam.

# %%
stations = clean.drop_duplicates("station_complex_id")[
    ["station_complex_id", "station_complex", "transit_mode", "borough", "latitude", "longitude"]]
station_hour = (clean[~clean["is_dst_transition"]]
                .groupby(["transit_timestamp", "station_complex_id"], as_index=False)[["ridership", "transfers"]].sum())
station_hour = station_hour.merge(stations, on="station_complex_id")
print(f"{len(station_hour):,} station-hours from {len(stations)} station complexes")

# %% [markdown]
# Karena data MTA tidak pernah mencatat baris bernilai nol penumpang, tidak semua kombinasi jam dan kompleks stasiun hadir di `station_hour`. Sel berikut menghitung jumlah kombinasi jam-stasiun yang tidak memiliki baris.

# %%
hours_in_table = station_hour["transit_timestamp"].nunique()
possible = hours_in_table * len(stations)
absent = possible - len(station_hour)
print(f"{hours_in_table:,} hours x {len(stations)} station complexes = {possible:,} possible station-hours")
print(f"Station-hours without any row: {absent:,} ({absent / possible:.2%})")

# %% [markdown]
# Statistik deskriptif `ridership` dan `transfers` setelah diagregasi ke tingkat jam-stasiun.

# %%
describe_counts(station_hour[["ridership", "transfers"]])

# %% [markdown]
# Pada tingkat baris per tarif, `ridership` memiliki Q1 sebesar 2, median 7, Q3 sebesar 27, modus 1, dan rata-rata 65,76, sementara median `transfers` bernilai 0 sehingga sedikitnya separuh baris tidak memuat transfer. Setelah digabung ke tingkat jam-stasiun (tanpa label jam DST), diperoleh 3.187.735 baris dengan Q1 sebesar 40, median 140, Q3 sebesar 378 (IQR 338), dan nilai maksimum 25.147 penumpang.
#
# Dari 3.234.824 kombinasi yang mungkin (`7.558 jam × 428 kompleks`), sebanyak 47.089 jam-stasiun (1,46%) tidak memiliki baris sama sekali. Karena dokumentasi tidak menjelaskan apakah itu berarti nol penumpang atau stasiun tidak beroperasi, statistik pada tingkat ini hanya mencakup jam-stasiun yang tercatat. Nilai *skewness* positif yang tinggi pada kedua tingkat (17,79 per baris dan 7,67 per jam-stasiun) menunjukkan sebaran yang sangat condong ke kanan.

# %% [markdown]
# ### 7.3 Analisis *outlier* dengan IQR
#
# Mengacu pada batas (*fence*) NIST dari Bagian 1, dua sel berikut menghitung batas kuartil `station_hour["ridership"]` dan mengelompokkan setiap jam-stasiun ke dalam kategori `none`, `mild`, atau `extreme`.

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
# Perbandingan *box plot* pada skala asli dan skala logaritma natural `ln(1 + x)` (`np.log1p`), yaitu transformasi yang juga dipakai pada Bagian 7.4 dan Bagian 8. Titik di luar garis *whisker* merupakan nilai di luar `Q1 − 1,5 × IQR` atau `Q3 + 1,5 × IQR` yang dihitung pada skala masing-masing panel.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.boxplot(station_hour["ridership"], flierprops={"markersize": 2, "alpha": 0.3})
ax1.set(title="Riders per station-hour", ylabel="riders", xticks=[])
ax2.boxplot(np.log1p(station_hour["ridership"]), flierprops={"markersize": 2, "alpha": 0.3})
ax2.set(title="log(1 + riders) per station-hour", ylabel="log(1 + riders)", xticks=[])
plt.tight_layout()
plt.show()

# %% [markdown]
# Sepuluh kompleks stasiun dengan jumlah jam *outlier* ekstrem terbanyak. Kolom `share_of_station_hours_pct` menyatakan persentase jam tercatat pada kompleks tersebut yang masuk kategori *outlier* ekstrem.

# %%
extreme = station_hour[station_hour["outlier"] == "extreme"]
top_extreme = extreme["station_complex"].value_counts().head(10).to_frame("extreme_station_hours")
hours_per_station = station_hour["station_complex"].value_counts()
top_extreme["share_of_station_hours_pct"] = top_extreme["extreme_station_hours"] / hours_per_station[top_extreme.index] * 100
print(f"Extreme outliers: {len(extreme):,} station-hours at {extreme['station_complex_id'].nunique()} station complexes")
print(f"Share held by the 10 complexes below: {top_extreme['extreme_station_hours'].sum() / len(extreme):.1%}")
top_extreme

# %% [markdown]
# Lima observasi jam-stasiun dengan jumlah penumpang tertinggi pada tabel `station_hour` untuk memastikan nilai puncak tersebut bukan kesalahan pencatatan.

# %%
station_hour.nlargest(5, "ridership")[["transit_timestamp", "station_complex", "ridership", "transfers"]]

# %% [markdown]
# Sebaran jumlah *outlier* ekstrem menurut jam dalam sehari (jam bernilai nol tetap ditampilkan), diikuti enam jam dengan porsi terbesar.

# %%
extreme_hours = extreme["transit_timestamp"].dt.hour.value_counts().reindex(range(24), fill_value=0)
extreme_hours.plot(kind="bar", rot=0, title="Extreme outliers by hour of day", xlabel="hour of day",
                   ylabel="station-hours")
plt.show()

# %%
(extreme_hours.sort_values(ascending=False) / len(extreme) * 100).head(6).rename_axis("hour").to_frame("share_pct")

# %% [markdown]
# Kedua batas bawah IQR bernilai negatif sehingga seluruh *outlier* hanya berada di sisi atas, terdiri atas 137.787 jam-stasiun (4,32%) kategori ringan (di atas 885) dan 159.667 jam-stasiun (5,01%) kategori ekstrem (di atas 1.392). Sebanyak 159.667 jam-stasiun ekstrem tersebut tersebar di 169 kompleks, dengan 31,2% di antaranya berasal dari sepuluh kompleks teratas. Di Times Sq-42 St, sebanyak 81,56% dari seluruh jamnya masuk kategori ekstrem, yang menunjukkan bahwa batas IQR global terutama menandai ukuran stasiun hub besar dan bukan semata anomali sesaat.
#
# Menurut jam, *outlier* ekstrem paling sering muncul pada pukul 17.00 (11,87%), 16.00 (10,74%), dan 08.00 (10,36%). Kelima jam-stasiun terbesar seluruhnya tercatat di Grand Central-42 St pukul 17.00, dengan puncak 25.147 penumpang pada 15 Juli 2026. Pada *box plot* skala `ln(1 + x)`, titik di luar *whisker* juga hanya muncul di sisi atas. Karena seluruh angka tersebut sah dan mencerminkan jam sibuk pada stasiun besar, nilai *outlier* dipertahankan sebagai data asli dan kemiringannya ditangani melalui transformasi logaritma pada Bagian 8.

# %% [markdown]
# ### 7.4 Bentuk sebaran
#
# Perbandingan histogram penumpang per jam-stasiun pada skala asli dan setelah transformasi logaritma natural `ln(1 + x)`, diikuti perbandingan nilai *skewness* keduanya.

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
# Pada skala asli, sebagian besar observasi jam-stasiun menumpuk di sisi kiri dengan ekor panjang ke kanan (*skewness* 7,67). Setelah transformasi `ln(1 + x)`, nilai *skewness* turun menjadi −0,26 dan bentuk histogramnya menjadi hampir simetris.

# %% [markdown]
# ### 7.5 Pola waktu
#
# Profil penumpang per jam dihitung dari total penumpang seluruh stasiun pada setiap jam, tanpa label jam ganda DST 1 November pukul 01.00. Hari kerja mencakup Senin hingga Jumat (termasuk hari libur pada hari tersebut), sedangkan akhir pekan mencakup Sabtu dan Minggu.

# %%
# Kecualikan jam ganda DST agar profil per jam tidak terdistorsi pada pukul 01.00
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
# Pola antarhari dalam seminggu dihitung dari total penumpang harian seluruh tabel `clean` (termasuk baris `is_dst_transition`, karena tanggalnya tetap benar), lalu dirata-ratakan menurut nama hari.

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
# Rata-rata penumpang harian per bulan sepanjang 2026. Grafik batang hanya menampilkan sepuluh bulan penuh (Januari–Oktober) karena November baru mencakup 11 hari.

# %%
monthly = daily.groupby(daily.index.to_period("M")).agg(days="count", average_riders="mean").rename_axis("month")
monthly

# %%
full_months = monthly[monthly["days"] == monthly.index.days_in_month]
(full_months["average_riders"] / 1e6).plot(kind="bar", rot=0, title="Average riders per day, full months of 2026",
                                           xlabel="", ylabel="million riders")
plt.show()

# %% [markdown]
# Deret waktu total penumpang harian sepanjang 2026 bersama rata-rata bergerak 7 hari (*7-day rolling average*) untuk mengamati siklus mingguan dan titik-titik penurunan tajam.

# %%
ax = (daily / 1e6).plot(alpha=0.4, label="daily total", title="Riders per day, all stations", ylabel="million riders")
(daily.rolling(7, center=True).mean() / 1e6).plot(ax=ax, label="7-day average", xlabel="")
ax.legend()
plt.show()

# %% [markdown]
# Lima hari dengan total penumpang paling sedikit sepanjang periode analisis.

# %%
lowest_days = daily.nsmallest(5).to_frame("riders")
lowest_days["day"] = lowest_days.index.day_name()
lowest_days["riders"] = lowest_days["riders"].map("{:,}".format)
lowest_days

# %% [markdown]
# Sepuluh hari Senin–Jumat tersepi disaring dan dicocokkan dengan kalender hari libur federal Amerika Serikat dari Office of Personnel Management (OPM).

# %%
weekdays = daily[daily.index.dayofweek < 5]
lowest_weekdays = weekdays.nsmallest(10).to_frame("riders")
lowest_weekdays["day"] = lowest_weekdays.index.day_name()
lowest_weekdays["riders"] = lowest_weekdays["riders"].map("{:,}".format)
lowest_weekdays

# %% [markdown]
# Pada hari kerja, jumlah penumpang membentuk dua puncak komuter, yaitu pukul 17.00 (413,52 ribu) dan pukul 08.00 (381,79 ribu), dengan lembah tengah hari pukul 11.00 (158,36 ribu). Akhir pekan tidak memiliki puncak pagi; volume naik perlahan hingga mencapai puncak pukul 16.00 (197,38 ribu) dengan kisaran 187–197 ribu pada pukul 14.00–17.00. Jam paling sepi terjadi pukul 02.00 pada hari kerja (7,15 ribu) dan pukul 03.00 pada akhir pekan (11,06 ribu), sedangkan pukul 00.00 akhir pekan lebih ramai (52,17 ribu) daripada hari kerja (27,65 ribu).
#
# Setiap hari dalam seminggu muncul tepat 45 kali sepanjang 315 hari. Selasa, Rabu, dan Kamis mencatat rata-rata tertinggi dan hampir setara (4,30 sampai 4,38 juta per hari), disusul Jumat (3,99 juta), Senin (3,67 juta), Sabtu (2,83 juta), dan Minggu (2,20 juta). Di antara sepuluh bulan penuh, rata-rata harian terendah terjadi pada Januari (3,29 juta) dan tertinggi pada Oktober (4,02 juta), dengan penurunan pada Agustus (3,42 juta) dibanding Juli dan September.
#
# Hari tersepi keseluruhan tercatat pada Minggu, 25 Januari 2026 (850.416 penumpang), disusul Senin, 23 Februari 2026 (861.364 penumpang), berdampingan dengan 26 Januari dan 22 Februari yang juga sepi; penyebab rendahnya volume pada tanggal-tanggal tersebut tidak tercatat di dalam data. Tujuh dari sepuluh hari Senin–Jumat tersepi bertepatan dengan hari libur federal menurut [kalender OPM](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/) (1 Jan, 19 Jan, 16 Feb, 25 Mei, 3 Jul, 7 Sep, dan 12 Okt 2026), sedangkan tiga sisanya (23 Feb, 26 Jan, dan 2 Jan) bukan hari libur federal.

# %% [markdown]
# ### 7.6 *Borough* dan kompleks stasiun
#
# Karena *dataset* ini tidak hanya memuat kereta bawah tanah (*subway*), sel berikut memeriksa pembagian 428 kompleks menurut `transit_mode` beserta daftar kompleks non-*subway*.

# %%
stations["transit_mode"].value_counts()

# %%
stations.loc[stations["transit_mode"] != "subway", ["station_complex_id", "station_complex", "transit_mode", "borough"]]

# %% [markdown]
# Distribusi total penumpang dan rata-rata harian per stasiun menurut *borough*, dihitung dari seluruh tabel `clean` (termasuk `is_dst_transition` karena tanggal dan stasiunnya tetap benar) lalu dibagi 315 hari, diikuti visualisasi perbandingannya.

# %%
boroughs = clean.groupby("borough").agg(stations=("station_complex_id", "nunique"), riders=("ridership", "sum"))
boroughs["riders_million"] = boroughs["riders"] / 1e6
boroughs["share_pct"] = boroughs["riders"] / boroughs["riders"].sum() * 100
boroughs["per_station_per_day"] = boroughs["riders"] / boroughs["stations"] / len(daily)
boroughs.drop(columns="riders").sort_values("riders_million", ascending=False)

# %%
b = boroughs.sort_values("share_pct", ascending=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8))

# Panel kiri: porsi total penumpang per borough
b["share_pct"].plot(kind="barh", ax=ax1, title="Share of total ridership by borough")
ax1.set(xlabel="share of riders (%)", ylabel="", xlim=(0, 82))
for i, (pct, m) in enumerate(zip(b["share_pct"], b["riders_million"])):
    ax1.text(pct + 1.0, i, f"{pct:.2f}% ({m:.1f}M)", va="center", fontsize=9)

# Panel kanan: rata-rata penumpang per stasiun per hari
b["per_station_per_day"].plot(kind="barh", ax=ax2, color="tab:orange", title="Average riders per station per day")
ax2.set(xlabel="riders / station / day", ylabel="", xlim=(0, 21500))
ax2.set_yticklabels([f"{int(s)} st." for s in b["stations"]])
for i, val in enumerate(b["per_station_per_day"]):
    ax2.text(val + 320, i, f"{val:,.0f}", va="center", fontsize=9)

plt.tight_layout()
plt.show()

# %% [markdown]
# Sepuluh kompleks stasiun dengan rata-rata penumpang harian tertinggi, beserta porsi penumpang yang terkumpul pada 10 dan 50 kompleks teratas.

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
# Ke-428 kompleks terdiri atas 424 kompleks *subway*, 2 kompleks Staten Island Railway (`St George (SIR)` dan `Tompkinsville (SIR)` sebagai satu-satunya kompleks di Staten Island), dan 2 kompleks Roosevelt Island Tramway (tercatat di Manhattan). Penumpang sangat terpusat di Manhattan: dengan 123 kompleks, wilayah ini menyumbang 56,13% seluruh penumpang, dengan rata-rata 16.754 penumpang per stasiun per hari atau sekitar 4,6 kali kepadatan Bronx (3.613). Brooklyn memiliki kompleks terbanyak (156 kompleks, porsi 22,40%), Queens mencatat kepadatan per stasiun lebih tinggi daripada Brooklyn (6.790 dibanding 5.270), dan Staten Island menyumbang 0,17%.
#
# Pada tingkat kompleks, Times Sq-42 St (134.629 penumpang per hari) dan Grand Central-42 St (103.670) jauh melampaui stasiun lainnya. Delapan dari sepuluh kompleks teratas berada di Manhattan dan dua berada di Queens, dengan *34 St-Penn Station* terhitung sebagai dua kompleks terpisah (jalur A,C,E dan 1,2,3). Sepuluh kompleks teratas menyerap 18,5% seluruh penumpang, sedangkan 50 kompleks teratas menyerap 45,4%.

# %% [markdown]
# ### 7.7 Cara bayar
#
# Tren bulanan pangsa OMNY dibanding MetroCard serta rincian porsi kedua belas jenis tarif (`fare_class_category`), diikuti visualisasinya. Seluruh persentase dihitung dari jumlah penumpang (`ridership`), bukan jumlah baris.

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

# Panel kiri: tren pangsa OMNY per bulan (November mencakup 1–11 Nov 2026)
x = range(len(payment))
ax1.plot(x, payment["omny_pct"], marker="o", color="tab:orange", linewidth=2)
ax1.set(title="Monthly OMNY share (2026)", ylabel="OMNY share (%)", xlabel="month (*1–11 Nov 2026)", ylim=(96.8, 100.48))
ax1.set_xticks(list(x))
ax1.set_xticklabels([p.strftime("%b") + ("*" if p.month == 11 else "") for p in payment.index])
ax1.annotate(f"{payment['omny_pct'].iloc[0]:.2f}%", (0, payment["omny_pct"].iloc[0]), xytext=(0.25, 97.02), fontsize=9)
ax1.annotate(f"{payment['omny_pct'].iloc[-1]:.2f}%", (len(payment) - 1, payment["omny_pct"].iloc[-1]), xytext=(8.2, 100.09), fontsize=9, fontweight="bold")

# Panel kanan: komposisi jenis tarif OMNY vs gabungan 7 tarif MetroCard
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
# OMNY sudah mendominasi sejak awal tahun, dengan pangsa 97,31% pada Januari 2026 yang terus meningkat setiap bulan hingga mencapai 99,76% pada November (periode 1–11 November). Menurut jenis tarif, `OMNY - Full Fare` mencakup 81,29% seluruh penumpang, sedangkan masing-masing dari tujuh kategori tarif MetroCard berada di bawah 1% (gabungannya 1,10%).

# %% [markdown]
# ### 7.8 Korelasi
#
# Matriks korelasi dihitung pada tabel `station_hour` untuk tujuh variabel numerik (`ridership`, `transfers`, `latitude`, `longitude`, `hour`, `day_of_week` dengan Senin = 0, dan `month`). Koefisien Pearson mengukur hubungan linear, sedangkan koefisien Spearman mengukur hubungan monoton berdasarkan peringkat sehingga lebih tahan terhadap nilai ekstrem.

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
# Diagram pencar `ridership` dan `transfers` digambar menggunakan 20.000 baris acak (`random_state=0`) agar sebarannya terbaca jelas; koefisien korelasi pada matriks di atas tetap dihitung dari seluruh baris.

# %%
sample = station_hour.sample(20_000, random_state=0)
sample.plot(kind="scatter", x="ridership", y="transfers", s=4, alpha=0.3,
            title="Riders and transfers per station-hour (20,000 random rows)")
plt.show()

# %% [markdown]
# Korelasi terkuat dengan `ridership` adalah `transfers`, sebesar 0,35 menurut Pearson dan 0,73 menurut Spearman. Sebagian hubungan ini bersifat definisi karena `transfers` merupakan bagian dari `ridership` (Bagian 4.1). Selisih besar antara Pearson dan Spearman sejalan dengan banyaknya nilai ekstrem (Bagian 7.3) yang lebih menekan Pearson, dan diagram pencar memperlihatkan jumlah transfer umumnya naik bersama penumpang dengan sebaran yang lebar.
#
# Sebaliknya, `hour` hanya berkorelasi lemah (0,14 Pearson dan 0,30 Spearman) karena kurva jam memiliki dua puncak sehingga tidak naik atau turun searah. Hal serupa berlaku pada `day_of_week` (−0,07 dan −0,09) karena rata-rata harian naik dari Senin ke Selasa–Kamis lalu turun hingga Minggu. Variabel lainnya berkorelasi sangat lemah terhadap `ridership` (`|r| ≤ 0,24`), yaitu `longitude` (−0,19 / −0,24), `latitude` (0,05 / 0,13), dan `month` (0,01 / 0,02).

# %% [markdown]
# ## 8. Persiapan Data untuk Pemodelan
#
# Tabel `station_hour` (yang sudah bebas dari label jam DST pada Bagian 7.2) disiapkan menjadi *dataset* pemodelan berisi satu baris per jam-stasiun yang tercatat.
#
# Fitur waktu (`hour`, `day_of_week`, `is_weekend`, dan `month`) diturunkan dari `transit_timestamp` karena Bagian 7.5 menunjukkan pola penumpang sangat bergantung pada jam, hari, dan bulan. Kolom target `log_ridership = ln(1 + ridership)` ditambahkan agar sebarannya hampir simetris (Bagian 7.4). Kolom `borough` diubah menjadi kolom biner melalui *one-hot encoding* agar dapat dibaca model numerik, dengan spasi pada `Staten Island` diganti garis bawah (`borough_Staten_Island`), sedangkan `station_complex_id` disimpan sebagai tipe `category` sehingga cara pengodean ke-428 stasiun dapat ditentukan sesuai algoritma pemodelan nanti.
#
# Kolom `transfers` sengaja tidak diikutkan karena merupakan bagian dari `ridership`; memakainya sebagai fitur akan menyebabkan kebocoran target (*data leakage*). Nilai *outlier* tetap dipertahankan karena mencerminkan aktivitas stasiun sibuk yang sah (Bagian 7.3), dan normalisasi skala ditunda karena kebutuhannya bergantung pada jenis model yang dipilih.

# %%
# Pilih kolom inti tanpa transfers untuk mencegah data leakage terhadap target
prepared = station_hour[["transit_timestamp", "station_complex_id", "borough", "ridership"]].copy()

# Bentuk fitur waktu, tipe kategori stasiun, dan target logaritmik ln(1 + x)
prepared["station_complex_id"] = prepared["station_complex_id"].astype("category")
prepared["hour"] = prepared["transit_timestamp"].dt.hour
prepared["day_of_week"] = prepared["transit_timestamp"].dt.dayofweek
prepared["is_weekend"] = (prepared["day_of_week"] >= 5).astype("int8")
prepared["month"] = prepared["transit_timestamp"].dt.month
prepared["log_ridership"] = np.log1p(prepared["ridership"])

# One-hot encoding borough (ganti spasi pada Staten Island dengan garis bawah)
prepared["borough"] = prepared["borough"].str.replace(" ", "_")
prepared = pd.get_dummies(prepared, columns=["borough"], prefix="borough", dtype="int8")
prepared.head()

# %%
print(f"Rows: {len(prepared):,} | columns: {prepared.shape[1]} | missing values: {prepared.isna().sum().sum()}")
prepared.dtypes

# %% [markdown]
# *Dataset* hasil persiapan disimpan ke berkas Parquet menggunakan `pyarrow`. Di Google Colab, berkas `mta_subway_station_hour_2026.parquet` berada di folder kerja sementara *runtime* (panel **Files**) dan akan hilang saat sesi berakhir, sehingga perlu diunduh terlebih dahulu jika akan dipakai di luar sesi ini.

# %%
prepared.to_parquet("mta_subway_station_hour_2026.parquet", index=False)
print(f"Saved mta_subway_station_hour_2026.parquet ({len(prepared):,} rows)")

# %% [markdown]
# ## 9. Kesimpulan
#
# Berdasarkan seluruh tahapan di atas, kelima rumusan masalah dari Bagian 1 dapat dijawab sebagai berikut.
#
# 1. Data 2026 yang diunduh (17.586.768 baris, periode 1 Januari–11 November 2026) terbukti lengkap dan identik dengan ringkasan server MTA pada seluruh 315 hari, dengan penguncian versi melalui *header* `Last-Modified`.
# 2. Masalah kualitas yang ditemukan meliputi 294 nilai `transfers` negatif, 2 baris St George bermoda keliru, kolom `georeference` yang duplikat, tipe `float64` untuk hitungan orang, dan label jam ganda DST. Seluruhnya ditangani tanpa membuang baris, validasi ulang mencatat 0 pelanggaran, dan label jam DST dikecualikan dari analisis per jam.
# 3. Pada tingkat jam-stasiun (tanpa 47.089 jam-stasiun yang tidak memiliki baris), jumlah penumpang memiliki Q1 sebesar 40, median 140, Q3 sebesar 378, dan *skewness* 7,67. Sekitar 9,3% observasi berada di atas batas IQR karena aktivitas normal stasiun besar pada jam sibuk sehingga tetap dipertahankan, sementara transformasi `ln(1 + x)` menurunkan *skewness* menjadi −0,26.
# 4. Penumpang paling banyak masuk pukul 08.00 dan 17.00 pada hari kerja serta pukul 16.00 pada akhir pekan; Selasa–Kamis adalah hari teramai dan Oktober merupakan bulan lengkap teramai. Manhattan menyumbang 56,13% seluruh penumpang dengan Times Sq-42 St sebagai kompleks tersibuk (134.629 penumpang per hari).
# 5. Di antara variabel numerik, hanya `transfers` yang berkorelasi cukup kuat dengan `ridership` (Spearman 0,73), sedangkan pengaruh `hour` dan `day_of_week` tidak tercermin pada koefisien korelasi karena polanya tidak searah.
#
# | Ringkasan Akhir | Nilai |
# |---|---|
# | Data mentah terverifikasi | 17.586.768 baris × 12 kolom (315 hari, 428 kompleks) |
# | Data jam-stasiun (`station_hour`) | 3.187.735 baris (tanpa DST dan jam tanpa baris) |
# | *Dataset* pemodelan (`prepared`) | 3.187.735 baris × 13 kolom, 0 nilai kosong (`mta_subway_station_hour_2026.parquet`) |
