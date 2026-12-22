# Analisis Data Penumpang *Subway* New York City per Jam, Januari–November 2026

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fxrdhan/analisis-penumpang-subway-nyc-2026/blob/main/Analisis_Penumpang_Subway_NYC_2026.ipynb)

Tugas Besar UTS mata kuliah **Data Sains dan Analisis**: pengumpulan data, *pre-processing*, penelaahan data
(*exploratory data analysis*), dan persiapan data untuk pemodelan dengan *dataset* MTA Subway Hourly Ridership.

| Nama | NIM |
|---|---|
| Muhammad Raffi Ibrahim | 101032300020 |
| Zacky Yusup Hakim | 101032300183 |
| Firdaus Arif Ramadhani | 101032300131 |

## Isi folder

| Berkas | Isi |
|---|---|
| `Analisis_Penumpang_Subway_NYC_2026.ipynb` | *Notebook* yang sudah dijalankan di Google Colab, lengkap dengan keluarannya |
| `Analisis_Penumpang_Subway_NYC_2026.py` | Sumber *notebook* dalam format *percent* (jupytext), isinya sama dengan sel-sel *notebook* |
| `laporan/` | Laporan formal (DOCX dan PDF) yang seluruh angkanya diambil dari keluaran *notebook* |

## Data

- Sumber: [MTA Subway Hourly Ridership: Beginning 2025](https://data.ny.gov/d/5wq4-mkjj), diambil lewat SODA API.
- Versi data: `Last-Modified` = `Wed, 25 Nov 2026 15:25:38 GMT`.
- Periode: 1 Januari 2026 pukul 00.00 sampai 11 November 2026 pukul 23.00, 17.586.768 baris. Versi ini memuat data
  sampai 19 November 2026, tetapi periodenya dibuat sama dengan analisis versi pertama (versi data 18 November 2026)
  agar hasil keduanya dapat dibandingkan.

## Menjalankan *notebook*

Buka *notebook* di Google Colab lewat tombol **Open in Colab** di atas, lalu pilih **Runtime → Run all**. Colab membuka *notebook* langsung dari repositori ini; perubahan disimpan kembali ke repositori melalui **File → Save a copy in GitHub**. Seluruh sel selesai
dalam sekitar 20 menit dan tidak memerlukan berkas lain. *Notebook* hanya menerima data dari versi di atas. Setelah MTA
menerbitkan pembaruan mingguan berikutnya, *notebook* langsung berhenti dengan pesan yang menyebut versi baru; ikuti
petunjuk di bagian 3.1 *notebook* untuk beralih ke versi tersebut.
