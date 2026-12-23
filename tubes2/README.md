# Tugas Besar UAS — Pemodelan Prediktif Penumpang *Subway* NYC per Jam (2026)

Subfolder ini berisi seluruh kode, *notebook*, hasil eksperimen, grafik, dan dokumentasi pertanggungjawaban keputusan pemodelan untuk **Tugas Besar UAS Mata Kuliah Data Sains dan Analisis**, melanjutkan *pipeline* dan temuan eksplorasi pada Tugas Besar UTS di root repositori.

## Struktur Berkas

| Berkas / Folder | Isi |
|---|---|
| `Pemodelan_Penumpang_Subway_NYC_2026.ipynb` | *Notebook* utama berisi seluruh tahapan pemodelan beserta keluaran tabel dan 6 grafik terverifikasi dari eksekusi GPU Tesla T4 Google Colab. |
| `Pemodelan_Penumpang_Subway_NYC_2026.py` | Versi teks *Jupytext* (`percent format`) yang berpasangan dengan *notebook* untuk kemudahan *code review* dan pelacakan perubahan di Git. |
| `ALUR_KEPUTUSAN_TUBES2.md` | Catatan lengkap 14 keputusan metodologis beserta bukti ablasi dan penjelasan untuk pertanggungjawaban presentasi. |
| `scripts/01_ingest_station_hour.py` | Skrip ingesti terkunci *header* `Last-Modified` (`18 Dec 2026`), rekonsiliasi 344/344 hari terhadap server MTA, dan penyimpanan Parquet. |
| `scripts/02_train_and_evaluate.py` | Skrip *end-to-end* untuk rekayasa fitur Skenario A & B, *chronological split*, *tuning* 4 model, 3 uji ablasi/diagnostik, exact TreeSHAP, dan 6 grafik. |
| `scripts/03_build_notebook.py` | Skrip pembangun `.ipynb` dan `.py` dari keluaran JSON dan gambar terverifikasi. |
| `scripts/build_report_tubes2.js` | Pembangun laporan akademik DOCX berformat Universitas Telkom (berbasis data JSON). |
| `scripts/make_report_tubes2.py` | Skrip kompilasi dua-pass DOCX → PDF (Daftar Isi otomatis dan cek tabel bebas terpotong). |
| `laporan/Laporan_Tugas_Besar_UAS_...{docx,pdf}` | Laporan resmi Tugas Besar UAS (25 halaman, 4 bab termasuk Kajian Pustaka, 11 tabel, 6 grafik, 14 referensi IEEE). |
| `results/ingestion_meta.json` | Metadata rekonsiliasi dan statistik data mentah hasil ingesti. |
| `results/modeling_results.json` | Seluruh metrik *Val*/*Test*, log *tuning*, hasil ablasi, nilai SHAP, dan rekap harian 40 hari *Test*. |
| `results/figures/fig_01..fig_06.png` | Enam grafik resolusi tinggi hasil eksekusi Colab. |
| `data/` *(diabaikan Git)* | Berkas lokal `mta_station_hour_2026_1218.parquet` (13,05 MB) dan `stations_lookup.parquet` (20 KB). |

## Ringkasan Hasil Evaluasi (*Test*: 1 Nov–10 Des 2026, 403.604 baris)

| Skenario / Model | Test RMSLE | Test $R^2_{\log}$ | Test MAE | Test RMSE | Test WAPE | Waktu Latih |
|---|---:|---:|---:|---:|---:|---:|
| *Baseline*: Station-Hour Median | 0,5179 | 0,9008 | 103,43 | 311,50 | 27,77% | — |
| *Baseline*: Seasonal Naive (168h) | 0,4807 | 0,9145 | 74,90 | 273,57 | 20,11% | — |
| **A (Tanpa *Lag*)** — `Ridge` | 0,7023 | 0,8175 | 166,97 | 473,49 | 44,83% | 4,20 dtk |
| **A (Tanpa *Lag*)** — `PyTorch_MLP` (GPU) | 0,4165 | 0,9358 | 83,02 | 242,74 | 22,29% | 69,59 dtk |
| **A (Tanpa *Lag*)** — `LightGBM` | **0,3733** | **0,9484** | 65,56 | 195,23 | 17,60% | 74,45 dtk |
| **A (Tanpa *Lag*)** — `XGBoost` (GPU) | 0,3743 | 0,9482 | **63,63** | **187,31** | **17,08%** | 10,54 dtk |
| **B (+ *Causal Lag*)** — `Ridge` | 0,3500 | 0,9547 | 60,11 | 192,54 | 16,14% | 6,73 dtk |
| **B (+ *Causal Lag*)** — `PyTorch_MLP` (GPU) | 0,3439 | 0,9563 | 68,52 | 211,10 | 18,40% | 17,80 dtk |
| **B (+ *Causal Lag*)** — `LightGBM` | 0,3196 | 0,9622 | 55,19 | 200,82 | 14,82% | 44,29 dtk |
| **B (+ *Causal Lag*)** — `XGBoost` (GPU) | **0,3175** | **0,9627** | **51,94** | **179,05** | **13,95%** | 10,27 dtk |

## Cara Menjalankan Ulang

1. **Google Colab (disarankan, gunakan *Runtime* GPU T4):** buka `Pemodelan_Penumpang_Subway_NYC_2026.ipynb` lewat lencana *Open in Colab* lalu jalankan berurutan, atau jalankan `scripts/01_ingest_station_hour.py` diikuti `scripts/02_train_and_evaluate.py`.
2. **Rekonstruksi *notebook* dari hasil tersimpan:** jalankan `python3 tubes2/scripts/03_build_notebook.py`.
