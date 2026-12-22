# Alur Keputusan dan Pertanggungjawaban Pemodelan (Tugas Besar UAS)

Dokumen ini merangkum seluruh keputusan metodologis, alasan ilmiah di balik tiap pilihan, bukti empiris dari hasil eksperimen di Google Colab (GPU Tesla T4), serta jawaban terstruktur untuk pertanyaan yang lazim muncul saat presentasi atau evaluasi dosen.

---

## 1. Mengapa memakai *snapshot* versi 18 Desember 2026 (344 hari) dan bukan 25 November 2026?

Pada Tugas Besar UTS, data diambil langsung dari server MTA versi `25 Nov 2026` tanpa menyimpan salinan mentah ke disk lokal; saat Tugas Besar UAS dimulai, rilis mingguan resmi MTA sudah maju ke `Fri, 18 Dec 2026 20:00:59 GMT` dan tidak tersedia *mirror* publik yang mengarsipkan baris mentah versi `25 Nov 2026`. Mengunci versi `18 Dec 2026` memberikan tiga keuntungan nyata. Pertama, seluruh 344 hari (1 Januari–10 Desember 2026, total 17.351.276 baris mentah dan 1.244.984.163 penumpang) dapat diverifikasi 100% cocok (344 dari 344 hari identik) terhadap server MTA dan langsung disimpan ke berkas Parquet lokal (`mta_station_hour_2026_1218.parquet`, 13,05 MB) agar seluruh percobaan ulang 100% konsisten. Kedua, tambahan data hingga 10 Desember memberi ruang bagi periode *Test* tahanan selama 40 hari penuh (November–10 Desember) tanpa menggerus data latih Januari–September. Ketiga, periode uji baru ini memuat uji stres dunia nyata yang sangat informatif, termasuk *NYC Marathon* (1 November), *Veterans Day* (11 November), *Thanksgiving* (26 November), dan *Black Friday* (27 November).

## 2. Mengapa agregasi dilakukan langsung per `(jam, stasiun)` dan `transfers` dibuang?

Target prediksi adalah volume total penumpang yang masuk ke suatu kompleks stasiun pada jam tertentu, sesuai rekomendasi Tugas Besar UTS Bagian 8. Menjumlahkan baris per jam-stasiun langsung lewat SoQL `$group` menghasilkan 3.465.858 baris (setelah mengecualikan 421 baris jam ganda DST `2026-11-01 01:00`) yang matematis identik dengan mengunduh 17,35 juta baris lalu mengagregasi secara lokal, karena setiap `station_complex_id` berpasangan 1-ke-1 dengan tepat satu `borough`. Kolom `transfers` wajib dibuang karena secara definisi MTA merupakan bagian dari `ridership` (korelasi Spearman 0,73 pada UTS); memasukkannya sebagai prediktor akan menciptakan kebocoran target (*target leakage*) yang membuat metrik terlihat sempurna secara artifisial namun tidak dapat dipakai pada produksi nyata.

## 3. Mengapa 66.854 jam-stasiun yang absen (1,89%) tidak diimputasi menjadi nol?

Kamus data MTA menjelaskan bahwa ketiadaan baris pada suatu pasangan jam-stasiun bisa berarti memang tidak ada transaksi pada jam tersebut, tetapi bisa juga berarti stasiun sedang tutup sementara akibat pemeliharaan jalur akhir pekan atau gangguan operasional. Mengisi 1,89% sel absen dengan angka nol akan memaksa model mempelajari "nol semu" yang mencampur penutupan layanan dengan permintaan riil. Sebagai gantinya, baris observasi dipertahankan apa adanya, sementara saat membangun fitur historis kausal (Skenario B) kita menggunakan kisi hari kalender penuh sehingga `lag_24h` dan `lag_168h` tetap menunjuk tepat 1 hari dan 7 hari sebelumnya; ketika histori tersebut kebetulan absen (1,03% pada `lag_24h` dan 1,39% pada `lag_168h`), nilainya diisi dengan median `(station_complex_id, hour)` khusus dari data latih (*Train*) sambil menambahkan indikator biner `lag_24h_missing` dan `lag_168h_missing`.

## 4. Mengapa pembagian data memakai *chronological split* dan bukan *random k-fold*?

Data deret waktu memiliki autokorelasi kuat antarjam dan antarhari yang berdekatan. Jika pemisahan dilakukan secara acak, pengamatan pukul 08.00 dan pukul 10.00 pada hari yang sama bisa masuk ke *Train* sementara pukul 09.00 masuk ke *Test*, sehingga model hanya melakukan interpolasi dan skornya menjadi terlalu optimistis. Pembagian kronologis mensimulasikan skenario penerapan nyata di masa depan:

| Partisi | Rentang Waktu | Jumlah Hari | Jumlah Baris | Fungsi |
|---|---|---:|---:|---|
| *Warmup* (dibuang seragam) | 1–7 Januari 2026 | 7 | 70.829 | Mengisi `lag_168h` awal; dibuang dari Skenario A dan B agar baris evaluasi identik |
| *Train* | 8 Januari–30 September 2026 | 266 | 2.678.319 | Pelatihan bobot model, *fitting* `StandardScaler`, dan median imputasi *lag* |
| *Validation* | 1–31 Oktober 2026 | 31 | 313.106 | *Hyperparameter tuning*, *early stopping*, dan pemilihan model terbaik |
| *Test* (tahanan) | 1 November–10 Desember 2026 | 40 | 403.604 | Evaluasi akhir tidak bias (mencakup 2 hari libur federal dan *Black Friday*) |

## 5. Mengapa dibandingkan dua skenario fitur (Skenario A vs Skenario B)?

Dalam operasi transportasi publik terdapat dua kebutuhan peramalan yang berbeda. Skenario A (tanpa *lag*, hanya kalender, hari libur federal, lokasi, dan kompleks stasiun) menjawab kebutuhan perencanaan kapasitas jangka panjang beberapa pekan atau bulan ke depan ketika data realisasi kemarin belum tersedia. Skenario B menambahkan empat fitur historis kausal (`lag_24h`, `lag_168h`, `roll_7d_same_hour`, `roll_4w_same_dow_hour`) beserta dua indikator ketiadaan *lag* untuk menjawab kebutuhan peramalan operasional jangka pendek (1–24 jam ke depan). Memisahkan keduanya sekaligus berfungsi sebagai studi ablasi yang mengukur secara presisi nilai tambah fitur historis: pada `XGBoost`, penambahan fitur historis memangkas `Test RMSLE` dari 0,3743 menjadi 0,3175 dan `Test WAPE` dari 17,08% menjadi 13,95%.

## 6. Mengapa membandingkan 4 model lintas 3 keluarga algoritma + 2 *baseline*?

Membandingkan model dari keluarga yang benar-benar berbeda membuktikan apakah kompleksitas algoritma memang diperlukan, bukan sekadar membandingkan variasi kecil dari satu algoritma:

- Dua *baseline* tanpa pelatihan (`Station-Hour Median` dan `Seasonal Naive 168h`) menetapkan standar minimum yang wajib dikalahkan model *machine learning*.
- `Ridge` mewakili keluarga linear terregularisasi L2. Kelemahannya pada Skenario A (`Test RMSLE 0,7023`, `WAPE 44,83%`) dan lonjakannya pada Skenario B (`RMSLE 0,3500`, `WAPE 16,14%`) membuktikan secara nyata pentingnya interaksi non-linear `(stasiun × jam × hari)` pada data mobilitas kota.
- `LightGBM` (*leaf-wise* GBDT) dan `XGBoost` (*depth-wise* GBDT GPU `hist`) mewakili dua strategi pertumbuhan pohon berbeda dalam keluarga ansambel berbasis pohon dengan dukungan kategori bawaan untuk 428 stasiun.
- `PyTorch Entity-Embedding MLP` (arsitektur *ResNet-MLP* tabular dengan *LayerNorm*, *SiLU*, dan *entity embeddings* di GPU Tesla T4) mewakili keluarga *deep learning* modern untuk data tabular berkardinalitas tinggi.

## 7. Mengapa penskalaan fitur hanya dilakukan untuk `Ridge` dan `PyTorch_MLP`, bukan GBDT?

Penskalaan (`StandardScaler`) sangat menentukan stabilitas optimasi gradien (`AdamW` pada `PyTorch_MLP`) dan keadilan penalti L2 (`Ridge`) karena fitur koordinat, indikator biner, dan nilai *lag* berada pada skala numerik berbeda. Sebaliknya, algoritma berbasis pohon (`LightGBM` dan `XGBoost`) membelah node berdasarkan urutan peringkat nilai fitur (*rank-invariant*) sehingga transformasi linear monoton seperti *z-score* tidak mengubah struktur pohon. Pada `Ridge` dan `PyTorch_MLP`, `StandardScaler` di-*fit* semata-mata pada *Train* lalu diterapkan lewat `.transform()` pada *Val* dan *Test* agar tidak ada kebocoran rata-rata atau simpangan baku masa depan.

## 8. Mengapa target dilatih pada `log1p(ridership)`, bukan `ridership` mentah?

Sesuai temuan UTS, `ridership` mentah memiliki *skewness* 7,68 (rentang 1 hingga lebih dari 20.000 penumpang per jam), sedangkan `log1p(ridership)` menurunkan *skewness* menjadi −0,26. Hasil ablasi langsung pada `LightGBM` Skenario A membuktikan manfaatnya secara numerik:

| Target Pelatihan (`LightGBM` Skenario A) | Test RMSLE | Test $R^2_{\log}$ | Test MAE | Test WAPE | Test SMAPE |
|---|---:|---:|---:|---:|---:|
| `ridership` mentah | 0,5224 | 0,8991 | 64,91 | 17,43% | 31,21% |
| `log1p(ridership)` | 0,3733 | 0,9484 | 65,56 | 17,60% | 23,88% |

Melatih langsung pada skala mentah membuat gradien dikuasai stasiun raksasa sehingga akurasi relatif stasiun kecil dan jam dini hari hancur (`RMSLE` memburuk 39,9% dan `SMAPE` memburuk 7,33 poin persentase), padahal penghematan WAPE agregatnya hanya 0,17 poin persentase. Dengan demikian, `log1p(ridership)` jauh lebih seimbang untuk jaringan berisi 428 kompleks stasiun yang sangat heterogen.

## 9. Mengapa fitur hari libur federal (`is_us_holiday`) penting — dan mengapa tetap belum cukup?

Ablasi pada `LightGBM` Skenario A membuktikan bahwa indikator hari libur resmi AS (OPM 2026) menurunkan WAPE seluruh data *Test* dari 19,32% menjadi 17,60%, dan pada 20.312 jam-stasiun hari libur federal di periode *Test* menurunkan WAPE dari 70,71% menjadi 54,37% serta menaikkan $R^2_{\text{raw}}$ lebih dari tiga kali lipat (0,2054 menjadi 0,6434).

Namun analisis galat harian juga membuka keterbatasan jujur dari bendera biner tunggal: *Veterans Day* (11 November, 4,02 juta penumpang) di mana sektor swasta NYC tetap bekerja digabung dalam kategori biner yang sama dengan *Thanksgiving Day* (26 November, 1,28 juta penumpang) di mana hampir seluruh aktivitas berhenti. Akibatnya model memprediksi angka kompromi sekitar 2,8–3,4 juta pada kedua hari tersebut. Ini memberi rekomendasi fitur lanjutan yang sangat konkret: membedakan kategori *major shutdown holiday* dari *partial federal holiday* dan menambahkan hari jembatan (*Black Friday*) serta acara besar kota (*NYC Marathon*).

## 10. Mengapa variabel `month` tidak dijadikan *embedding* diskrit pada `PyTorch_MLP` maupun *one-hot* pada `Ridge`?

Dalam pembagian kronologis (latih Januari–September, validasi Oktober, uji November–Desember), bulan 10, 11, dan 12 tidak pernah terlihat oleh model selama pelatihan (*out-of-vocabulary*). Ketika percobaan awal memasang `nn.Embedding(12, 4)` untuk `month`, vektor untuk Oktober–Desember tetap berisi angka acak inisialisasi awal sehingga merusak generalisasi di periode uji. Menghapus *embedding* diskrit bulan dan menyerahkan pola musiman kepada pasangan siklikal kontinu `month_sin` dan `month_cos` langsung memangkas galat `PyTorch_MLP`:

| Konfigurasi `PyTorch_MLP` | Test RMSLE | Test MAE | Test WAPE |
|---|---:|---:|---:|
| Skenario A dengan `nn.Embedding(12, 4)` | 0,4767 | 95,51 | 25,64% |
| Skenario A tanpa *embedding* bulan (`month_sin`/`month_cos`) | 0,4165 | 83,02 | 22,29% |
| Skenario B dengan `nn.Embedding(12, 4)` | 0,3443 | 85,70 | 23,01% |
| Skenario B tanpa *embedding* bulan (`month_sin`/`month_cos`) | 0,3439 | 68,52 | 18,40% |

Meski perbaikan ini besar, `PyTorch_MLP` masih tertinggal sedikit dari GBDT pada periode uji November–Desember (sementara di Oktober hampir imbang: `Val RMSLE 0,3080` vs `0,3004`) karena jaringan saraf mengekstrapolasi gelombang sinusoidal ke kuadran keempat tahunan yang belum terlihat, sedangkan pohon keputusan secara alami membatasi prediksi pada level daun batas terakhir (*boundary clamping*).

## 11. Mengapa memakai RMSLE dan WAPE alih-alih hanya RMSE atau MAPE?

RMSE pada skala mentah didominasi oleh sedikit stasiun bervolume puluhan ribu penumpang per jam, sedangkan MAPE menjadi tidak terdefinisi atau meledak ratusan persen ketika volume aktual dini hari hanya 1–5 orang. Pasangan **RMSLE** (untuk keseimbangan akurasi relatif lintas 428 stasiun) dan **WAPE** (untuk kesalahan persentase total penumpang sistem secara keseluruhan) melengkapi MAE dan RMSE secara transparan tanpa distorsi nilai kecil.

## 12. Mengapa pada Skenario B `LightGBM` menang tipis di *Validation*, sedangkan `XGBoost` menyapu semua metrik di *Test*?

Pada *Validation* (Oktober 2026), `LightGBM` sedikit unggul pada `RMSLE` (`0,2982` vs `0,3004`, selisih hanya `0,0022`), namun `XGBoost` sudah lebih baik pada `Val MAE` (`42,42` vs `45,49`), `Val RMSE` (`148,16` vs `169,74`), dan `Val WAPE` (`10,85%` vs `11,63%`). Perbedaan karakter pohon menjelaskan hal ini: pertumbuhan *leaf-wise* `LightGBM` (`num_leaves=255`) sangat agresif memecah daun ekstrem pada rentang Oktober, sedangkan pertumbuhan *depth-wise* simetris `XGBoost` (`max_depth=10`, `min_child_weight=80`, `reg_lambda=1,5`) menghasilkan regularisasi yang lebih mulus saat menghadapi pergeseran distribusi November–Desember sehingga mengungguli seluruh 7 metrik uji (`Test RMSLE 0,3175`, `WAPE 13,95%`, `MAE 51,94`, `RMSE 179,05`) sekaligus melatih 4,3 kali lebih cepat (`10,27` detik vs `44,29` detik) di GPU T4.

## 13. Mengapa model Skenario B sempat kalah dari Skenario A pada tanggal 3 Desember 2026?

Ini adalah contoh nyata fenomena *lag echo* pada peramalan deret waktu: tanggal 3 Desember 2026 adalah hari Kamis normal (4,67 juta penumpang), tepat tujuh hari setelah *Thanksgiving Day* (26 November, 1,28 juta penumpang). Karena fitur `lag_168h` (yang menurut SHAP adalah kontributor kedua terbesar) menunjuk langsung ke hari libur besar tersebut, prediksi Skenario B sempat tertarik turun ke 4,17 juta (`WAPE 17,63%`), sedikit di bawah Skenario A (`WAPE 11,61%`). Begitu *Thanksgiving* keluar dari jendela 7 hari, WAPE harian Skenario B langsung kembali turun ke `7,90%–7,93%` pada 8–9 Desember. Di sisi lain, fitur `lag_24h` justru menjadi penyelamat pada *Black Friday* (27 November) dengan memangkas WAPE dari `49,36%` (Skenario A) menjadi `28,99%` (Skenario B).

## 14. Ringkasan Rekomendasi Model Akhir

| Kebutuhan Operasional | Model Terpilih | Alasan Utama |
|---|---|---|
| Peramalan jangka pendek (1–24 jam ke depan) | `XGBoost` Skenario B | Terbaik di ketujuh metrik *Test* (`RMSLE 0,3175`, `WAPE 13,95%`, `MAE 51,94`, `R²_log 0,9627`), latih `10,27` detik & inferensi `0,164` detik di GPU T4. |
| Perencanaan jangka panjang (pekan/bulan tanpa *lag*) | `XGBoost` Skenario A (alternatif `LightGBM` Skenario A) | `XGBoost` terbaik di *Val* (`RMSLE 0,3403`) dan *Test* skala penumpang (`WAPE 17,08%`, `MAE 63,63`, latih `10,54` detik); `LightGBM` unggul tipis pada `Test RMSLE` (`0,3733`). |
| Model ringan berlatensi ultra-rendah (CPU) | `Ridge` Skenario B | Latih `6,73` detik dan inferensi `0,021` detik pada CPU dengan `Test WAPE 16,14%` (melampaui *Seasonal Naive* `20,11%` dan `PyTorch_MLP` `18,40%`). |
