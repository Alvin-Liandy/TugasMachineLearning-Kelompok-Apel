# Rencana Eksperimen dan Revisi Laporan UAS — Kelompok Apel

Disusun 23 Desember 2026. Status: **disetujui dan dikunci 23 Desember 2026; saat itu eksperimen belum dijalankan.** Tahap 2–12 selesai pada 23 Desember 2026; set uji (tahap 11) dibuka satu kali pada tanggal yang sama. Konfigurasi terkunci: `03_Analisis_UAS/Stage_3_Eksperimen_Fitur/konfigurasi_eksperimen.json`. Tidak ada model yang dilatih untuk dokumen ini.

**Label bukti**
- **[Bukti]**: angka atau kode yang tersimpan di proyek.
- **[Hitung]**: aritmetika dari angka tersimpan, tanpa melatih model.
- **[Tafsir]**: interpretasi.
- **[Hipotesis]**: belum diuji.

**Istilah**
- **F0**: 8 kolom sumber asli (276 kolom setelah encoding).
- **K1**: F0 + `budget_hilang`, `runtime_hilang`, dan 3 kolom frekuensi perusahaan (281 kolom).
- **LR**: Linear Regression.
- **Δ**: selisih RMSE_log berpasangan pada fold yang sama. Nilai negatif berarti lebih baik.
- **Unit fitur**: satu kelompok kolom yang ditambah atau dihapus bersama, misalnya seluruh multi-hot genre.

---

## A. Ringkasan kondisi proyek

| Aspek | Kondisi | Sumber |
|---|---|---|
| Data | 16.537 film: 11.573 latih, 2.480 validasi, 2.484 uji | D8 |
| Target | log1p(revenue); skewness 7,40 menjadi −0,51 | Bab 3.4 |
| Acuan | K1 + LR: RMSE_log 1,8729 ± 0,0280 (5-fold), 1,8500 (validasi) | Rebuild E.4g, E.4f |
| Batas bawah | B0: 3,0451 ± 0,0096 | Rebuild E.2b |
| Laporan | Bab 1–4 selesai; Bab 5–11 belum ada | PDF laporan |
| Notebook UAS | 82 sel; belum menjalankan eksperimen model baru | Notebook |
| Set uji | Belum pernah dibuka | Rebuild E.5–E.6 |

**Kekurangan inti:** soal meminta feature engineering, feature selection, dan perbandingan konfigurasi. Ketiganya belum dijalankan pada tahap UAS. Merapikan teks tidak menutup kekurangan ini.

---

## B. Eksperimen yang sudah dan belum dilakukan

### Sudah, jangan diulang
| Eksperimen | Hasil | Lokasi |
|---|---|---|
| Baseline B0, B1, B2 | 3,0451 / 3,0773 / 2,0779 | E.2b |
| 11 perubahan terhadap F0, termasuk K1 | Hanya I1, I3, C2, K1 yang lolos | E.4g |
| Transformasi runtime F1, F2, F3 terhadap F0 | +0,0081 / −0,0178 / −0,0111; tidak lolos aturan lama | E.4a |
| Ablasi 13 unit dari K1 | Lihat bagian C.6 | E.5a |
| **K1 tanpa `runtime_hilang`** | **1,8765 (+0,0036)** | E.5a |
| **K1 tanpa `adult`; K1 tanpa jumlah token perusahaan** | **−0,0007; −0,0001** | E.5a |
| Ambang kosakata m = 10 dan 50; flag runtime > 300; `spoken_languages`; Box-Cox | −0,0092 / +0,0046; −0,0067; +0,0024; +0,0070 | E.6 S1–S4 |
| Ketahanan populasi dan uji temporal, F0 vs K1 | K1 tetap lebih baik | E.6 S5–S7 |
| Boosting pada populasi UTS lama | Tidak sebanding dengan Rebuild | UTS lama |

### Belum
1. Model boosting pada protokol Rebuild.
2. Fitur baru dari Bab 4 di atas K1.
3. Penghapusan beberapa unit **sekaligus**. Yang tersedia baru penghapusan satu per satu.
4. Penghapusan **satu** dari dua kolom frekuensi perusahaan yang redundan.
5. CV berulang, tuning pada Rebuild, celah skor latih–CV, dan evaluasi set uji.

> **Koreksi untuk audit dan laporan.** Audit bagian D menyatakan "K1 tanpa runtime_hilang" belum dilakukan. Bab 2.5 dan 3.8 laporan juga menyebutnya masih perlu diuji. Hasilnya sudah ada di E.5a. Yang belum ada adalah penghapusannya bersama unit lain.

---

## C. Evaluasi kritis rekomendasi audit

### C.0 Ringkasan putusan
| Rekomendasi audit | Putusan | Alasan singkat |
|---|---|---|
| 5-fold berstrata kuantil dan berkelompok | **Terima** | Sesuai regresi; melanjutkan fold UTS |
| 3 seed hanya untuk konfigurasi final | **Ubah** | Pakai 3 seed untuk semua perbandingan |
| LightGBM | **Terima**, alasannya diperbaiki | Memenuhi syarat model tambahan |
| Konfigurasi A, K1, B, C, D | **Ubah** | Definisi C dan B bermasalah; tambah K1-S |
| FE-1 `tanggal_hilang` | **Tolak sebagai fitur**; jadikan sensitivitas | Risiko leakage tinggi, potensi hampir nol |
| FE-2, 3, 4, 6 | **Terima** dengan spesifikasi yang dikunci | Didukung Bab 4, belum teruji |
| FE-5 runtime ekstrem | **Persempit** ke klip P1–P99 | Varian lain sudah diuji di UTS |
| Filter lalu eliminasi mundur per kelompok | **Terima, diperketat** | Harus diulang di dalam tiap fold |
| Ambang tambah = SD antar-fold acuan | **Ganti** | SD antar-fold bukan ukuran ketidakpastian selisih |
| Ambang hapus 0,01 per fitur | **Ubah** | Kerugian dapat menumpuk |
| Random Search untuk semua konfigurasi | **Ubah** | Tuning hanya setelah fitur dipilih |
| RMSE_log utama; MAE_log dan R²_log pendamping | **Terima** | Sesuai fungsi kerugian |
| MAE USD untuk interpretasi | **Ganti** dengan median galat absolut USD | MAE USD dirusak prediksi ekstrem |
| Validasi untuk konfirmasi | **Terima**, riwayat pemakaian dikoreksi | Sudah dibaca pada dua tahap UTS |
| Set uji sekali | **Terima, bersyarat** | Hanya bila ini laporan akhir |
| Tanpa SMOTE | **Terima** | Alasannya perlu dilengkapi |

### C.1 Skema cross-validation
**`StratifiedKFold` (klasifikasi).** Menjaga proporsi label kelas di setiap fold. Target harus berupa kelas; pada target kontinu, scikit-learn menolaknya.

**Stratifikasi kuantil (regresi, dipakai proyek).** Target dibagi menjadi 10 kelompok kuantil **hanya untuk membagi data**. Model tetap memprediksi nilai kontinu, dan kelompok kuantil tidak pernah menjadi fitur atau target. Tujuannya agar sebaran target mirip di setiap fold.

- **Kesesuaian [Bukti]:** target asli sangat menceng, dan `imdb_id` ganda ada pada data latih.
- **Manfaat [Hitung]:** pada fold acak berisi sekitar 2.315 film, rata-rata target bervariasi dengan SD sekitar 0,063. Stratifikasi menekan variasi ini, sehingga fold lebih setara.
- **Jangan dilebih-lebihkan [Tafsir]:** dengan 11.573 baris, `KFold` acak juga memadai, sesuai kutipan audit atas W12 slide 19. Pengelompokan hanya menyangkut 6 baris kelebihan di data latih; fungsinya pencegahan.
- **Alternatif:** `KFold` tidak menjamin sebaran dan grup. `GroupKFold` tidak menyeimbangkan target. `StratifiedGroupKFold` atas label kuantil setara secara konsep, tetapi mengganti fold UTS sehingga angka lama tidak sebanding. `TimeSeriesSplit` menjawab pertanyaan berbeda, dan sebagian film tidak bertanggal.
- **Konsekuensi:** hasil mengukur generalisasi ke film dari periode yang sama, bukan ke masa depan. Karena itu uji temporal wajib dilaporkan.

### C.2 Tiga seed
Audit menyebut pengulangan semua kandidat "mahal dan belum perlu". Untuk LR, ini tidak didukung data: 13 ablasi selesai dalam 74 detik **[Bukti]**, atau sekitar 0,23 detik per pelatihan bila 5 pelatihan per fold ikut dihitung **[Hitung]**.

Ada alasan metodologis yang lebih kuat. K1 dan kandidat Bab 4 dipilih dengan melihat fold seed 42. Menilai kandidat hanya di fold itu membuat hasil cenderung optimistis. **Keputusan:** seed 42, 43, 44 untuk semua perbandingan (15 skor per konfigurasi). Skor seed 42 dilaporkan terpisah agar sebanding dengan UTS.

Pengulangan tidak menambah data. Ke-15 skor saling bergantung, sehingga tidak boleh diperlakukan sebagai 15 sampel bebas.

### C.3 LightGBM
Audit memakai R² dan waktu tuning UTS lama. Itu hanya bukti **kelayakan komputasi**, bukan bukti unggul pada Rebuild, karena populasinya berbeda (12.153 vs 16.537 film).

| Model | Pertimbangan | Putusan |
|---|---|---|
| LightGBM | Menangkap nonlinearitas dan interaksi; tuning UTS lama 4,3 detik; sudah terpasang | **Dipilih** |
| CatBoost | Nominal terbaik di UTS lama, tetapi selisih R² 0,0011; tuning 33,9 detik | Tahap berikutnya |
| NGBoost | Terendah di antara boosting; tuning 119,6 detik | Tidak dipilih |
| Random Forest | Sah dan dicontohkan dosen; di UTS lama hanya diuji untuk klasifikasi, belum untuk regresi (audit menulis "belum pernah diuji") | Pengganti bila LightGBM bermasalah |
| Ridge/Lasso | Tetap linear; tidak menjawab pola nonlinear Bab 4 | Tidak dipilih |

### C.4 Konfigurasi A–D: tiga masalah
1. **C tidak dapat menguji kandidat penghapusan.** Audit mendefinisikan C sebagai F0 setelah seleksi. Kandidat hapusnya adalah jumlah token perusahaan, kolom frekuensi, `runtime_hilang`, dan `adult`. Tiga yang pertama **tidak ada di F0**, hanya di K1.
2. **B dapat runtuh menjadi K1.** Audit mendefinisikan B sebagai K1 + kandidat yang lolos. Dengan ambang 0,0280, sangat mungkin tidak ada yang lolos (lihat C.5), sehingga B = K1 dan D = K1 setelah seleksi.
3. **B mengandung kebocoran seleksi.** Memilih kandidat yang lolos lalu menilai gabungannya di fold yang sama adalah seleksi di luar fold. Ini kesalahan yang diperingatkan audit sendiri dari W05 slide 28.

**Perbaikan:** B selalu berisi **paket penuh** yang ditetapkan sekarang, apa pun hasil uji satuannya. Penyaringan dilakukan oleh seleksi di D, di dalam fold. Ditambahkan **K1-S** (K1 setelah seleksi).

### C.5 Kandidat feature engineering
Kolom "potensi" memperkirakan perubahan RMSE_log bila rata-rata residual K1 di setiap kelompok dinolkan **[Hitung dari S2_19]**. Ini batas kasar untuk koreksi per kelompok, **bukan hasil eksperimen**; pelatihan ulang dapat memberi hasil lain.

| Kode | Bukti pendorong | Potensi kasar | Putusan |
|---|---|---|---|
| FE-1 `tanggal_hilang` | Residual relatif +0,22; n = 293 | −0,0003 | **Keluarkan dari paket** |
| FE-2 hari rilis | η² 0,0362, tetapi ter-confound budget, negara, dan era | −0,0043 | Uji |
| FE-3 tahun nonlinear | r² 0,0045 vs η² 0,0378 | −0,0015 (per era) | Uji |
| FE-4 budget nonlinear | Residual per kuintil berbentuk U | −0,0063 | Uji |
| FE-5 klip runtime | > 300 menit: residual relatif −4,93 (n = 10) | −0,0119 (per kelompok runtime) | Uji, satu varian |
| FE-6 budget × tahun | Kemiringan 0,86 menjadi 0,99, lalu 0,92 pada ≥ 2019 | Tidak dapat dihitung dari S2_19 | Uji |

**FE-1 bertentangan dengan alasan audit sendiri.** Audit menandai `runtime_hilang` berisiko leakage. Pada film tanpa runtime, 52,8% memiliki vote_count 0. Pada film tanpa tanggal, angkanya **84,3%** (Tabel 3.9), jadi risikonya lebih besar dengan potensi hampir nol.

**Potensi ini jauh di bawah ambang audit (0,0280).** Memakai ambang itu hampir pasti menghasilkan "tidak ada fitur yang membantu", karena aturannya, bukan karena datanya.

### C.6 Feature selection
| Metode | Kelebihan | Kelemahan di proyek ini | Putusan |
|---|---|---|---|
| Filter korelasi/VIF | Murah, tanpa target | Tidak mengukur manfaat prediksi | Tahap 1 |
| Eliminasi mundur per unit | Mengukur kontribusi di model gabungan; mudah dijelaskan | Perlu banyak pelatihan | **Tahap 2** |
| RFE/RFECV per kolom | Otomatis | Memecah multi-hot; koefisien tidak stabil saat kolinear | Tolak |
| SelectKBest | Cepat | Marginal: tahun rilis tampak lemah padahal nonlinear (Bab 4.4) | Tolak |
| Lasso | Menyatu dengan model | Khusus linear; tidak setara untuk LightGBM | Tolak |
| Importance LightGBM | Murah | Bias ke fitur dengan banyak nilai; tidak berlaku untuk LR | Hanya interpretasi |

VIF tinggi **tidak** otomatis merusak prediksi LR; dampaknya terutama pada kestabilan koefisien. Alasan membuang satu kolom frekuensi adalah penyederhanaan, bukan peningkatan skor.

### C.7 Balanced sampling dan SMOTE
- `class_weight`, over/undersampling, dan SMOTE standar membutuhkan kelas. Target proyek kontinu, sehingga tidak berlaku.
- Varian regresi memang ada (SMOTER, SMOGN), jadi alasan "SMOTE hanya untuk klasifikasi" tidak cukup. Varian itu ditolak karena:
  - menginterpolasi 281 kolom yang sebagian besar 0/1 menghasilkan film yang tidak mungkin ada;
  - nilai target buatan menambah galat pada revenue yang sudah berupa isian komunitas;
  - mengubah sebaran latih membuat model tidak lagi menargetkan rata-rata bersyarat pada populasi sebenarnya, padahal RMSE diukur di populasi itu.
- Penggantinya: log1p, strata kuantil, dan **tabel galat per kelompok revenue**.
- Slide W05 lokal (10) mengarahkan proyek regresi ke perbandingan ensemble, validasi yang sesuai, dan kestabilan skor.

### C.8 Tuning
Menuning semua konfigurasi mencampur dua sumber perubahan: fitur dan hyperparameter. **Keputusan:**
- Perbandingan fitur memakai hyperparameter LightGBM **tetap**, yaitu nilai bawaan pustaka. Nilai ini tidak dipilih dari data mana pun. Nilai hasil tuning UTS lama tidak dipakai karena sebagian filmnya mungkin kini berada di set validasi atau uji.
- Tuning dilakukan sekali, setelah fitur LightGBM dipilih, dengan nested CV.
- Grid Search ditolak karena biayanya bertambah cepat untuk 7 parameter.

### C.9 Validasi dan uji
- Audit menyebut validasi dipakai satu kali. **[Bukti]** Set ini dibaca pada dua tahap: E.3f (B0, B2) dan E.4f (F0, K1). UAS menjadi tahap ketiga dan harus ditulis demikian.
- Validasi hanya untuk konfirmasi satu finalis, bukan memilih dari beberapa model.

### C.10 Yang tidak dapat saya periksa
Nomor slide dalam audit tidak dapat diverifikasi, kecuali tema dalam file W05 lokal (13 slide, berbeda dari dek 64 slide yang dikutip audit). Teks soal, feedback, dan rubrik juga hanya terbaca lewat audit.

---

## D. Desain eksperimen final

### D.1 Pertanyaan penelitian
| Kode | Pertanyaan | Perbandingan |
|---|---|---|
| Q1 | Apakah fitur baru UAS menambah kinerja di atas K1? | B − K1 |
| Q2 | Apakah seleksi menyederhanakan tanpa merusak kinerja? | C − A, K1-S − K1, D − B |
| Q3 | Apakah LightGBM lebih baik dari LR pada fitur yang sama? | LightGBM − LR per konfigurasi |
| Q4 | Apakah manfaat fitur bergantung pada model? | Bandingkan B − K1 pada LR dan LightGBM |
| Q5 | Apakah finalis tahan terhadap waktu dan risiko leakage? | Uji sensitivitas |

### D.2 Matriks konfigurasi
| | Tanpa seleksi | Dengan seleksi |
|---|---|---|
| **F0** (fitur asli) | **A** Original | **C** Selected |
| **K1** (hasil UTS) | **K1** Acuan | **K1-S** |
| **K1 + paket FE** (baru di UAS) | **B** Engineered | **D** Engineered + Selected |

Fungsi setiap konfigurasi:
- **A**: titik awal sebelum rekayasa fitur. Tanpa A, total manfaat rekayasa tidak terlihat.
- **K1**: acuan yang harus dikalahkan; memisahkan hasil UTS dari hasil UAS.
- **B**: efek gabungan fitur baru.
- **C**: efek seleksi murni pada fitur asli, sesuai permintaan soal.
- **K1-S**: menguji kandidat penghapusan yang hanya ada di K1.
- **D**: apakah seleksi dapat membuang fitur baru yang tidak berguna.

Pemisahan efek:
- FE dari UTS = K1 − A
- FE baru UAS = B − K1
- Seleksi = kolom kanan − kolom kiri pada baris yang sama
- Jangan menyebut D − K1 sebagai "efek FE", karena berisi FE dan seleksi.

Enam konfigurasi × dua model × 15 fold. A dan K1 pada LR seed 42 harus mereproduksi 2,0779 dan 1,8729.

### D.3 Paket feature engineering (dikunci)
Semua parameter dipelajari dari data latih fold tersebut.

| Kode | Sebelum | Sesudah | Kolom |
|---|---|---|---|
| FE-2 | Tidak ada | One-hot hari rilis. Tanggal kosong diisi **modus** sebelum one-hot | +7 |
| FE-3 | `tahun_rilis` linear | Tambah 3 kolom engsel `max(0, tahun − k)`, k = P25, P50, P75 | +3 |
| FE-4 | `log_budget` linear | Tambah 3 kolom engsel, k = P25, P50, P75 dari budget yang terisi | +3 |
| FE-5 | `runtime_bersih` | Diganti versi klip P1–P99 | 0 |
| FE-6 | Tidak ada | z(log_budget) × z(tahun); 0 bila budget hilang | +1 |

B = K1 + 14 kolom (295 bila di-fit pada seluruh data latih).

- **Modus pada FE-2 wajib.** Kategori "kosong" akan memasukkan `tanggal_hilang` secara diam-diam.
- **Kolom engsel** dipilih daripada batas era manual, karena batas era Bab 4 dibuat setelah melihat data. Kuadrat ditolak karena ekstrapolasinya tajam.
- **FE-1** tidak masuk paket.

**Uji satuan:** K1 + satu FE, untuk FE-2 sampai FE-6, pada kedua model. Gunanya menjelaskan sumber manfaat. Hasilnya **tidak** mengubah isi B.

### D.4 Prosedur seleksi (C, K1-S, D)
Dijalankan ulang **di dalam setiap fold luar**, hanya dengan data latih fold itu:
1. Buat 3 fold dalam dengan fungsi `fold_berstrata_berkelompok` yang sama.
2. **Filter:** bila |ρ Spearman| kedua kolom frekuensi perusahaan > 0,95, buang `log_frek_rata2` dan pertahankan `log_frek_maks`. Tidak berlaku untuk C.
3. Hitung RMSE_log dalam untuk set lengkap, lalu untuk setiap penghapusan satu unit.
4. Urutkan unit dari kenaikan RMSE terkecil. Bila seri sampai 4 desimal, dahulukan `runtime_hilang`, lalu unit dengan kolom terbanyak.
5. Coba hapus satu per satu secara **kumulatif**. Terima penghapusan bila RMSE_log dalam ≤ RMSE set lengkap + **0,005**. Bila ditolak, kembalikan unit itu dan lanjut ke unit berikutnya.
6. Latih model pada fold latih luar dengan unit tersisa, lalu nilai di fold luar.

Unit:
- **F0 (9):** log_budget, runtime, tahun, bulan, adult, genres, bahasa, negara, multi-hot perusahaan.
- **K1 (14):** F0 + budget_hilang, runtime_hilang, jumlah token, frekuensi maks, frekuensi rata-rata.
- **B (18):** K1 + engsel budget, engsel tahun, hari rilis, interaksi. Klip runtime menyatu dengan unit runtime.

Laporkan **frekuensi setiap unit dipertahankan** dari 15 fold luar. Set akhir diperoleh dengan menjalankan prosedur yang sama sekali pada seluruh data latih.

### D.5 Model dan kesetaraan
- **LR:** `LinearRegression()`, tanpa hyperparameter.
- **LightGBM tetap:** `n_estimators=100, learning_rate=0.1, num_leaves=31, min_child_samples=20, random_state=42, deterministic=True, force_row_wise=True`, `n_jobs` dikunci. Tanpa early stopping.
- **Fold luar wajib sama** untuk LR dan LightGBM. Tanpa itu, selisih tercampur dengan perbedaan tingkat kesulitan fold.
- **Matriks fitur juga sama**, termasuk imputasi median. Ini mengubah catatan E.1 yang merencanakan NaN bawaan untuk model pohon. Dengan NaN bawaan, LightGBM dapat memakai informasi "tanggal kosong" dan "runtime kosong" yang tidak dimiliki LR. Versi NaN bawaan menjadi uji sensitivitas.
- Seleksi dijalankan terpisah per model dengan prosedur dan toleransi yang sama. Unit terpilih boleh berbeda.

### D.6 Tuning LightGBM (setelah fiturnya dipilih)
Random Search 20 kombinasi (`ParameterSampler`, seed 42), CV dalam 3-fold di setiap fold luar, kriteria RMSE_log:

| Parameter | Ruang |
|---|---|
| n_estimators | 100, 200, 300, 500, 800 |
| learning_rate | loguniform 0,01–0,2 |
| num_leaves | 7, 15, 31, 63 |
| min_child_samples | 10, 20, 50, 100 |
| subsample (`subsample_freq=1`) | uniform 0,6–1,0 |
| colsample_bytree | uniform 0,4–1,0 |
| reg_lambda | loguniform 0,001–10 |

Bila konfigurasi terpilih memakai seleksi, seleksi dijalankan lebih dahulu dengan parameter tetap, lalu tuning pada unit tersisa, semuanya di dalam fold luar.

### D.7 Uji sensitivitas finalis
| Kode | Uji | Dipakai untuk memutuskan? |
|---|---|---|
| L1 | Tanpa `runtime_hilang` | **Ya**, lihat F.4 langkah 5 |
| L2 | Ditambah `tanggal_hilang` | Tidak |
| L3 | LightGBM dengan NaN bawaan | Tidak |
| L4 | Temporal dalam data latih: fit ≤ 2014; nilai 2015–2018 dan ≥ 2019 | Tidak |
| L5 | Hanya film revenue ≥ 10.000 USD | Tidak |

---

## E. Metode terpilih dan alternatif

| Keputusan | Bukti | Alternatif dan alasan ditolak | Konsekuensi |
|---|---|---|---|
| 5-fold kuantil + grup | Sidik fold UTS dapat direproduksi | KFold, GroupKFold, TimeSeriesSplit (C.1) | Tidak mengukur prediksi masa depan |
| 3 seed untuk semua | LR sekitar 0,23 detik per pelatihan | 1 seed: bergantung pada fold yang sudah dilihat | 15 skor; perlu koreksi ketergantungan |
| LightGBM | 4,3 detik tuning di UTS lama | CatBoost, NGBoost, RF, Ridge (C.3) | Keunggulan di Rebuild masih hipotesis |
| B = paket penuh | Seleksi di luar fold membuat skor optimistis | Gabungkan yang lolos (C.4) | B dapat lebih buruk dari K1; itu hasil sah |
| Tambah K1-S | 3 kandidat hapus tidak ada di F0 | Hanya A–D | +1 konfigurasi per model |
| Engsel kuantil | Tahun: r² 0,0045 vs η² 0,0378 | Era manual, kuadrat, spline kubik | +6 kolom, mudah dijelaskan |
| Klip runtime P1–P99 | F2 −0,0178 (5/5) terhadap F0 | log1p: +0,0081; flag: 4/5 fold di atas K1 | Belum pernah diuji di atas K1 |
| Eliminasi per unit | Multi-hot perusahaan 162 kolom | RFE, SelectKBest, Lasso (C.6) | Komputasi terbesar ada di sini |
| Selisih berpasangan terkoreksi | SD selisih 0,001–0,023; SD antar-fold sekitar 0,03 | SD antar-fold (F.2) | Lebih peka, tetap memakai batas praktis |
| Matriks fitur sama | Tanggal kosong terkait vote_count 0 (84,3%) | NaN bawaan | LightGBM mungkin sedikit dirugikan; diuji di L3 |

---

## F. Aturan yang dikunci sebelum eksperimen

### F.1 Metrik
- **Utama:** RMSE_log, rata-rata skor fold. Sesuai dengan LR dan LightGBM yang meminimalkan galat kuadrat pada log1p.
- **Pendamping:** MAE_log dan R²_log (rata-rata per fold). Tidak dipakai untuk memutuskan; bila arahnya berlawanan dengan RMSE_log, wajib dibahas.
- **Interpretasi:** exp(MAE_log) sebagai faktor galat, dan median galat absolut USD.
- **Diagnosis:** RMSE_log latih vs CV; jumlah prediksi di atas maksimum target latih; jumlah unit dan kolom.
- R², MAE, dan RMSE dalam USD tidak dipakai memilih. MAE USD K1 di validasi 56,7 juta dan R² USD −106,34 akibat sedikit prediksi ekstrem.

### F.2 Mengapa aturan lama diganti
Aturan E.2c membandingkan selisih rata-rata dengan SD skor antar-fold. SD itu mengukur perbedaan **kesulitan fold**, padahal kesulitan ini saling menghapus ketika dua konfigurasi dinilai di fold yang sama.

Definisinya juga tidak konsisten: kode `keputusan_E4` dan `banding` memakai SD konfigurasi yang **diuji**, sedangkan Tabel 2.11 memakai SD **acuan**. **[Hitung]** Kedua definisi memberi keputusan yang sama untuk seluruh perbandingan E.4g yang diperiksa, jadi keputusan UTS tidak berubah.

### F.3 Aturan baru
Untuk 15 selisih berpasangan dengan rata-rata d̄ dan simpangan baku s, dipakai koreksi Nadeau–Bengio karena data latih antar-fold saling tumpang tindih:

`SE = s × sqrt(1/15 + 1/4)`; `batas atas 95% satu sisi = d̄ + 1,761 × SE` (df = 14)

- **Aturan 1, lebih baik:** d̄ ≤ −0,010 **dan** batas atas < 0.
- **Aturan 2, setara:** batas atas < +0,010. Untuk menerima versi yang lebih sederhana.
- Selain itu: **belum terbukti**. Bukan berarti "tidak berguna".

**Dasar angka 0,010:**
- Mengubah ambang kosakata yang bersifat arbitrer (m = 10 atau 50) menggeser RMSE_log −0,0092 dan +0,0046 **[Bukti]**. Perubahan di bawah 0,010 sebanding dengan efek pilihan teknis semacam itu.
- Dengan SD selisih 0,011 seperti pada F2, margin statistiknya sekitar 0,011 **[Hitung]**, jadi batas lebih kecil sulit dideteksi.
- Nilainya sekitar 0,5% dari RMSE_log K1.
- Tetap merupakan **pertimbangan praktis**, bukan ketetapan teori.

**Dasar 0,005 pada seleksi:** separuh dari 0,010, berlaku **kumulatif**. Toleransi 0,01 per penghapusan seperti usulan audit dapat menumpuk hingga jauh lebih besar bila banyak unit dihapus.

**Uji kewajaran [Hitung, retrospektif]:** diterapkan pada skor E.4g (5 fold, df = 4), aturan 1 meloloskan I1, I3, C2, dan K1 seperti aturan lama, serta F2. Aturan ini tetap menolak F1, F3, I2, C1, P1, dan `runtime_hilang` di atas I1. Ini hanya pemeriksaan perilaku aturan; **keputusan UTS tidak diubah**. Putusan E.2c tetap dicantumkan sebagai kolom pembanding.

### F.4 Urutan keputusan
1. **Per model, pilih fitur.** Ambil konfigurasi dengan RMSE_log terendah. Dari konfigurasi yang setara dengannya (aturan 2), pilih yang unitnya paling sedikit; bila sama, kolom paling sedikit.
2. **Tuning LightGBM.** Pakai versi tuning hanya bila memenuhi aturan 1 terhadap versi tetap.
3. **Pilih model.** LightGBM dipilih hanya bila memenuhi aturan 1 terhadap LR terbaik. Bila tidak, LR dipilih karena lebih sederhana.
4. **Bandingkan dengan K1 + LR.** Finalis harus memenuhi aturan 1, atau aturan 2 dengan unit lebih sedikit dan model tetap LR. Bila tidak, K1 dipertahankan.
5. **L1.** Bila `runtime_hilang` masih ada dan versi tanpanya setara (aturan 2), pakai versi tanpanya.
6. **Validasi, satu kali:** hanya finalis. Terkonfirmasi bila RMSE_log < 1,8500 (K1). Laporkan juga interval bootstrap berpasangan per `imdb_id` (2.000 ulangan) sebagai informasi. Bila tidak terkonfirmasi, K1 dipertahankan dan kegagalannya dilaporkan.
7. **Uji, satu kali dan bersyarat (K-2):** latih ulang pada latih + validasi, lalu nilai finalis, K1, dan B0 bersamaan. Setelah itu tidak ada perubahan model.

Pengecualian yang ditetapkan di muka, khusus K1 + klip runtime: bila d̄ ≤ 0, setara menurut aturan 2, **dan** jumlah prediksi OOF di atas maksimum target latih berkurang, FE-5 dilaporkan sebagai perbaikan **kestabilan**, bukan perbaikan akurasi. Pengecualian ini tidak mengubah pemilihan finalis.

### F.5 Larangan setelah hasil terlihat
Mengubah ambang, paket FE, unit, ruang tuning, atau seed. Penyimpangan karena kesalahan teknis dicatat bersama tanggal, alasan, serta hasil sebelum dan sesudah.

---

## G. Urutan pelaksanaan

| Tahap | Pekerjaan | Syarat lanjut |
|---|---|---|
| 0 | Salin PDF yang sudah dikumpulkan menjadi `..._ver1.pdf`; cocokkan MD5 | MD5 identik |
| 1 | Simpan F dan D.3–D.6 ke `konfigurasi_eksperimen.json`; commit sebelum ada hasil | Persetujuan kelompok |
| 2 | Buat fold seed 42, 43, 44 | Sidik seed 42 = `1bac0656a35788e9c66a1ea2e914bf49`; tidak ada grup terpecah |
| 3 | Reproduksi A dan K1 (LR, seed 42) | Sama dengan skor per fold E.4g sampai 4 desimal |
| 4 | Uji leakage: transformasi fold latih tidak berubah bila isi fold uji diganti; kolom pasca-rilis tidak ada | Semua assert lolos |
| 5 | Ukur waktu LightGBM dan seleksi dengan **target diacak** | Proyeksi seleksi ≤ 3 jam |
| 6 | A, K1, B dan uji satuan FE untuk kedua model | 15 skor per konfigurasi |
| 7 | C, K1-S, D untuk kedua model | Frekuensi pilihan unit tersimpan |
| 8 | Pilih fitur, tuning LightGBM, pilih finalis (F.4 langkah 1–4) | Keputusan tercatat |
| 9 | L1–L5, galat per kelompok, celah latih–CV | Tabel lengkap |
| 10 | Validasi satu kali | Hasil disimpan apa pun arahnya |
| 11 | Uji satu kali, bila K-2 disetujui | Tidak ada perubahan sesudahnya |
| 12 | Tulis laporan, cocokkan angka, simpan `ver2` | Setiap angka punya sel sumber |

**Beban seleksi [Hitung]:** maksimum 57 (F0) + 87 (K1) + 111 (B) = 255 pelatihan per fold luar, atau 3.825 per model untuk 15 fold. Untuk LR, proyeksinya sekitar 15 menit. Waktu LightGBM belum diketahui; tahap 5 mengukurnya. Target diacak dipakai agar pengukuran waktu tidak memperlihatkan kinerja.

**Cadangan yang ditetapkan sekarang:** bila proyeksi melewati 3 jam, C, K1-S, dan D pada LightGBM hanya memakai seed 42. Semua perbandingan yang melibatkan ketiganya lalu memakai 5 fold: `SE = s × sqrt(1/5 + 1/4)`, t = 2,132 (df = 4).

**File yang diusulkan:**
- `04_Laporan_UAS/Notebook_Milestone3_Apel.ipynb` (Bagian E; semula notebook terpisah)
- `03_Analisis_UAS/Stage_3_Eksperimen_Fitur/`: `skor_per_fold.csv`, `ringkasan_konfigurasi.csv`, `uji_berpasangan.csv`, `unit_terpilih_per_fold.csv`, `prediksi_oof.csv`, `hasil_tuning.csv`, `konfigurasi_eksperimen.json`, `gambar/`
- `requirements.txt`

`skor_per_fold.csv` memuat: model, konfigurasi, seed, fold, n_unit, n_kolom, RMSE_log_latih, RMSE_log, MAE_log, R2_log, MedAE_USD, n_prediksi_di_atas_maks, waktu_detik.

---

## H. Rencana revisi setiap bab

Bab 5–7 boleh ditulis setelah desain disetujui, karena berisi rancangan. Bab 8–10 hanya setelah hasil tersedia.

| Bab | Pertahankan | Ubah atau tambah |
|---|---|---|
| Bagian depan | Daftar isi, tabel, gambar | Tambah Project ID dan tautan GitHub; samakan Tabel 0.2 dengan isi OneDrive; pindahkan Tabel 0.1 ke lampiran |
| 1. Project Overview and Previous Findings | Masalah, tujuan, temuan | **Flowchart satu halaman di awal**, dengan warna berbeda untuk UTS dan UAS; tabel "diwarisi dari UTS / baru di UAS"; ringkas 1.3–1.4 |
| 2. Review of Previous Model Experiments | Tabel 2.2, 2.5, 2.6, 2.10 | Fokus hasil; pindahkan tuning dan audit aturan ke lampiran; koreksi pernyataan `runtime_hilang` di 2.5 |
| 3. Dataset and Feature Characteristics | Alur data, split, leakage | Tambah penjelasan stratifikasi kuantil vs `StratifiedKFold`; koreksi 3.8 (`runtime_hilang`) dan 3.10 (jumlah keywords pernah diuji sebagai kelompok tunggal di Stage 2) |
| 4. Feature Analysis | Semua temuan | Tambah **tabel fitur utama** di 4.8: utama, pendukung, lemah, berisiko |
| 5. Feature Engineering Strategy | — | Tabel D.3: alasan, sebelum/sesudah, informasi yang diharapkan; alasan FE-1 dikeluarkan |
| 6. Feature Selection Method | — | Prosedur D.4 sebagai diagram; tabel alternatif C.6 |
| 7. Experimental Design | — | Diagram data dan fold; matriks D.2; metrik; aturan F; tabel kaitan materi, termasuk SMOTE |
| 8. Comparative Feature Experimentation | — | Tabel 6 × 2, skor per fold, uji satuan FE, jumlah unit dan kolom |
| 9. Results and Discussion | — | Jawab Q1–Q5; galat per kelompok; celah latih–CV; temporal; hasil negatif |
| 10. Model Improvement Decision | — | Jalankan F.4 langkah demi langkah; jawab enam pertanyaan soal |
| 11. Limitations and Next-Stage Plan | Bahan dari 3.9 | Temporal, kualitas revenue, leakage indikator, optimisme seleksi, CatBoost |
| 12. References | [1]–[14] | Ganti judul "Daftar Pustaka"; tambah Nadeau & Bengio (2003) dan materi kuliah yang benar-benar dibaca |

**Isi tabel fitur utama Bab 4.8**, dari ablasi K1 E.5a:

| Tingkat | Fitur (kenaikan RMSE_log bila dihapus) |
|---|---|
| Utama | log_budget (+0,2012); budget_hilang (+0,1559); 3 kolom frekuensi perusahaan (+0,0294) |
| Pendukung | runtime (+0,0268); genres (+0,0190); multi-hot perusahaan (+0,0142) |
| Kecil atau belum terbukti | bahasa (+0,0115; 4/5 fold); negara (+0,0041); tahun (+0,0029); bulan (+0,0012); jumlah token (−0,0001); adult (−0,0007) |
| Berisiko | runtime_hilang (+0,0036) |

Hapus subbab "Bagian yang Belum Dikerjakan" setelah Bab 5–11 terisi. Ganti kode internal (D13, E.2c, A9r) dengan nama yang dapat dibaca.

---

## I. Risiko metodologis

| Risiko | Pencegahan |
|---|---|
| Seleksi fitur melihat fold uji | Seluruh D.4 di dalam fold luar |
| Kandidat FE berasal dari analisis seluruh data latih, termasuk fold penilaian | Paket dikunci; seed baru; validasi sebagai konfirmasi; ditulis sebagai keterbatasan. Seed baru **tidak** menghapus masalah ini sepenuhnya |
| Banyak perbandingan menghasilkan "menang" kebetulan | Batas 0,010; urutan keputusan tunggal; semua hasil dilaporkan |
| Memilih terbaik dari 12 sel membuat skor optimistis | Skor CV finalis tidak disebut performa akhir |
| Indikator kosong menjadi proksi popularitas | FE-1 keluar; modus pada FE-2; L1–L3. Pola nol pada genre, negara, dan perusahaan tetap menyimpan sebagian informasi ini |
| Perbandingan model tidak setara | Fold, matriks, dan prosedur seleksi sama; hanya LightGBM yang dituning, dan versi tetapnya ikut dilaporkan |
| Set validasi aus | Satu finalis, satu kali; riwayat pemakaian ditulis |
| Set uji terbuka terlalu dini | Syarat K-2 |
| Prediksi USD ekstrem | Klip runtime; median galat; hitung prediksi di luar rentang |
| Hasil negatif dianggap kegagalan | Dilaporkan sebagai temuan dengan analisis penyebab |
| Perbedaan versi pustaka | `requirements.txt`; reproduksi K1 sebagai syarat. Rebuild memakai dua lingkungan (scikit-learn 1.6.1 dan 1.9.1); lingkungan sekarang 1.6.1 |

---

## J. Informasi atau file yang masih dibutuhkan

1. **Teks asli soal UAS dan slide W10 47–53.** Semua syarat saat ini hanya terbaca lewat audit.
2. **Tangkapan layar feedback dan rubrik dosen.**
3. **Jawaban dosen:** apakah pengumpulan dibuka lagi, tenggatnya, dan apakah ini Milestone 3 atau laporan akhir.
4. **Project ID.**
5. **PDF yang benar-benar dikumpulkan**, untuk memastikan `ver1` sama persis.
6. **PPT W02, W03, W07, W12, W13** bila nomor slidenya akan dikutip.
7. **Struktur OneDrive saat ini.** Audit melihat struktur repository, bukan struktur pada Tabel 0.2.

Nomor 1–3 dapat mengubah cakupan. Nomor 4–7 tidak menghalangi eksperimen.

---

## K. Checklist persetujuan

- [x] **K-1** Enam konfigurasi (A, K1, B, C, K1-S, D) dan dua model.
- [x] **K-2** Set uji: dibuka sekali **hanya jika** dosen memastikan ini laporan akhir. Bila masih ada tahap berikutnya, tetap ditutup. *(Syaratnya disetujui saat rencana dikunci. Pada 23 Desember 2026 set uji dibuka atas keputusan kelompok; konfirmasi dosen tidak tercatat di dokumen ini.)*
- [x] **K-3** Paket FE-2 sampai FE-6 sesuai D.3; FE-1 hanya sensitivitas.
- [x] **K-4** Aturan baru: 0,010 untuk keputusan dan 0,005 kumulatif untuk seleksi.
- [x] **K-5** Tiga seed (42, 43, 44) untuk semua perbandingan, beserta cadangan LightGBM.
- [x] **K-6** LightGBM bawaan untuk perbandingan fitur; tuning 20 kombinasi sesudahnya.
- [x] **K-7** Matriks terimputasi yang sama untuk kedua model.
- [x] **K-8** Folder baru `Stage_3_Eksperimen_Fitur/` dan notebook eksperimen baru.
- [x] **K-9** Satu commit berisi konfigurasi terkunci **sebelum** eksperimen, sebagai bukti waktu.
- [x] **K-10** Koreksi faktual pada Bab 2.5, 3.8, dan 3.10.
- [x] **K-11** PDF lama menjadi `ver1`; hasil revisi menjadi `ver2`.

---

## Desain final yang direkomendasikan

> **Enam konfigurasi fitur (A, K1, B, C, K1-S, D) × dua model (Linear Regression, LightGBM), dinilai pada 5-fold CV berstrata kuantil dan berkelompok yang diulang dengan 3 seed. Seleksi berlangsung di dalam fold. Keputusan memakai selisih RMSE_log berpasangan dengan batas 0,010. Finalis dituning bila LightGBM, dikonfirmasi sekali di set validasi, dan diuji sekali hanya bila ini tahap akhir.**

Alasan memilih desain ini:
1. **Menjawab soal.** Original, Engineered, Selected, dan gabungannya tersedia, ditambah satu model baru.
2. **UTS dan UAS terpisah jelas.** K1 − A adalah hasil UTS; B − K1 adalah hasil UAS.
3. **Efek FE dan seleksi terpisah.** Setiap baris punya versi dengan dan tanpa seleksi.
4. **Tetap informatif walau hasilnya negatif.** Isi B tidak bergantung pada hasil, sehingga B − K1 selalu punya arti.
5. **Bebas kebocoran seleksi.** Tidak ada fitur yang dipilih dengan melihat fold penilaiannya.
6. **Aturannya sepadan dengan ukuran efek.** Aturan lama hampir pasti menolak semua kandidat; aturan baru dapat membedakan perbaikan kecil yang konsisten dari derau.
7. **Terjangkau.** Beban LR sekitar belasan menit; LightGBM diukur dahulu dan punya cadangan.

**Dugaan yang akan diuji, bukan kesimpulan [Hipotesis]:**
- Paket FE memberi perbaikan kecil pada LR.
- Pada LightGBM manfaatnya lebih kecil, karena pohon sudah menangkap pola nonlinear.
- Seleksi dapat membuang beberapa unit tanpa kerugian berarti.

Bila ketiganya terbantah, hasilnya tetap dilaporkan.
