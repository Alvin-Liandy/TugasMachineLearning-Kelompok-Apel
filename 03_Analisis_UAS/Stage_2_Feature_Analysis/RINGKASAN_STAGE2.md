# Stage 2 – Feature Analysis (UAS Milestone 3, Kelompok Apel)

Skrip: `stage2_feature_analysis.py` (jalankan dari folder `Progress_Milestone3`).
Data: **data latih saja** (`split == "train"`, 11.573 film) dari `D8_data_siap_bab5.csv` (MD5 `462a58f0…`) dan `D5_kosakata_encoding.json`.
Set validasi dan set uji **tidak dipakai**. Fold 5-fold sama persis dengan UTS (sidik `1bac0656…`).
Kontrol: B0 dihitung ulang = 3,0451 ± 0,0096 dan K1 = 1,8729 ± 0,0280, sama dengan UTS.

## Temuan utama
1. **Budget adalah sinyal terkuat.** log1p(budget): ρ = 0,78; MI = 0,67. Ditambah `budget_hilang`, kelompok ini sendirian menurunkan RMSE_log 0,93 dari B0 (2,1122).
2. **Perusahaan produksi adalah sinyal kedua.** Tiga kolom frekuensi (0,577) setara dengan 162 kolom multi-hot (0,566).
3. **Nilai hilang sangat informatif.** Semua penanda hilang punya Cohen's d antara −0,76 dan −1,58 (stabil di kelima fold).
   - `tanggal_hilang` (d = −1,55; n = 293) **belum terkodekan** di K1, karena tahun diimputasi median dan bulan diimputasi modus. Residual K1 untuk kelompok ini +0,30.
   - Budget hilang naik dari 23% (≤1979) menjadi 52% (≥2019). Ini sejalan dengan turunnya kinerja temporal di UTS.
4. **Nonlinearitas.**
   - Tahun rilis berbentuk U terbalik: puncaknya di 1990-an, lalu turun tajam sesudah 2015. r² = 0,004, sedangkan η² = 0,038.
   - Runtime: rata-rata target naik sampai sekitar 130 menit, lalu mendatar.
   - Residual K1 per kuintil budget berbentuk U (+0,28 / +0,03 / −0,14 / −0,16 / +0,27). Artinya, efek budget tidak sepenuhnya linear setelah dikontrol fitur lain.
   - Residual runtime: ≤ 60 menit +0,34; > 300 menit −4,85 (n = 10).
5. **Hari rilis** (belum dipakai): η² = 0,036, dua kali bulan rilis (0,017). Rabu memiliki rata-rata 15,76, sedangkan Senin dan Minggu sekitar 13,6. Residual K1: Rabu +0,22, Senin −0,26.
6. **Interaksi budget × era bersifat moderat.** Kemiringan naik dari 0,86 (≤1979) menjadi 0,99 (2015–18). Film berbudget rendah pada era terbaru jauh lebih rendah (Q1: 13,8 → 10,6).
7. **Redundansi.**
   - `log_frek_perusahaan_maks` dan `log_frek_perusahaan_rata2`: ρ = 0,974; VIF sekitar 35.
   - `negara_AS` dan `bahasa_en`: ρ = 0,75.
   - Fitur numerik lain: VIF < 3.
8. **Fitur lemah.**
   - `adult`: penurunan RMSE 0,004; lebih baik dari B0 hanya di 3 dari 5 fold.
   - `tahun_rilis` linear: penurunan 0,008.
   - `bulan_rilis`: penurunan 0,044.
9. **Keywords dan spoken_languages tetap dikeluarkan.**
   - Jumlah keywords berkorelasi kuat dengan target (ρ = 0,49) dan dengan kelengkapan entri: budget hilang 53% pada film tanpa keyword, tetapi hanya 13% pada film dengan lebih dari 15 keyword.
   - Ini indikasi proksi popularitas atau kelengkapan pascarilis (sejalan dengan D.3d di UTS), sehingga berisiko bocor.

## Kandidat untuk Stage 3 (diuji, bukan langsung dipakai)
- **FE-1** indikator `tanggal_hilang`
- **FE-2** hari rilis (one-hot) atau penanda rilis Rabu–Jumat
- **FE-3** tahun nonlinear: kelompok era atau spline tahun
- **FE-4** budget nonlinear: spline atau kuadrat log_budget
- **FE-5** runtime nonlinear: kelompok runtime atau clipping (UTS F2 konsisten tetapi kecil)
- **FE-6** interaksi log_budget × era/tahun
- **SEL-1** buang satu dari dua kolom frekuensi perusahaan yang redundan
- **SEL-2** buang fitur lemah (adult, bulan_rilis, jumlah perusahaan), diuji dengan aturan keputusan UTS
- Pola nonlinear dan interaksi mendukung pembandingan dengan model berbasis pohon (LightGBM/CatBoost), tanpa mengasumsikan hasilnya.
