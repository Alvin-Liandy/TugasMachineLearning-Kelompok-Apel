# Stage 3 - Eksperimen fitur (Milestone 3)

Rancangan dikunci di `konfigurasi_eksperimen.json` sebelum eksperimen (commit 1096741). Tahap 2-9 hanya membaca data latih. Tahap 10 membaca set validasi satu kali. Set uji belum pernah dibaca.

Urutan menjalankan, dari folder ini:

    python tahap2_5.py                                   # fold, reproduksi UTS, uji leakage, waktu
    mkdir sementara
    python tahap6_7.py LR sementara 42 43 44             # semua konfigurasi, Linear Regression
    python tahap6_7.py LightGBM sementara 42 43 44       # semua konfigurasi, LightGBM
    python tahap8.py sementara                           # ringkasan, uji berpasangan, pilihan fitur
    python tahap8b_tuning.py                             # nested tuning dan finalis
    python tahap9.py                                     # sensitivitas L1-L5, galat per kelompok
    python tahap9b_kunci_finalis.py                      # aturan L1 dan finalis terkunci
    python tahap10_validasi.py                           # SATU KALI; menolak bila hasil_validasi.json sudah ada
    python gambar_laporan.py                             # gambar laporan dari CSV hasil

## Catatan pelaksanaan
- "Set lengkap" pada toleransi eliminasi 0,005 berarti set setelah filter korelasi.
- Kode menghapus unit terakhir dicegah (minimal satu unit tersisa); kondisi ini tidak pernah terjadi.
- Tuning dijalankan paralel dengan 1 thread per proses, bukan n_jobs = 8. Skor LightGBM tetap pada kedua cara sama (beda maksimum 2e-16).
- L1, L2, L3, dan L5 memakai hyperparameter hasil tuning fold yang sama, tanpa tuning ulang. L4 dituning ulang pada film sampai 2014.
- Cadangan LightGBM satu seed tidak dipakai: proyeksi waktu seleksi 4,6 menit.
- Set validasi dipakai pada 23 Desember 2026. Ini tahap pemakaian ketiga, setelah Rebuild E.3f dan E.4f.
- `04_Laporan_UAS/Notebook_Eksperimen_Milestone3.ipynb` melatih ulang semua konfigurasi, seleksi, tuning, dan model akhir, lalu mencocokkannya dengan CSV di folder ini. Notebook itu juga menulis `skor_model_utama_per_fold.csv` (Tabel C.1 laporan).
