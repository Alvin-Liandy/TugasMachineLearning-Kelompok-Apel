# Changelog

## 2026-12-19 — Penataan ulang struktur proyek
- File dikelompokkan per tahap: `01_UTS`, `02_Dataset`, `03_Analisis_UAS`, `04_Laporan_UAS`, `05_Dokumentasi`, `06_Arsip`.
- Penggantian nama:
  - `Laporan/Notebook_Milestone1_Kelompok_Apel` → `01_UTS/01_Versi_Awal/Laporan/Notebook_UTS_Awal`
  - `Laporan/Notebook_Milestone1_Rebuild_Apel` → `01_UTS/02_Versi_Rebuild/Laporan/Notebook_UTS_Rebuild`
  - `data_antara/` → `02_Dataset/Dataset_Preprocessing/`
  - `Output UAS/stage2/` → `03_Analisis_UAS/Stage_2_Feature_Analysis/`
  - `Progress UAS/` → `04_Laporan_UAS/`
  - `Output UAS/` (sisanya) → `06_Arsip/Draf_Awal_UAS/`
- Path di kedua notebook UTS, notebook Milestone 3, dan `stage2_feature_analysis.py` disesuaikan. Output tersimpan notebook belum dijalankan ulang, sehingga teks output lama masih dapat menyebut `data_antara/`.
- `README.md` dipindahkan ke akar repository agar tampil di GitHub.
- `06_Arsip/` dikecualikan lewat `.gitignore`; arsip draf lama hanya disimpan lokal.

## 2026-12-23 — Eksperimen fitur dan laporan UAS
- `03_Analisis_UAS/Stage_3_Eksperimen_Fitur/` ditambahkan. Rancangan dikunci (commit `1096741`) sebelum hasil ada.
- Laporan Bab 5–12 ditulis (PDF `ver2`), lalu diperbaiki setelah pemeriksaan (PDF `ver3`).
- `Notebook_Eksperimen_Milestone3.ipynb` kini melatih ulang semua konfigurasi dan tuning, dan menampilkan uji leakage serta skor per fold.
- `Notebook_Milestone3_Apel.ipynb` dijalankan ulang dari awal; outputnya sama dengan sebelumnya.
