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
