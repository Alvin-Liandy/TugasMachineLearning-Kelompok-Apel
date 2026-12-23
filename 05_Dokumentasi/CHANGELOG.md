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
- Project ID ditambahkan. Laporan DOCX memuat Bab 7.8 dan Lampiran D (alasan setiap keputusan dan perbandingan alternatifnya), dengan bukti dari `cek_keputusan.py`. Disimpan sebagai `ver4` (DOCX dan PDF). DOCX `ver1` sampai `ver3` juga dilengkapi.
- `Notebook_Eksperimen_Milestone3.ipynb` digabung ke `Notebook_Milestone3_Apel.ipynb` sebagai Bagian E1–E8. Rujukan di laporan DOCX disesuaikan.
- Set uji dibuka satu kali (`tahap11_uji.py`): RMSE_log model akhir 1,6756, K1 + Linear Regression 1,8304, baseline rata-rata 3,0474. Hasilnya ada di Bab 10.4 laporan dan Bagian E9 notebook.
- Versi laporan di `04_Laporan_UAS/` disusun ulang: `ver1` = laporan UTS Rebuild, `ver2` = progres Bab 1–4 (semula `ver1`), `ver3` = laporan akhir (semula `ver4`). Nomor versi pada catatan di atas memakai penomoran lama; PDF lama tetap ada di riwayat Git.
