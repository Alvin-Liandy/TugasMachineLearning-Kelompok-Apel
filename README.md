# Komparasi Algoritma ML untuk Prediksi Box Office Film — Kelompok Apel

IF2116 Pembelajaran Mesin, Universitas Mikroskil, 2026.

Anggota: Alvin Liandy (231111233), Vincent Valentino (231111923), William Zonata (231111461).

Penelitian ini memprediksi pendapatan box office film (target `log1p(revenue)`) dari atribut pra-rilis pada dataset TMDB, lalu membandingkan algoritma machine learning dengan protokol evaluasi yang setara.

## Struktur folder

| Folder | Isi |
|---|---|
| `01_UTS/01_Versi_Awal/` | Laporan (DOCX/PDF) dan notebook UTS versi awal |
| `01_UTS/02_Versi_Rebuild/` | Laporan (DOCX/PDF) dan notebook UTS versi Rebuild |
| `02_Dataset/Dataset_Mentah/` | Tempat `TMDB_movie_dataset_v11.csv` (tidak masuk git, lihat bagian Dataset) |
| `02_Dataset/Dataset_Preprocessing/` | Data antara D2, D3f, D5, D8 (dihasilkan notebook UTS Rebuild) |
| `03_Analisis_UAS/Stage_2_Feature_Analysis/` | Script analisis fitur beserta tabel dan gambar hasilnya |
| `03_Analisis_UAS/Stage_3_Eksperimen_Fitur/` | Eksperimen fitur UAS: konfigurasi terkunci, skrip, tabel hasil, dan gambar (lihat README di dalamnya) |
| `04_Laporan_UAS/` | Laporan Milestone 3 (DOCX, PDF `ver1`, `ver2`, `ver3`; yang terbaru `ver3`), `Notebook_Milestone3_Apel.ipynb` (Bab 1–4), dan `Notebook_Eksperimen_Milestone3.ipynb` (Bab 5–11) |
| `05_Dokumentasi/` | `CHANGELOG.md` dan `Rencana_Eksperimen_UAS.md` (rancangan dan aturan keputusan) |
| `requirements.txt` | Versi pustaka untuk notebook dan skrip UAS (Python 3.12) |

Folder `06_Arsip/` (draf UAS lama) hanya disimpan lokal dan tidak masuk repository.

## Dataset

Unduh *Full TMDB Movies Dataset 2024 (1M Movies)* dari Kaggle
(https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies),
lalu simpan sebagai `02_Dataset/Dataset_Mentah/TMDB_movie_dataset_v11.csv`.
File ini berukuran sekitar 637 MB sehingga tidak diunggah ke GitHub.

## Cara menjalankan

- Notebook UTS: buka dari foldernya masing-masing (path data relatif `../../02_Dataset/...`).
- Analisis Stage 2: dari folder akar, jalankan `python 03_Analisis_UAS/Stage_2_Feature_Analysis/stage2_feature_analysis.py`.
- Pustaka untuk bagian UAS: `pip install -r requirements.txt`.
- Notebook UAS, dari folder `04_Laporan_UAS/`, lalu *Restart & Run All*:
  1. `Notebook_Milestone3_Apel.ipynb`: sumber angka Bab 1–4, sekitar 15 detik.
  2. `Notebook_Eksperimen_Milestone3.ipynb`: sumber angka Bab 5–11. Melatih ulang semua konfigurasi dan tuning, sekitar 5 menit pada komputer 12 thread.
- Skrip eksperimen satu per satu: ikuti urutan di `03_Analisis_UAS/Stage_3_Eksperimen_Fitur/README.md`. `tahap10_validasi.py` sengaja menolak dijalankan ulang, karena set validasi hanya dipakai satu kali.

Riwayat perubahan struktur: lihat [`05_Dokumentasi/CHANGELOG.md`](05_Dokumentasi/CHANGELOG.md).
