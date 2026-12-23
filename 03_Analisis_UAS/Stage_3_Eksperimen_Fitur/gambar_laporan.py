"""Gambar untuk laporan Bab 1 dan 6-9. Diagram digambar langsung; grafik memakai CSV hasil Stage 3 (tanpa melatih model)."""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
DIR = os.path.dirname(os.path.abspath(__file__)); G = f"{DIR}/gambar"; os.makedirs(G, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BIRU, ORANYE, ABU = ("#dbe8f8", "#2a62ad"), ("#fde5d6", "#c9541a"), ("#eeeeee", "#777777")
id_ = lambda v, n=3: f"{v:.{n}f}".replace(".", ",").replace("-", "−")
def kotak(ax, x, y, w, h, t, c, fs=8.5, judul=None, gaya="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=c[0], ec=c[1], lw=1.2, ls=gaya))
    if judul:
        ax.text(x + w / 2, y + h - 1.0, judul, ha="center", va="top", fontsize=fs + .5, fontweight="bold"); ax.text(x + w / 2, y + (h - 2.6) / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.25)
    else: ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.25)
def panah(ax, a, b, t=None, dx=1): 
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.2))
    if t: ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2, t, fontsize=8, va="center", color="#333")
def kanvas(w, h, X, Y): f, ax = plt.subplots(figsize=(w, h)); ax.set(xlim=(0, X), ylim=(0, Y)); ax.axis("off"); return f, ax
def simpan(f, n): f.savefig(f"{G}/{n}", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(f)

# 1.1 flowchart seluruh proses
f, ax = kanvas(6.6, 9.2, 100, 130); ax.set_ylim(-11, 127)
L = [(BIRU, "Data mentah TMDB", "1.515.061 baris, 24 kolom"),
     (BIRU, "Pembersihan dan pembagian data", "16.537 film: 11.573 latih, 2.480 validasi, 2.484 uji"),
     (BIRU, "Fitur awal dan rekayasa fitur UTS", "Fitur asli (A, 276 kolom) → K1 (281 kolom)\nAcuan: K1 + Linear Regression, RMSE_log CV 1,8729"),
     (ORANYE, "Analisis fitur (Bab 4)", "Bentuk hubungan, nilai hilang, redundansi → kandidat fitur"),
     (ORANYE, "Rancangan dan aturan keputusan dikunci (Bab 5–7)", "Paket fitur baru, metode seleksi, fold, dan ambang ditetapkan sebelum hasil ada"),
     None,
     (ORANYE, "Pilih fitur per model, lalu tuning LightGBM (Bab 10)", "Selisih RMSE_log berpasangan pada fold yang sama"),
     (ORANYE, "Uji sensitivitas dan penetapan finalis (Bab 9–10)", "Finalis: LightGBM, K1 tanpa runtime_hilang, RMSE_log CV 1,7358"),
     (ORANYE, "Konfirmasi di set validasi, satu kali (Bab 10)", "RMSE_log 1,7206 dibandingkan dengan acuan 1,8500"),
     (ORANYE, "Evaluasi akhir di set uji, satu kali (Bab 10)", "RMSE_log 1,6756 dibandingkan dengan acuan 1,8304")]
y = 126
for i, b in enumerate(L):
    if b is None:
        h = 19; y0 = y - h; ax.add_patch(FancyBboxPatch((8, y0), 84, h, boxstyle="round,pad=0,rounding_size=1", fc="white", ec=ORANYE[1], lw=1.2))
        ax.text(50, y - 1.2, "Eksperimen: 6 konfigurasi × 2 model × 15 skor (Bab 8)", ha="center", va="top", fontsize=9, fontweight="bold")
        for j, (a, s) in enumerate([("A  Asli", "C  A + seleksi"), ("K1  Hasil UTS", "K1-S  K1 + seleksi"), ("B  K1 + fitur baru", "D  B + seleksi")]):
            kotak(ax, 11 + j * 26.7, y0 + 8.8, 24.6, 5.6, a, BIRU if j < 2 else ORANYE); kotak(ax, 11 + j * 26.7, y0 + 1.8, 24.6, 5.6, s, ORANYE)
    else:
        h = 11.2 if "\n" in b[2] else 8.6; y0 = y - h; kotak(ax, 8, y0, 84, h, b[2], b[0], judul=b[1], gaya="--" if b[0] is ABU else "-")
    if i < len(L) - 1: panah(ax, (50, y0), (50, y0 - 3.6))
    y = y0 - 3.6
for x, c, t in [(8, BIRU, "Dikerjakan pada UTS"), (40, ORANYE, "Baru pada UAS")]: kotak(ax, x, y - 1.4, 4, 2.6, "", c); ax.text(x + 5.2, y - .1, t, va="center", fontsize=8.5)
simpan(f, "L1_1_alur.png")

# 6.1 prosedur seleksi
f, ax = kanvas(6.6, 4.9, 100, 74)
S = [("Data latih satu fold luar", "Fold penilaian tidak dilihat sama sekali"), ("Bagi menjadi 3 fold dalam", "Berstrata kuantil dan berkelompok imdb_id"), ("Filter korelasi", "Bila |ρ| dua kolom frekuensi perusahaan > 0,95, kolom rata-rata dibuang"),
     ("Ukur setiap unit", "Hapus satu unit, catat kenaikan RMSE_log dalam, urutkan dari yang terkecil"), ("Eliminasi mundur kumulatif", "Unit dibuang bila RMSE_log dalam ≤ set lengkap + 0,005; bila tidak, dikembalikan"), ("Latih ulang dengan unit tersisa, nilai di fold luar", "Diulang untuk 15 fold luar dan untuk setiap model")]
y = 73
for i, (j, t) in enumerate(S): kotak(ax, 6, y - 9, 88, 9, t, ABU if i in (0, 5) else ORANYE, judul=j); y -= 12.6; i < 5 and panah(ax, (50, y + 3.6), (50, y))
simpan(f, "L6_1_seleksi.png")

# 7.1 data dan fold
f, ax = kanvas(6.8, 4.3, 100, 63)
kotak(ax, 0, 53, 69, 8, "Data latih: 11.573 film", BIRU, 9); kotak(ax, 70.5, 53, 14, 8, "Validasi\n2.480", ORANYE, 8.5); kotak(ax, 86, 53, 14, 8, "Uji\n2.484", ORANYE, 8.5)
panah(ax, (34, 53), (34, 48.5)); ax.text(36, 50.6, "5 fold × 3 seed (42, 43, 44) = 15 skor", fontsize=8.5, va="center")
for r in range(5):
    ax.text(0, 44.7 - r * 5, f"Fold {r + 1}", fontsize=8.5, va="center")
    for c in range(5): kotak(ax, 9 + c * 12, 42.6 - r * 5, 11.4, 4.2, "nilai" if c == r else "latih", ORANYE if c == r else BIRU, 8)
panah(ax, (34, 22.2), (34, 17.8)); ax.text(36, 20, "di dalam bagian latih setiap fold luar", fontsize=8.5, va="center")
kotak(ax, 0, 8, 69, 9.4, "Imputasi, kosakata, frekuensi, titik engsel, dan\nbatas klip dipelajari di sini. Seleksi dan tuning: 3 fold dalam", ABU, 8.5)
panah(ax, (77.5, 53), (77.5, 40)); ax.text(77.5, 39, "Dibuka satu kali\nuntuk finalis", ha="center", va="top", fontsize=8.5); panah(ax, (93, 53), (93, 40)); ax.text(93, 39, "Dibuka satu\nkali, terakhir", ha="center", va="top", fontsize=8.5)
simpan(f, "L7_1_fold.png")

# 8.1 enam konfigurasi
S = pd.read_csv(f"{DIR}/skor_per_fold.csv"); T = pd.read_csv(f"{DIR}/uji_berpasangan.csv"); UT = ["A", "C", "K1", "K1-S", "B", "D"]
R = S.groupby(["model", "konfigurasi"])["RMSE_log"].agg(["mean", "std"]); WR = {"LR": "#c9541a", "LightGBM": "#2a62ad"}
f, ax = plt.subplots(figsize=(6.8, 3.5)); x = np.arange(6)
for m, dx, mk in [("LR", -.1, "s"), ("LightGBM", .1, "o")]:
    q = R.loc[m].loc[UT]; ax.errorbar(x + dx, q["mean"], yerr=q["std"], fmt=mk, color=WR[m], capsize=3, ms=6, label="Linear Regression" if m == "LR" else "LightGBM (parameter tetap)")
    for a, v in zip(x + dx, q["mean"]): ax.annotate(id_(v), (a, v), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5)
ax.set(xticks=x, xlim=(-.4, 5.65), ylim=(1.68, 2.14), ylabel="RMSE_log (makin rendah makin baik)"); ax.set_xticklabels(["A\nasli", "C\nA + seleksi", "K1\nhasil UTS", "K1-S\nK1 + seleksi", "B\nK1 + fitur baru", "D\nB + seleksi"])
ax.yaxis.set_major_formatter(lambda v, p: id_(v, 2)); ax.grid(axis="y", alpha=.3); ax.legend(frameon=False, loc="upper right"); simpan(f, "L8_1_konfigurasi.png")

# 8.2 efek fitur baru
N = {"B": "Paket lengkap (B)", "K1+FE-2": "FE-2 hari rilis", "K1+FE-3": "FE-3 tahun engsel", "K1+FE-4": "FE-4 budget engsel", "K1+FE-5": "FE-5 klip runtime", "K1+FE-6": "FE-6 budget × tahun"}
f, ax = plt.subplots(figsize=(6.8, 3.2)); y = np.arange(6)[::-1]
for m, dy, mk in [("LR", .14, "s"), ("LightGBM", -.14, "o")]:
    q = T[T["pertanyaan"].str.startswith("Q1") & T["uji"].str.startswith(m + " ")].copy(); q["k"] = q["uji"].str.split(" ").str[1]; q = q.set_index("k").loc[list(N)]
    ax.errorbar(q["selisih"], y + dy, xerr=[np.zeros(6), q["batas_atas95"] - q["selisih"]], fmt=mk, color=WR[m], capsize=3, ms=6, label="Linear Regression" if m == "LR" else "LightGBM")
ax.axvline(0, color="#444", lw=1); ax.axvline(-.01, color="#444", lw=1, ls="--"); ax.text(-.0102, 5.48, "ambang −0,010", ha="right", fontsize=8); ax.set(yticks=y, ylim=(-.5, 5.8), xlabel="Selisih RMSE_log terhadap K1; garis kanan = batas atas 95%")
ax.set_yticklabels(N.values()); ax.xaxis.set_major_formatter(lambda v, p: id_(v, 3)); ax.grid(axis="x", alpha=.3); ax.legend(frameon=False, loc="lower left"); simpan(f, "L8_2_fitur_baru.png")

# 9.1 galat per kelompok
g = pd.read_csv(f"{DIR}/galat_per_kelompok.csv").set_index(["kelompok", "nilai"])
P = [("revenue (USD)", ["<10rb", "10rb-1jt", "1-10jt", "10-100jt", ">=100jt"], "Kelompok pendapatan (USD)", ["<10 rb", "10 rb–1 jt", "1–10 jt", "10–100 jt", "≥100 jt"]), ("tahun", ["<=1979", "1980an", "1990an", "2000an", "2010-14", "2015-18", ">=2019"], "Tahun rilis", ["≤1979", "1980-an", "1990-an", "2000-an", "2010–14", "2015–18", "≥2019"])]
f, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True, gridspec_kw={"width_ratios": [5, 7]})
for ax, (k, n, t, lb) in zip(axs, P):
    q = g.loc[k].loc[n]; x = np.arange(len(n)); ax.plot(x, q["RMSE_LR_K1"], "s-", color=WR["LR"], label="K1 + Linear Regression"); ax.plot(x, q["RMSE_finalis"], "o-", color=WR["LightGBM"], label="LightGBM hasil tuning (K1)")
    ax.set(xticks=x, title=t, ylim=(1, 3.8)); ax.set_xticklabels(lb, fontsize=7.5, rotation=20); ax.grid(axis="y", alpha=.3); ax.yaxis.set_major_formatter(lambda v, p: id_(v, 1))
axs[0].set_ylabel("RMSE_log"); axs[1].legend(frameon=False, loc="upper left"); f.tight_layout(); simpan(f, "L9_1_galat_kelompok.png")
