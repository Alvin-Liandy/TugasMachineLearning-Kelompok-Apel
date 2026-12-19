"""
UAS Milestone 3 - Kelompok Apel
Stage 2: Feature Analysis

Semua analisis memakai DATA LATIH saja (split == "train", 11.573 film).
Set validasi dan set uji tidak dibaca untuk analisis apa pun.
Input : 02_Dataset/Dataset_Preprocessing/D8_data_siap_bab5.csv, D5_kosakata_encoding.json (tidak diubah)
Output: 03_Analisis_UAS/Stage_2_Feature_Analysis/{tabel,gambar}/ dan ringkasan_stage2.json
Jalankan dari folder akar proyek:  python 03_Analisis_UAS/Stage_2_Feature_Analysis/stage2_feature_analysis.py
"""
import os, json, hashlib, warnings
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # folder akar proyek
D8_PATH = os.path.join(ROOT, "02_Dataset", "Dataset_Preprocessing", "D8_data_siap_bab5.csv")
D5_PATH = os.path.join(ROOT, "02_Dataset", "Dataset_Preprocessing", "D5_kosakata_encoding.json")
OUT = os.path.join(ROOT, "03_Analisis_UAS", "Stage_2_Feature_Analysis")
os.makedirs(f"{OUT}/tabel", exist_ok=True); os.makedirs(f"{OUT}/gambar", exist_ok=True)

# Palet (dataviz reference palette, slot 1-3 + netral)
C1, C2, C3, NETRAL, TEKS = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888888", "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "DejaVu Sans"})
RING = {}

def catat(k, v):
    if isinstance(v, (np.integer,)): v = int(v)
    if isinstance(v, (np.floating,)): v = float(v)
    RING[k] = v; print(f"{k} = {v}")

def simpan(df, nama, index=True):
    df.to_csv(f"{OUT}/tabel/{nama}.csv", index=index, encoding="utf-8-sig")
    print(f"[tabel] {nama}.csv ({len(df)} baris)")

def simpan_gambar(nama):
    plt.savefig(f"{OUT}/gambar/{nama}.png"); plt.close("all"); print(f"[gambar] {nama}.png")

# ---------------------------------------------------------------------------
# 0. Muat dan verifikasi input (sama dengan pemeriksaan Stage 1 / notebook E.1)
# ---------------------------------------------------------------------------
md5_d8 = hashlib.md5(open(D8_PATH, "rb").read()).hexdigest()
md5_d5 = hashlib.md5(open(D5_PATH, "rb").read()).hexdigest()
DF = pd.read_csv(D8_PATH, low_memory=False)
assert md5_d8 == "462a58f064d11aec6a2d1d8d13000013", md5_d8
assert len(DF) == 16537 and DF["id"].is_unique
assert DF["split"].value_counts().to_dict() == {"train": 11573, "test": 2484, "val": 2480}
sidik = hashlib.md5(DF[["id", "split", "revenue"]].to_csv(index=False, lineterminator="\n").encode()).hexdigest()
assert sidik == "9427e7548c972acaf4848b8eec8dd293"
KOS = json.load(open(D5_PATH, encoding="utf-8"))["kolom"]
catat("input_md5_D8", md5_d8); catat("input_md5_D5", md5_d5)

TR = DF[DF["split"] == "train"].reset_index(drop=True)      # satu-satunya data yang dianalisis
y = TR["log_revenue"].to_numpy()
catat("n_latih", len(TR))

def tok(v, sep):
    return [t for t in v.split(sep) if t] if isinstance(v, str) and v.strip() and v.strip().lower() != "nan" else []

tgl = pd.to_datetime(TR["release_date_bersih"], errors="coerce")
T = pd.DataFrame({
    "log_budget": np.log1p(TR["budget_bersih"]),
    "runtime_bersih": TR["runtime_bersih"],
    "tahun_rilis": tgl.dt.year.astype(float),
    "bulan_rilis": tgl.dt.month.astype(float),
    "hari_rilis": tgl.dt.dayofweek.astype(float),
    "adult": TR["adult"].astype(int),
})
TOK = {
    "genres": TR["genres_bersih"].map(lambda v: tok(v, ", ")),
    "production_countries": TR["production_countries_bersih"].map(lambda v: tok(v, ", ")),
    "spoken_languages": TR["spoken_languages_bersih"].map(lambda v: tok(v, ", ")),
    "production_companies": TR["token_perusahaan"].map(lambda v: tok(v, " | ")),
    "keywords": TR["keywords_bersih"].map(lambda v: tok(v, ", ")),
}
for k_, s_ in TOK.items():
    T[f"n_{k_}"] = s_.map(len).astype(float)
HILANG = {
    "budget_hilang": TR["budget_bersih"].isna(), "runtime_hilang": TR["runtime_bersih"].isna(),
    "tanggal_hilang": TR["release_date_bersih"].isna(), "genres_hilang": TR["genres_bersih"].isna(),
    "countries_hilang": TR["production_countries_bersih"].isna(), "companies_hilang": TR["token_perusahaan"].isna(),
    "spoken_hilang": TR["spoken_languages_bersih"].isna(), "keywords_hilang": TR["keywords_bersih"].isna(),
}
for k_, s_ in HILANG.items():
    T[k_] = s_.astype(int)

# Frekuensi perusahaan dihitung dari data latih (analisis deskriptif; pada eksperimen dihitung ulang per fold)
frek_comp = Counter(t for ks in TOK["production_companies"] for t in set(ks))
T["log_frek_perusahaan_maks"] = TOK["production_companies"].map(lambda ks: np.log1p(max(frek_comp[t] for t in ks)) if ks else np.nan)
T["log_frek_perusahaan_rata2"] = TOK["production_companies"].map(lambda ks: np.log1p(np.mean([frek_comp[t] for t in ks])) if ks else np.nan)
T["bahasa_en"] = (TR["original_language"] == "en").astype(int)
T["negara_AS"] = TOK["production_countries"].map(lambda ks: int("United States of America" in ks))

# ---------------------------------------------------------------------------
# Fold 5-fold berstrata-berkelompok: SALINAN PERSIS fungsi notebook UTS (E.1b)
# ---------------------------------------------------------------------------
def fold_berstrata_berkelompok(yv, grup, n_fold=5, n_strata=10, seed=42):
    g = pd.DataFrame({"y": yv, "grup": grup}).groupby("grup", sort=True).agg(y=("y", "median"), n=("y", "size")).reset_index()
    g["strata"] = pd.qcut(g["y"], n_strata, labels=False, duplicates="drop")
    g["kunci"] = [hashlib.md5(f"{seed}|{x}".encode("utf-8")).hexdigest() for x in g["grup"]]
    g = g.sort_values(["strata", "kunci"], kind="mergesort")
    isi = np.zeros(n_fold, dtype=int); peta = {}
    for st, d in g.groupby("strata", sort=True):
        isi_st = np.zeros(n_fold, dtype=int)
        for gr, n in zip(d["grup"], d["n"]):
            f = min(range(n_fold), key=lambda j: (isi_st[j], isi[j], j))
            peta[gr] = f; isi_st[f] += n; isi[f] += n
    return pd.Series(grup).map(peta).to_numpy()

FOLD = fold_berstrata_berkelompok(y, TR["imdb_id"].to_numpy(), 5, 10, RANDOM_STATE)
sidik_fold = hashlib.md5(pd.DataFrame({"id": TR["id"].to_numpy(), "fold": FOLD}).to_csv(index=False, lineterminator="\n").encode()).hexdigest()
assert sidik_fold == "1bac0656a35788e9c66a1ea2e914bf49", "Fold berbeda dengan fold UTS"
catat("sidik_fold", sidik_fold)

# ===========================================================================
# 1. Inventaris fitur
# ===========================================================================
inv = [
    ("budget_bersih", "numerik", "F0 (log1p)", "Ya", TR["budget_bersih"].isna().mean()*100, TR["budget_bersih"].nunique()),
    ("runtime_bersih", "numerik", "F0", "Ya", TR["runtime_bersih"].isna().mean()*100, TR["runtime_bersih"].nunique()),
    ("release_date_bersih", "tanggal", "F0 (tahun, bulan)", "Ya", TR["release_date_bersih"].isna().mean()*100, TR["release_date_bersih"].nunique()),
    ("adult", "biner", "F0", "Ya", 0.0, TR["adult"].nunique()),
    ("original_language", "kategori tunggal", "F0 (one-hot m=20 + lainnya)", "Ya", TR["original_language"].isna().mean()*100, TR["original_language"].nunique()),
    ("genres_bersih", "multi-nilai", "F0 (multi-hot)", "Ya", HILANG["genres_hilang"].mean()*100, len(Counter(t for ks in TOK["genres"] for t in ks))),
    ("production_countries_bersih", "multi-nilai", "F0 (multi-hot m=20 + lainnya)", "Ya", HILANG["countries_hilang"].mean()*100, len(Counter(t for ks in TOK["production_countries"] for t in ks))),
    ("token_perusahaan", "multi-nilai", "F0 multi-hot + K1 frekuensi", "Ya", HILANG["companies_hilang"].mean()*100, len(frek_comp)),
    ("spoken_languages_bersih", "multi-nilai", "Tidak (uji sensitivitas UTS)", "Ya", HILANG["spoken_hilang"].mean()*100, len(Counter(t for ks in TOK["spoken_languages"] for t in ks))),
    ("keywords_bersih", "multi-nilai", "Tidak (risiko kebocoran)", "Tidak pasti", HILANG["keywords_hilang"].mean()*100, len(Counter(t for ks in TOK["keywords"] for t in ks))),
    ("flag_* (6 kolom)", "biner", "Tidak (penanda kualitas data)", "-", 0.0, 2),
    ("id, imdb_id, title", "identitas", "Tidak", "-", 0.0, TR["id"].nunique()),
]
tab_inv = pd.DataFrame(inv, columns=["kolom_D8", "tipe", "status_UTS", "tersedia_pra_rilis", "pct_hilang_latih", "n_unik_latih"])
simpan(tab_inv, "S2_01_inventaris_fitur", index=False)

# ===========================================================================
# 2. Target (konteks): log1p(revenue) pada data latih
# ===========================================================================
catat("target_mean_log", float(y.mean())); catat("target_sd_log", float(y.std(ddof=1)))
catat("target_skew_log", float(stats.skew(y))); catat("target_skew_usd", float(stats.skew(TR["revenue"])))
catat("target_pct_revenue_lt_1000", float((TR["revenue"] < 1000).mean() * 100))

# ===========================================================================
# 3. Fitur numerik dan turunan sederhana: statistik, hubungan dengan target, nonlinearitas
# ===========================================================================
NUM = ["log_budget", "runtime_bersih", "tahun_rilis", "bulan_rilis", "hari_rilis", "n_genres", "n_production_countries",
       "n_production_companies", "n_spoken_languages", "n_keywords", "log_frek_perusahaan_maks", "log_frek_perusahaan_rata2"]

def eta2_desil(x, yv, q=10):
    # correlation ratio: porsi variasi target yang dijelaskan oleh rata-rata per kelompok desil x (menangkap pola nonlinear)
    m = ~np.isnan(x)
    b = pd.qcut(pd.Series(x[m]).rank(method="first"), q, labels=False) if len(np.unique(x[m])) > q else pd.Series(x[m]).astype("category").cat.codes
    d = pd.DataFrame({"b": np.asarray(b), "y": yv[m]})
    gm = d.groupby("b")["y"].agg(["mean", "size"])
    return float(((gm["mean"] - d["y"].mean()) ** 2 * gm["size"]).sum() / ((d["y"] - d["y"].mean()) ** 2).sum())

rows = []
for c in NUM:
    x = T[c].to_numpy(dtype=float); m = ~np.isnan(x)
    rs = [stats.spearmanr(x[(FOLD == f) & m], y[(FOLD == f) & m])[0] for f in range(5)]
    mi = mutual_info_regression(x[m].reshape(-1, 1), y[m], random_state=RANDOM_STATE)[0]
    r_p = stats.pearsonr(x[m], y[m])[0]
    rows.append({"fitur": c, "n_terisi": int(m.sum()), "pct_hilang": (~m).mean() * 100, "median": np.median(x[m]),
                 "skewness": stats.skew(x[m]), "spearman_rho": stats.spearmanr(x[m], y[m])[0],
                 "rho_min_fold": min(rs), "rho_maks_fold": max(rs), "pearson_r": r_p, "r2_linear": r_p ** 2,
                 "eta2_desil": eta2_desil(x, y), "mutual_info": mi})
tab_num = pd.DataFrame(rows)
tab_num["selisih_eta2_r2"] = tab_num["eta2_desil"] - tab_num["r2_linear"]
tab_num = tab_num.sort_values("mutual_info", ascending=False)
simpan(tab_num.round(4), "S2_02_fitur_numerik_vs_target", index=False)

# Gambar: rata-rata target per desil untuk 6 fitur numerik utama
FIG_NUM = ["log_budget", "runtime_bersih", "tahun_rilis", "log_frek_perusahaan_maks", "n_production_companies", "n_keywords"]
LABEL = {"log_budget": "log1p(budget)", "runtime_bersih": "runtime (menit)", "tahun_rilis": "tahun rilis",
         "log_frek_perusahaan_maks": "log1p(frekuensi maks. perusahaan)", "n_production_companies": "jumlah perusahaan",
         "n_keywords": "jumlah keywords (tidak dipakai)"}
fig, axs = plt.subplots(2, 3, figsize=(13, 7))
for ax, c in zip(axs.ravel(), FIG_NUM):
    x = T[c].to_numpy(dtype=float); m = ~np.isnan(x)
    d = pd.DataFrame({"x": x[m], "y": y[m]})
    if c.startswith("n_"):   # fitur hitungan diskret: dikelompokkan per nilai, nilai >= P95 digabung
        cap = np.percentile(d["x"], 95); d["b"] = d["x"].clip(upper=cap)
    else:
        d["b"] = pd.qcut(d["x"].rank(method="first"), 10, labels=False)
    g = d.groupby("b").agg(x=("b" if c.startswith("n_") else "x", "median"), y=("y", "mean"), sd=("y", "std"), n=("y", "size"))
    se = 1.96 * g["sd"] / np.sqrt(g["n"])
    ax.fill_between(g["x"], g["y"] - se, g["y"] + se, color=C1, alpha=0.15, lw=0)
    ax.plot(g["x"], g["y"], color=C1, lw=2, marker="o", ms=5, label="rata-rata per desil / per nilai (±95% CI)")
    b1, b0 = np.polyfit(d["x"], d["y"], 1)
    xs = np.linspace(g["x"].min(), g["x"].max(), 50)
    ax.plot(xs, b0 + b1 * xs, color=C2, lw=1.5, ls="--", label="garis linear")
    r = tab_num.set_index("fitur").loc[c]
    ax.set_title(f"{LABEL[c]}\nρ = {r.spearman_rho:.2f} · r² = {r.r2_linear:.3f} · η² = {r.eta2_desil:.3f}")
    ax.set_xlabel(LABEL[c]); ax.set_ylabel("rata-rata log1p(revenue)")
    if c == "log_budget": ax.legend(loc="upper left")
    if not m.all(): ax.text(0.98, 0.04, f"{(~m).sum():,} hilang tidak diplot".replace(",", "."), transform=ax.transAxes, ha="right", fontsize=7, color="#666666")
fig.suptitle("Gambar S2.1 Hubungan fitur numerik dengan target (data latih, n = 11.573)", fontsize=11, x=0.01, ha="left")
plt.tight_layout(); simpan_gambar("S2_01_numerik_vs_target")

# ===========================================================================
# 4. Penanda nilai hilang: apakah kehilangan informatif terhadap target?
# ===========================================================================
rows = []
for k_ in HILANG:
    h = T[k_].to_numpy().astype(bool)
    if h.sum() == 0: continue
    a, b = y[h], y[~h]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    rs = [stats.pointbiserialr(h[FOLD == f], y[FOLD == f])[0] for f in range(5)]
    rows.append({"penanda": k_, "n_hilang": int(h.sum()), "pct_hilang": h.mean() * 100,
                 "mean_log_hilang": a.mean(), "mean_log_terisi": b.mean(), "selisih_mean": a.mean() - b.mean(),
                 "median_usd_hilang": float(np.median(TR["revenue"][h])), "median_usd_terisi": float(np.median(TR["revenue"][~h])),
                 "cohen_d": (a.mean() - b.mean()) / sp, "r_pointbiserial": stats.pointbiserialr(h, y)[0],
                 "r_min_fold": min(rs), "r_maks_fold": max(rs), "p_welch": stats.ttest_ind(a, b, equal_var=False).pvalue})
tab_hil = pd.DataFrame(rows).sort_values("cohen_d")
simpan(tab_hil.round(4), "S2_03_penanda_hilang_vs_target", index=False)

# Tren budget hilang menurut era
era = pd.cut(T["tahun_rilis"], [1900, 1979, 1989, 1999, 2009, 2014, 2018, 2030],
             labels=["≤1979", "1980an", "1990an", "2000an", "2010–14", "2015–18", "≥2019"])
tab_era = pd.DataFrame({"era": era, "budget_hilang": T["budget_hilang"], "y": y}).groupby("era", observed=True).agg(
    n=("y", "size"), pct_budget_hilang=("budget_hilang", lambda s: s.mean() * 100), mean_log_revenue=("y", "mean"))
simpan(tab_era.round(3), "S2_04_budget_hilang_per_era")

fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
t_ = tab_hil.sort_values("cohen_d")
pos = np.arange(len(t_))
axs[0].barh(pos, t_["cohen_d"], color=[C2 if v < 0 else C1 for v in t_["cohen_d"]], height=0.6)
axs[0].axvline(0, color="#444444", lw=0.8)
axs[0].set_yticks(pos, [f"{p} ({v:.1f}%)" for p, v in zip(t_["penanda"], t_["pct_hilang"])])
for p_, v_ in zip(pos, t_["cohen_d"]):
    axs[0].text(v_ + (0.02 if v_ >= 0 else -0.02), p_, f"{v_:.2f}", va="center", ha="left" if v_ >= 0 else "right", fontsize=8, color=TEKS)
axs[0].set_xlim(t_["cohen_d"].min() - 0.25, max(0.3, t_["cohen_d"].max() + 0.2))
axs[0].set(title="(a) Efek nilai hilang terhadap log1p(revenue) — Cohen's d\n(negatif = film dengan nilai hilang ber-revenue lebih rendah)", xlabel="Cohen's d (hilang − terisi)")
axs[0].grid(axis="y", visible=False)
xe = np.arange(len(tab_era))
axs[1].bar(xe, tab_era["pct_budget_hilang"], color=C1, width=0.6)
for i_, v_ in enumerate(tab_era["pct_budget_hilang"]):
    axs[1].text(i_, v_ + 1, f"{v_:.0f}%", ha="center", fontsize=8, color=TEKS)
axs[1].set_xticks(xe, tab_era.index.astype(str)); axs[1].set_ylim(0, 100)
axs[1].set(title="(b) Proporsi budget hilang per era rilis", ylabel="% film latih dengan budget hilang", xlabel="era rilis")
axs[1].grid(axis="x", visible=False)
fig.suptitle("Gambar S2.2 Penanda nilai hilang (data latih)", fontsize=11, x=0.01, ha="left")
plt.tight_layout(); simpan_gambar("S2_02_penanda_hilang")

# ===========================================================================
# 5. Fitur kategorikal / multi-nilai: efek per kategori
# ===========================================================================
def efek_token(nama, s, min_n=20, top=None):
    fr = Counter(t for ks in s for t in set(ks))
    out = []
    for t, n in fr.items():
        if n < min_n: continue
        h = s.map(lambda ks: t in ks).to_numpy()
        out.append({"kolom": nama, "kategori": t, "n_film": n, "pct_film": n / len(s) * 100,
                    "mean_log_dengan": y[h].mean(), "mean_log_tanpa": y[~h].mean(), "selisih": y[h].mean() - y[~h].mean(),
                    "r_pointbiserial": stats.pointbiserialr(h, y)[0]})
    d = pd.DataFrame(out).sort_values("n_film", ascending=False)
    return d.head(top) if top else d

tab_gen = efek_token("genres", TOK["genres"], 1)
tab_lang = efek_token("original_language", TR["original_language"].map(lambda v: [v] if isinstance(v, str) else []), 20)
tab_ctry = efek_token("production_countries", TOK["production_countries"], 20)
tab_comp = efek_token("production_companies", TOK["production_companies"], 20)
simpan(tab_gen.round(4), "S2_05_efek_genre", index=False)
simpan(tab_lang.round(4), "S2_06_efek_bahasa_asli", index=False)
simpan(tab_ctry.round(4), "S2_07_efek_negara", index=False)
simpan(tab_comp.round(4), "S2_08_efek_perusahaan_m20", index=False)

def eta2_kat(lbl, mask=None):
    # eta2 = porsi variasi target yang dijelaskan rata-rata per kategori; mask = hanya baris yang dipakai
    m = np.ones(len(y), bool) if mask is None else np.asarray(mask)
    yy = y[m]; d = pd.DataFrame({"g": np.asarray(lbl)[m], "y": yy}); gm = d.groupby("g")["y"].agg(["mean", "size"])
    return float(((gm["mean"] - yy.mean()) ** 2 * gm["size"]).sum() / ((yy - yy.mean()) ** 2).sum())
lang_top = TR["original_language"].where(TR["original_language"].map(TR["original_language"].value_counts()) >= 20, "lainnya")
ada_tgl = T["tahun_rilis"].notna().to_numpy()
gm0 = TOK["genres"].map(lambda k: k[0] if k else "kosong")
ringkas_kat = pd.DataFrame([
    {"kolom": "original_language (m=20 + lainnya)", "n_kategori_dipakai": lang_top.nunique(), "n_film": len(y), "eta2": eta2_kat(lang_top)},
    {"kolom": "bulan_rilis (tanggal terisi saja)", "n_kategori_dipakai": 12, "n_film": int(ada_tgl.sum()), "eta2": eta2_kat(T["bulan_rilis"], ada_tgl)},
    {"kolom": "hari_rilis (tanggal terisi saja)", "n_kategori_dipakai": 7, "n_film": int(ada_tgl.sum()), "eta2": eta2_kat(T["hari_rilis"], ada_tgl)},
    {"kolom": "era rilis (7 kelompok, tanggal terisi saja)", "n_kategori_dipakai": 7, "n_film": int(ada_tgl.sum()),
     "eta2": eta2_kat(pd.cut(T["tahun_rilis"], [1900, 1979, 1989, 1999, 2009, 2014, 2018, 2030], labels=False), ada_tgl)},
    {"kolom": "genre utama (token pertama; genre terisi saja)", "n_kategori_dipakai": gm0[gm0 != "kosong"].nunique(),
     "n_film": int((gm0 != "kosong").sum()), "eta2": eta2_kat(gm0, (gm0 != "kosong").to_numpy())},
    {"kolom": "negara_AS (ya/tidak)", "n_kategori_dipakai": 2, "n_film": len(y), "eta2": eta2_kat(T["negara_AS"])},
    {"kolom": "bahasa_en (ya/tidak)", "n_kategori_dipakai": 2, "n_film": len(y), "eta2": eta2_kat(T["bahasa_en"])},
])
simpan(ringkas_kat.round(4), "S2_09_eta2_kategori_tunggal", index=False)

# rata-rata target per hari dan bulan rilis (tanggal terisi)
tab_hari = pd.DataFrame({"hari": T["hari_rilis"], "y": y})[ada_tgl].groupby("hari")["y"].agg(["size", "mean"]).rename(
    index=dict(enumerate(["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"])))
tab_bulan = pd.DataFrame({"bulan": T["bulan_rilis"], "y": y})[ada_tgl].groupby("bulan")["y"].agg(["size", "mean"])
simpan(tab_hari.round(3), "S2_09b_target_per_hari_rilis"); simpan(tab_bulan.round(3), "S2_09c_target_per_bulan_rilis")

# Tumpang-tindih penanda hilang: P(kolom baris | kolom kolom hilang)
H = T[list(HILANG)].astype(bool)
co = pd.DataFrame({b: [H.loc[H[b], a].mean() * 100 for a in HILANG] for b in HILANG}, index=list(HILANG))
simpan(co.round(1), "S2_03b_tumpang_tindih_hilang_pct")   # sel (a, b) = % film dengan a hilang di antara film dengan b hilang
# Apakah informasi 'hilang' sudah terkodekan di representasi K1?
terkode = pd.DataFrame([
    ("budget_hilang", "Ya (indikator eksplisit K1)"), ("runtime_hilang", "Ya (indikator eksplisit K1)"),
    ("genres_hilang", "Ya, implisit: semua kolom multi-hot genre = 0"), ("countries_hilang", "Ya, implisit: semua kolom multi-hot negara dan 'lainnya' = 0"),
    ("companies_hilang", "Ya, implisit: multi-hot = 0 dan jumlah perusahaan = 0"),
    ("tanggal_hilang", "TIDAK: tahun diimputasi median dan bulan diimputasi modus, sehingga film tanpa tanggal tak terbedakan"),
    ("spoken_hilang", "Tidak (kolom tidak dipakai)"), ("keywords_hilang", "Tidak (kolom tidak dipakai)")],
    columns=["penanda", "terkodekan_di_K1"])
simpan(terkode.merge(tab_hil[["penanda", "n_hilang", "cohen_d"]], on="penanda"), "S2_03c_penanda_hilang_terkodekan_K1", index=False)

fig, axs = plt.subplots(1, 2, figsize=(13, 5.6))
g_ = tab_gen.sort_values("selisih")
pos = np.arange(len(g_))
axs[0].barh(pos, g_["selisih"], color=[C2 if v < 0 else C1 for v in g_["selisih"]], height=0.62)
axs[0].axvline(0, color="#444444", lw=0.8)
axs[0].set_yticks(pos, [f"{k} (n={n:,})".replace(",", ".") for k, n in zip(g_["kategori"], g_["n_film"])])
axs[0].set(title="(a) Genre: selisih rata-rata log1p(revenue)\nfilm bergenre tersebut − film lainnya", xlabel="selisih rata-rata log1p(revenue)")
axs[0].grid(axis="y", visible=False)
l_ = tab_lang.head(15).sort_values("selisih")
pos = np.arange(len(l_))
axs[1].barh(pos, l_["selisih"], color=[C2 if v < 0 else C1 for v in l_["selisih"]], height=0.62)
axs[1].axvline(0, color="#444444", lw=0.8)
axs[1].set_yticks(pos, [f"{k} (n={n:,})".replace(",", ".") for k, n in zip(l_["kategori"], l_["n_film"])])
axs[1].set(title="(b) Bahasa asli (15 terbanyak): selisih rata-rata log1p(revenue)", xlabel="selisih rata-rata log1p(revenue)")
axs[1].grid(axis="y", visible=False)
fig.suptitle("Gambar S2.3 Efek kategori terhadap target (data latih)", fontsize=11, x=0.01, ha="left")
plt.tight_layout(); simpan_gambar("S2_03_efek_kategori")

# ===========================================================================
# 6. Redundansi antarfitur (Spearman, data latih, tanpa target)
# ===========================================================================
KOR = ["log_budget", "budget_hilang", "runtime_bersih", "tahun_rilis", "n_genres", "n_production_countries", "n_production_companies",
       "log_frek_perusahaan_maks", "log_frek_perusahaan_rata2", "n_spoken_languages", "n_keywords", "negara_AS", "bahasa_en",
       "companies_hilang", "countries_hilang", "keywords_hilang"]
korr = T[KOR].corr(method="spearman")
simpan(korr.round(3), "S2_10_korelasi_spearman_antarfitur")
pairs = [(a, b, korr.loc[a, b]) for i, a in enumerate(KOR) for b in KOR[i + 1:] if abs(korr.loc[a, b]) >= 0.5]
tab_pairs = pd.DataFrame(pairs, columns=["fitur_a", "fitur_b", "spearman"]).sort_values("spearman", key=abs, ascending=False)
simpan(tab_pairs.round(3), "S2_11_pasangan_redundan_abs_ge_0_5", index=False)

# VIF fitur numerik inti (imputasi median, data latih)
VIF_COLS = ["log_budget", "budget_hilang", "runtime_bersih", "tahun_rilis", "n_genres", "n_production_countries",
            "n_production_companies", "log_frek_perusahaan_maks", "log_frek_perusahaan_rata2", "n_spoken_languages", "negara_AS", "bahasa_en"]
Xv = T[VIF_COLS].copy(); Xv = Xv.fillna(Xv.median())
Xv = (Xv - Xv.mean()) / Xv.std()
vif = {}
for c in VIF_COLS:
    o = [k for k in VIF_COLS if k != c]
    r2 = LinearRegression().fit(Xv[o], Xv[c]).score(Xv[o], Xv[c]); vif[c] = 1 / (1 - r2)
tab_vif = pd.Series(vif, name="VIF").sort_values(ascending=False).to_frame()
simpan(tab_vif.round(3), "S2_12_vif")

from matplotlib.colors import LinearSegmentedColormap
cmap_div = LinearSegmentedColormap.from_list("div", ["#c2410c", "#f6a77a", "#f2f2f2", "#8fbdf0", "#1d5fb0"])
fig, ax = plt.subplots(figsize=(10.5, 8.5))
im = ax.imshow(korr.values, cmap=cmap_div, vmin=-1, vmax=1)
ax.set_xticks(range(len(KOR)), KOR, rotation=60, ha="right"); ax.set_yticks(range(len(KOR)), KOR)
for i in range(len(KOR)):
    for j in range(len(KOR)):
        v = korr.values[i, j]
        if i != j and abs(v) >= 0.3:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.7 else TEKS)
ax.grid(False)
cb = plt.colorbar(im, ax=ax, shrink=0.75); cb.set_label("Spearman ρ")
ax.set_title("Gambar S2.4 Korelasi Spearman antarfitur (data latih; angka ditampilkan bila |ρ| ≥ 0,30)\nSel putih = tidak terdefinisi: fitur hanya terisi bila penanda hilangnya bernilai 0", loc="left", fontsize=10)
plt.tight_layout(); simpan_gambar("S2_04_korelasi_antarfitur")

# ===========================================================================
# 7. Interaksi: budget × era (apakah efek budget berubah menurut waktu?)
# ===========================================================================
d = pd.DataFrame({"lb": T["log_budget"], "era": era, "y": y}).dropna()
d["kuintil_budget"] = pd.qcut(d["lb"], 5, labels=["Q1 terendah", "Q2", "Q3", "Q4", "Q5 tertinggi"])
piv = d.pivot_table(index="era", columns="kuintil_budget", values="y", aggfunc="mean", observed=True)
pivn = d.pivot_table(index="era", columns="kuintil_budget", values="y", aggfunc="size", observed=True)
simpan(piv.round(3), "S2_13_interaksi_budget_x_era_mean")
simpan(pivn, "S2_13b_interaksi_budget_x_era_n")
slope = []
for e_, g_ in d.groupby("era", observed=True):
    b1, b0 = np.polyfit(g_["lb"], g_["y"], 1); slope.append({"era": str(e_), "n": len(g_), "kemiringan_log_budget": b1, "intersep": b0})
tab_slope = pd.DataFrame(slope)
simpan(tab_slope.round(4), "S2_14_kemiringan_budget_per_era", index=False)

# kemiringan log_budget menurut kelompok genre utama (interaksi budget × genre)
gm_ = TOK["genres"].map(lambda k: k[0] if k else "kosong")
slope_g = []
for g0 in tab_gen.sort_values("n_film", ascending=False)["kategori"].head(10):
    m_ = (gm_ == g0).to_numpy() & ~np.isnan(T["log_budget"].to_numpy())
    if m_.sum() >= 100:
        b1, _ = np.polyfit(T["log_budget"].to_numpy()[m_], y[m_], 1); slope_g.append({"genre_utama": g0, "n_budget_terisi": int(m_.sum()), "kemiringan_log_budget": b1})
simpan(pd.DataFrame(slope_g).round(4), "S2_15_kemiringan_budget_per_genre_utama", index=False)

cmap_seq = LinearSegmentedColormap.from_list("seq", ["#e8f1fc", "#8fbdf0", "#257de0", "#123f73"])
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
im = axs[0].imshow(piv.values, cmap=cmap_seq, aspect="auto")
axs[0].set_xticks(range(piv.shape[1]), piv.columns); axs[0].set_yticks(range(piv.shape[0]), piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        if not np.isnan(v):
            axs[0].text(j, i, f"{v:.1f}\n(n={pivn.values[i, j]})", ha="center", va="center", fontsize=7,
                        color="white" if v > np.nanpercentile(piv.values, 60) else TEKS)
axs[0].grid(False); plt.colorbar(im, ax=axs[0], shrink=0.85).set_label("rata-rata log1p(revenue)")
axs[0].set(title="(a) Rata-rata log1p(revenue) per kuintil budget × era", xlabel="kuintil log1p(budget)", ylabel="era rilis")
xe = np.arange(len(tab_slope))
axs[1].bar(xe, tab_slope["kemiringan_log_budget"], color=C1, width=0.6)
for i_, v_ in enumerate(tab_slope["kemiringan_log_budget"]):
    axs[1].text(i_, v_ + 0.02, f"{v_:.2f}", ha="center", fontsize=8, color=TEKS)
axs[1].set_xticks(xe, tab_slope["era"]); axs[1].grid(axis="x", visible=False)
axs[1].set(title="(b) Kemiringan log1p(revenue) terhadap log1p(budget) per era", ylabel="kemiringan (elastisitas)", xlabel="era rilis")
fig.suptitle("Gambar S2.5 Interaksi budget × era rilis (film latih dengan budget terisi)", fontsize=11, x=0.01, ha="left")
plt.tight_layout(); simpan_gambar("S2_05_interaksi_budget_era")

# ===========================================================================
# 8. Daya prediksi per kelompok fitur: Linear Regression HANYA dengan satu kelompok,
#    5-fold CV yang sama dengan UTS (semua parameter praproses di-fit di fold latih)
# ===========================================================================
class MultiHot(BaseEstimator, TransformerMixin):
    def __init__(self, min_frek=20, lainnya=True): self.min_frek, self.lainnya = min_frek, lainnya
    def fit(self, X, y=None):
        fr = Counter(t for ks in X.iloc[:, 0] for t in set(ks))
        self.kos_ = {t: i for i, (t, n) in enumerate(sorted(fr.items(), key=lambda kv: (-kv[1], kv[0]))) if n >= self.min_frek}
        self.kos_ = {t: i for i, t in enumerate(self.kos_)}
        return self
    def transform(self, X):
        M = np.zeros((len(X), len(self.kos_) + int(self.lainnya)))
        for r, ks in enumerate(X.iloc[:, 0]):
            for t in ks:
                j = self.kos_.get(t)
                if j is not None: M[r, j] = 1
                elif self.lainnya: M[r, -1] = 1
        return M

class FrekuensiToken(BaseEstimator, TransformerMixin):
    # jumlah token, log1p(frek maks), log1p(rata-rata frek); frekuensi dari data fit saja, token baru = 0
    def fit(self, X, y=None):
        self.fr_ = Counter(t for ks in X.iloc[:, 0] for t in set(ks)); return self
    def transform(self, X):
        out = []
        for ks in X.iloc[:, 0]:
            f = [self.fr_.get(t, 0) for t in ks]
            out.append([len(ks), np.log1p(max(f)) if f else 0.0, np.log1p(np.mean(f)) if f else 0.0])
        return np.array(out, dtype=float)

XB = T.copy()
XB["genres"] = TOK["genres"]; XB["production_countries"] = TOK["production_countries"]
XB["production_companies"] = TOK["production_companies"]; XB["spoken_languages"] = TOK["spoken_languages"]
XB["keywords"] = TOK["keywords"]; XB["original_language"] = TR["original_language"].map(lambda v: [v] if isinstance(v, str) else [])
num_pipe = lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sk", StandardScaler())])
BLOK = {
    "log_budget": [("n", num_pipe(), ["log_budget"])],
    "budget_hilang": [("p", "passthrough", ["budget_hilang"])],
    "log_budget + budget_hilang": [("n", num_pipe(), ["log_budget"]), ("p", "passthrough", ["budget_hilang"])],
    "runtime_bersih + runtime_hilang": [("n", num_pipe(), ["runtime_bersih"]), ("p", "passthrough", ["runtime_hilang"])],
    "tahun_rilis": [("n", num_pipe(), ["tahun_rilis"])],
    "bulan_rilis (one-hot)": [("b", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), ["bulan_rilis"])],
    "adult": [("p", "passthrough", ["adult"])],
    "genres (multi-hot)": [("g", MultiHot(1, False), ["genres"])],
    "original_language (m=20)": [("l", MultiHot(20, True), ["original_language"])],
    "production_countries (m=20)": [("c", MultiHot(20, True), ["production_countries"])],
    "production_companies multi-hot (m=20)": [("c", MultiHot(20, True), ["production_companies"])],
    "production_companies frekuensi (3 kolom)": [("f", FrekuensiToken(), ["production_companies"])],
    "spoken_languages (m=20) [tidak dipakai]": [("s", MultiHot(20, True), ["spoken_languages"])],
    "keywords jumlah [tidak dipakai]": [("k", num_pipe(), ["n_keywords"])],
}

def cv_blok(spec):
    rm = []
    for f in range(5):
        a, b = FOLD != f, FOLD == f
        mdl = Pipeline([("pra", ColumnTransformer(spec, remainder="drop")), ("lr", LinearRegression())])
        mdl.fit(XB[a], y[a]); p = mdl.predict(XB[b])
        rm.append(np.sqrt(np.mean((y[b] - p) ** 2)))
    return np.array(rm)

rmse_b0 = np.array([np.sqrt(np.mean((y[FOLD == f] - y[FOLD != f].mean()) ** 2)) for f in range(5)])
catat("B0_RMSE_log_cv_cek", f"{rmse_b0.mean():.4f} ± {rmse_b0.std(ddof=1):.4f}")
rows = []
for nama, spec in BLOK.items():
    r = cv_blok(spec)
    rows.append({"kelompok_fitur": nama, "RMSE_log_mean": r.mean(), "RMSE_log_sd": r.std(ddof=1),
                 "penurunan_vs_B0": rmse_b0.mean() - r.mean(), "R2_log_approx": 1 - (r ** 2).mean() / (rmse_b0 ** 2).mean(),
                 "n_fold_lebih_baik_dari_B0": int((r < rmse_b0).sum())})
tab_blok = pd.DataFrame(rows).sort_values("RMSE_log_mean")
simpan(tab_blok.round(4), "S2_16_daya_prediksi_per_kelompok", index=False)

fig, ax = plt.subplots(figsize=(10, 6))
t_ = tab_blok.sort_values("penurunan_vs_B0")
pos = np.arange(len(t_))
cols = [NETRAL if "tidak dipakai" in k else C1 for k in t_["kelompok_fitur"]]
ax.barh(pos, t_["penurunan_vs_B0"], xerr=t_["RMSE_log_sd"], color=cols, height=0.62, error_kw={"lw": 0.8, "capsize": 2, "ecolor": "#555555"})
for p_, v_, sd_ in zip(pos, t_["penurunan_vs_B0"], t_["RMSE_log_sd"]):
    ax.text(v_ + sd_ + 0.015, p_, f"{v_:.3f}", va="center", fontsize=8, color=TEKS)
ax.set_yticks(pos, t_["kelompok_fitur"]); ax.grid(axis="y", visible=False)
ax.set(xlabel="penurunan RMSE_log terhadap B0 (3,0451) — makin panjang makin informatif",
       title="Gambar S2.6 Daya prediksi tiap kelompok fitur bila dipakai sendirian\n(Linear Regression, 5-fold CV data latih yang sama dengan UTS; abu-abu = kandidat yang tidak dipakai)")
ax.title.set_ha("left"); ax.title.set_x(0)
plt.tight_layout(); simpan_gambar("S2_06_daya_prediksi_per_kelompok")

# ===========================================================================
# 9. Indikasi keywords sebagai proksi kelengkapan/popularitas entri
# ===========================================================================
kw = pd.DataFrame({"n_kw": T["n_keywords"], "y": y, "budget_hilang": T["budget_hilang"]})
kw["kelompok_n_keywords"] = pd.cut(kw["n_kw"], [-1, 0, 3, 7, 15, 1000], labels=["0", "1–3", "4–7", "8–15", ">15"])
tab_kw = kw.groupby("kelompok_n_keywords", observed=True).agg(n=("y", "size"), mean_log_revenue=("y", "mean"),
                                                             pct_budget_hilang=("budget_hilang", lambda s: s.mean() * 100))
simpan(tab_kw.round(3), "S2_17_keywords_sebagai_proksi")

# ===========================================================================
# 10. Residual out-of-fold K1: pola apa yang BELUM ditangkap model terbaik UTS?
# ===========================================================================
def spec_K1():
    return [("num", num_pipe(), ["log_budget", "runtime_bersih", "tahun_rilis"]),
            ("bulan", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), ["bulan_rilis"]),
            ("adult", "passthrough", ["adult"]),
            ("genres", MultiHot(1, False), ["genres"]), ("lang", MultiHot(20, True), ["original_language"]),
            ("ctry", MultiHot(20, True), ["production_countries"]), ("comp", MultiHot(20, True), ["production_companies"]),
            ("ind", "passthrough", ["budget_hilang", "runtime_hilang"]), ("frek", FrekuensiToken(), ["production_companies"])]
oof = np.zeros(len(y)); rm_k1 = []
for f in range(5):
    a, b = FOLD != f, FOLD == f
    mdl = Pipeline([("pra", ColumnTransformer(spec_K1(), remainder="drop")), ("lr", LinearRegression())]).fit(XB[a], y[a])
    oof[b] = mdl.predict(XB[b]); rm_k1.append(np.sqrt(np.mean((y[b] - oof[b]) ** 2)))
rm_k1 = np.array(rm_k1)
catat("K1_RMSE_log_cv_ulang", f"{rm_k1.mean():.4f} ± {rm_k1.std(ddof=1):.4f}")
assert abs(rm_k1.mean() - 1.8729) < 5e-4, "Implementasi K1 berbeda dengan UTS"
res = y - oof
catat("K1_mean_residual_oof", float(res.mean()))
RES = pd.DataFrame({"residual": res, "prediksi": oof, "y": y})
# ρ residual vs kandidat fitur (termasuk yang belum ada di K1)
cand = {"log_budget": T["log_budget"], "runtime_bersih": T["runtime_bersih"], "tahun_rilis": T["tahun_rilis"],
        "hari_rilis": T["hari_rilis"], "n_genres": T["n_genres"], "n_production_countries": T["n_production_countries"],
        "n_production_companies": T["n_production_companies"], "n_spoken_languages": T["n_spoken_languages"],
        "n_keywords": T["n_keywords"], "tanggal_hilang": T["tanggal_hilang"], "spoken_hilang": T["spoken_hilang"],
        "keywords_hilang": T["keywords_hilang"], "negara_AS": T["negara_AS"], "prediksi_K1": pd.Series(oof)}
rr = []
for k_, s_ in cand.items():
    x = s_.to_numpy(dtype=float); m = ~np.isnan(x)
    rr.append({"fitur": k_, "n": int(m.sum()), "spearman_residual": stats.spearmanr(x[m], res[m])[0],
               "di_K1": k_ in ["log_budget", "runtime_bersih", "tahun_rilis", "n_production_companies", "prediksi_K1"]})
tab_rr = pd.DataFrame(rr).sort_values("spearman_residual", key=abs, ascending=False)
simpan(tab_rr.round(4), "S2_18_korelasi_residual_K1_vs_fitur", index=False)
# residual rata-rata per kelompok
grp = {
    "tanggal_hilang": T["tanggal_hilang"].map({0: "tanggal terisi", 1: "tanggal hilang"}),
    "era": era.astype(str),
    "kuintil log_budget (terisi)": pd.qcut(T["log_budget"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"]).astype(str).replace("nan", "budget hilang"),
    "kelompok prediksi K1": pd.qcut(pd.Series(oof), 5, labels=["P1 terendah", "P2", "P3", "P4", "P5 tertinggi"]).astype(str),
    "runtime": pd.cut(T["runtime_bersih"], [0, 60, 90, 120, 180, 300, 2000], labels=["≤60", "61–90", "91–120", "121–180", "181–300", ">300"]).astype(str).replace("nan", "runtime hilang"),
    "hari_rilis": T["hari_rilis"].map(dict(enumerate(["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]))).fillna("tanggal hilang"),
}
gr = []
for gname, lab in grp.items():
    for lv, d_ in RES.groupby(lab.to_numpy()):
        gr.append({"pengelompokan": gname, "kelompok": lv, "n": len(d_), "mean_residual": d_["residual"].mean(),
                   "RMSE_log_kelompok": np.sqrt((d_["residual"] ** 2).mean())})
tab_gr = pd.DataFrame(gr)
simpan(tab_gr.round(4), "S2_19_residual_K1_per_kelompok", index=False)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.1, 1, 1]})
hb = axs[0].hexbin(oof, y, gridsize=45, cmap=cmap_seq, mincnt=1, bins="log")
lim = [min(oof.min(), y.min()), max(oof.max(), y.max())]
axs[0].plot(lim, lim, color=C2, lw=1.2, ls="--", label="prediksi = aktual"); axs[0].legend(loc="upper left")
axs[0].set(title=f"(a) K1 out-of-fold: aktual vs prediksi\nRMSE_log CV = {rm_k1.mean():.4f}", xlabel="prediksi log1p(revenue)", ylabel="aktual log1p(revenue)")
axs[0].grid(False); plt.colorbar(hb, ax=axs[0], shrink=0.85).set_label("jumlah film (skala log)")
for ax, gname in zip(axs[1:], ["kelompok prediksi K1", "era"]):
    t_ = tab_gr[tab_gr["pengelompokan"] == gname]
    if gname == "era":
        t_ = t_.set_index("kelompok").reindex(["≤1979", "1980an", "1990an", "2000an", "2010–14", "2015–18", "≥2019", "nan"]).dropna().reset_index()
        t_["kelompok"] = t_["kelompok"].replace("nan", "tanpa tanggal")
    xe = np.arange(len(t_))
    ax.bar(xe, t_["mean_residual"], color=[C2 if v < 0 else C1 for v in t_["mean_residual"]], width=0.6)
    ax.axhline(0, color="#444444", lw=0.8)
    for i_, (v_, n_) in enumerate(zip(t_["mean_residual"], t_["n"])):
        ax.text(i_, v_ + (0.05 if v_ >= 0 else -0.05), f"{v_:+.2f}\n(n={n_:,})".replace(",", "."), ha="center", va="bottom" if v_ >= 0 else "top", fontsize=7, color=TEKS)
    ax.set_xticks(xe, t_["kelompok"], rotation=30, ha="right"); ax.grid(axis="x", visible=False)
    ax.set(ylabel="rata-rata residual (aktual − prediksi)", title=f"({'b' if gname != 'era' else 'c'}) Rata-rata residual K1 per {gname}")
    ax.margins(y=0.25)
fig.suptitle("Gambar S2.7 Residual out-of-fold K1 (data latih) — pola yang belum ditangkap model linear", fontsize=11, x=0.01, ha="left")
plt.tight_layout(); simpan_gambar("S2_07_residual_K1")

json.dump(RING, open(f"{OUT}/ringkasan_stage2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
print("Selesai. Set validasi dan set uji tidak dipakai.")
