"""
UAS Milestone 3 - Kelompok Apel - Stage 3: pipeline eksperimen fitur.
Semua parameter (median, modus, skala, kosakata, frekuensi, persentil, simpul engsel) dipelajari dari baris latih
yang diberikan. Hanya data split == "train" yang dimuat; baris validasi dan uji dibuang saat file dibaca.
Rancangan: konfigurasi_eksperimen.json (dikunci sebelum eksperimen).
"""
import os, json, hashlib, time
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LinearRegression
import lightgbm as lgb

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(DIR))
KONFIG = json.load(open(os.path.join(DIR, "konfigurasi_eksperimen.json"), encoding="utf-8"))
UNIT = {k: KONFIG["konfigurasi"][k]["unit"] for k in ["A", "K1", "B"]}
SEEDS = KONFIG["cv"]["seed"]
LGB_TETAP = {**KONFIG["model"]["LightGBM_tetap"], "verbosity": -1}
TOKEN = {"genres": ("genres_bersih", ", ", 1, False), "original_language": ("original_language", None, 20, True),
         "production_countries": ("production_countries_bersih", ", ", 20, True), "production_companies": ("token_perusahaan", " | ", 20, True)}
FE_UNIT = {"FE-2": ["hari_rilis"], "FE-3": ["tahun_engsel"], "FE-4": ["budget_engsel"], "FE-5": [], "FE-6": ["interaksi_budget_tahun"]}

def pisah(v, sep):
    if not isinstance(v, str) or not v.strip() or v.strip().lower() == "nan": return []
    return [v] if sep is None else [t for t in v.split(sep) if t]

def muat_latih():
    p = os.path.join(ROOT, KONFIG["data"]["D8"])
    assert hashlib.md5(open(p, "rb").read()).hexdigest() == KONFIG["data"]["md5_D8"]
    d = pd.read_csv(p, low_memory=False)
    d = d[d["split"] == "train"].reset_index(drop=True)
    assert len(d) == KONFIG["data"]["n"]["train"]
    return d

class Fitur:
    """Nilai per film yang tidak bergantung pada film lain (tanpa parameter yang dipelajari)."""
    def __init__(self, d):
        t = pd.to_datetime(d["release_date_bersih"], errors="coerce")
        self.n = len(d)
        self.num = {"log_budget": np.log1p(d["budget_bersih"].to_numpy(float)), "runtime_bersih": d["runtime_bersih"].to_numpy(float),
                    "tahun_rilis": t.dt.year.to_numpy(float)}
        self.kat = {"bulan_rilis": t.dt.month.to_numpy(float), "hari_rilis": t.dt.dayofweek.to_numpy(float)}
        self.biner = {"adult": d["adult"].astype(int).to_numpy(float), "budget_hilang": d["budget_bersih"].isna().to_numpy(float),
                      "runtime_hilang": d["runtime_bersih"].isna().to_numpy(float), "tanggal_hilang": t.isna().to_numpy(float)}
        self.tok = {}
        for k, (kol, sep, _, _) in TOKEN.items():
            s = [sorted(set(pisah(v, sep))) for v in d[kol]]
            nama = np.array(sorted({x for r in s for x in r}), dtype=object); ix = {x: i for i, x in enumerate(nama)}
            r = np.repeat(np.arange(self.n), [len(x) for x in s]); c = np.array([ix[x] for y in s for x in y], dtype=int)
            self.tok[k] = (sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(self.n, len(nama))), nama)

def modus(x):
    v, n = np.unique(x[~np.isnan(x)], return_counts=True); return v[np.argmax(n)]     # seri -> nilai terkecil (sama dgn sklearn)

def bangun(F, tr, te, unit, klip=False, nan_asli=False):
    """Matriks latih dan nilai untuk daftar unit; mengembalikan (Xtr, Xte, unit_per_kolom, nama_kolom)."""
    bl, un, nm = [], [], []
    def tambah(u, M, nama):
        M = np.asarray(M, float).reshape(F.n, -1); bl.append(M); un.extend([u] * M.shape[1]); nm.extend(nama)
    z, isi = {}, {}
    def skala(x):
        s = np.nanstd(x[tr]); return (x - np.nanmean(x[tr])) / (s if s > 0 else 1.0)
    for k, x in F.num.items():
        if k == "runtime_bersih" and klip:
            x = np.clip(x, *np.nanpercentile(x[tr], [1, 99]))
        isi[k] = x if nan_asli else np.where(np.isnan(x), np.nanmedian(x[tr]), x)
        z[k] = skala(isi[k])
        if k in unit: tambah(k, z[k], [k])
    for k in ["bulan_rilis", "hari_rilis"]:
        if k in unit:
            x = F.kat[k]; x = x if nan_asli else np.where(np.isnan(x), modus(x[tr]), x)
            kt = np.unique(x[tr][~np.isnan(x[tr])]); tambah(k, (x[:, None] == kt[None, :]), [f"{k}={int(v)}" for v in kt])
    for k in ["adult", "budget_hilang", "runtime_hilang", "tanggal_hilang"]:
        if k in unit: tambah(k, F.biner[k], [k])
    for k, (_, _, m, lain) in TOKEN.items():
        S, nama = F.tok[k]; fr = np.asarray(S[tr].sum(0)).ravel()
        if k in unit:
            v = np.flatnonzero(fr >= m); v = v[np.lexsort((nama[v].astype(str), -fr[v]))]
            M = S[:, v].toarray()
            if lain: M = np.column_stack([M, (np.asarray(S.sum(1)).ravel() - M.sum(1)) > 0])
            tambah(k, M, [f"{k}={x}" for x in nama[v]] + ([f"{k}=lainnya"] if lain else []))
        if k == "production_companies":
            nt = np.asarray(S.sum(1)).ravel(); W = S.multiply(fr[None, :]).tocsr()
            mk = np.asarray(W.max(axis=1).todense()).ravel(); rt = np.asarray(W.sum(1)).ravel() / np.maximum(nt, 1)
            for u, x in [("perusahaan_n_token", nt), ("perusahaan_log_frek_maks", np.log1p(mk)), ("perusahaan_log_frek_rata2", np.log1p(rt))]:
                if u in unit: tambah(u, x, [u])
    for u, k in [("budget_engsel", "log_budget"), ("tahun_engsel", "tahun_rilis")]:
        if u in unit:
            q = np.nanpercentile(F.num[k][tr], [25, 50, 75])
            tambah(u, np.column_stack([skala(np.maximum(0, isi[k] - a)) for a in q]), [f"{u}_P{p}" for p in (25, 50, 75)])
    if "interaksi_budget_tahun" in unit:
        i = z["log_budget"] * z["tahun_rilis"]
        tambah("interaksi_budget_tahun", i if nan_asli else np.where(F.biner["budget_hilang"] == 1, 0.0, i), ["interaksi_budget_tahun"])
    X = np.hstack(bl)
    return X[tr], X[te], np.array(un, dtype=object), nm

def fold_berstrata_berkelompok(yv, grup, n_fold=5, n_strata=10, seed=42):      # salinan persis Rebuild E.1b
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

def latih(model, X, y, param=None):
    return LinearRegression().fit(X, y) if model == "LR" else lgb.LGBMRegressor(**{**LGB_TETAP, **(param or {})}).fit(X, y)

def prediksi(m, X):
    return m.predict(X) if isinstance(m, LinearRegression) else m.booster_.predict(X)

rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))

def seleksi(F, y, grup, tr, unit, klip, model, seed, pakai_filter, nan_asli=False):
    """Filter lalu eliminasi mundur kumulatif, hanya dengan baris tr. Mengembalikan (unit_tersisa, log)."""
    unit = list(unit); log = []
    a, b = KONFIG["seleksi"]["filter"]["pasangan"]
    if pakai_filter and a in unit and b in unit:
        Xt, _, u, _ = bangun(F, tr, tr[:1], [a, b])
        rho = stats.spearmanr(Xt[:, 0], Xt[:, 1])[0]
        buang = abs(rho) > KONFIG["seleksi"]["filter"]["spearman_abs_lebih_dari"]
        log.append({"tahap": "filter", "unit": b, "nilai": rho, "dihapus": bool(buang)})
        if buang: unit.remove(b)
    fd = fold_berstrata_berkelompok(y[tr], grup[tr], KONFIG["cv"]["fold_dalam"]["n_fold"], KONFIG["cv"]["n_strata"], seed)
    D = []
    for k in range(3):
        i, j = tr[fd != k], tr[fd == k]; Xi, Xj, u, _ = bangun(F, i, j, unit, klip, nan_asli); D.append((Xi, Xj, u, y[i], y[j]))
    def skor(sisa):
        r = []
        for Xi, Xj, u, yi, yj in D:
            c = np.isin(u, list(sisa)); r.append(rmse(yj, prediksi(latih(model, Xi[:, c], yi), Xj[:, c])))
        return float(np.mean(r))
    penuh = skor(unit); batas = penuh + KONFIG["seleksi"]["toleransi_kumulatif_vs_set_lengkap"]
    naik = {u: skor([x for x in unit if x != u]) - penuh for u in unit}
    nk = {u: int((D[0][2] == u).sum()) for u in unit}
    urut = sorted(unit, key=lambda u: (round(naik[u], 4), u != "runtime_hilang", -nk[u], u))
    sisa = list(unit)
    for u in urut:
        if len(sisa) == 1: break
        s = skor([x for x in sisa if x != u]); ok = s <= batas
        log.append({"tahap": "eliminasi", "unit": u, "nilai": s - penuh, "dihapus": ok})
        if ok: sisa.remove(u)
    return sisa, log

def metrik(y, p, ytr):
    e = y - p
    return {"RMSE_log": rmse(y, p), "MAE_log": float(np.abs(e).mean()), "R2_log": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "MedAE_USD": float(np.median(np.abs(np.expm1(y) - np.expm1(p)))), "n_prediksi_di_atas_maks": int((p > ytr.max()).sum())}

DASAR = {"A": ("A", False), "K1": ("K1", False), "B": ("B", False), "C": ("A", True), "K1-S": ("K1", True), "D": ("B", True)}

def spek(konfig):
    """(unit, klip, pakai_seleksi, pakai_filter); 'K1+FE-x' = uji satuan."""
    if konfig.startswith("K1+"):
        fe = konfig[3:]; return UNIT["K1"] + FE_UNIT[fe], fe == "FE-5", False, False
    d, s = DASAR[konfig]; return list(UNIT[d]), d == "B", s, konfig != "C"

def evaluasi(F, y, grup, konfig, model, fold_luar, seed, ubah_unit=None, nan_asli=False, param=None, nama=None):
    unit0, klip, sel, filt = spek(konfig)
    if ubah_unit: unit0 = ubah_unit(unit0)
    baris, oof, lg = [], np.full(len(y), np.nan), []
    for k in np.unique(fold_luar):
        t0 = time.perf_counter(); tr, te = np.flatnonzero(fold_luar != k), np.flatnonzero(fold_luar == k); unit = unit0
        if sel:
            unit, l = seleksi(F, y, grup, tr, unit0, klip, model, seed, filt, nan_asli)
            lg += [{"konfigurasi": nama or konfig, "model": model, "seed": seed, "fold": int(k), "unit": u, "dipertahankan": u in unit} for u in unit0]
        Xt, Xe, u, _ = bangun(F, tr, te, unit, klip, nan_asli); m = latih(model, Xt, y[tr], param); p = prediksi(m, Xe); oof[te] = p
        baris.append({"model": model, "konfigurasi": nama or konfig, "seed": seed, "fold": int(k), "n_unit": len(unit), "n_kolom": Xt.shape[1],
                      "RMSE_log_latih": rmse(y[tr], prediksi(m, Xt)), **metrik(y[te], p, y[tr]), "waktu_detik": time.perf_counter() - t0})
    return baris, oof, lg

def banding(d):
    """Selisih berpasangan dengan koreksi Nadeau-Bengio. d = uji - acuan (15 atau 5 skor)."""
    d = np.asarray(d, float); n = len(d); assert n in (5, 15)
    t = {15: 1.761, 5: 2.132}[n]; s = d.std(ddof=1); ub = d.mean() + t * s * np.sqrt(1 / n + 1 / 4)
    return {"n_skor": n, "selisih": d.mean(), "sd_selisih": s, "batas_atas95": ub, "n_lebih_baik": int((d < 0).sum()),
            "lebih_baik": bool(d.mean() <= -0.010 and ub < 0), "setara": bool(ub < 0.010)}
