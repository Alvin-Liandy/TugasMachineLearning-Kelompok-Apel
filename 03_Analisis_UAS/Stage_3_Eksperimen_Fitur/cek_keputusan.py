"""Pemeriksaan tambahan atas keputusan desain. Dibuat SETELAH hasil Stage 3 diketahui: hanya memeriksa, tidak mengubah model akhir
maupun aturan yang dikunci. Hanya data latih; set validasi dan set uji tidak dibaca. Parameter LightGBM tetap = model akhir."""
from joblib import Parallel, delayed
from sklearn.model_selection import KFold, GroupKFold
import pipeline_fitur as pf
from pipeline_fitur import *

FIN = json.load(open(f"{DIR}/keputusan.json"))["finalis_terkunci"]; PAR = {**FIN["hyperparameter"], "n_jobs": 1}
MODEL = {"LR_K1": ("LR", UNIT["K1"], None), "LightGBM_akhir": ("LightGBM", FIN["unit"], PAR)}

class NpRata:                                   # numpy dengan nanmedian -> nanmean, untuk uji imputasi rata-rata
    def __getattr__(self, a): return np.nanmean if a == "nanmedian" else getattr(np, a)

def satu(F, y, tr, te, nama, imput="median"):
    m, unit, par = MODEL[nama]; pf.np = NpRata() if imput == "rata-rata" else np
    try: Xt, Xe, _, _ = pf.bangun(F, tr, te, unit)
    finally: pf.np = np
    return prediksi(latih(m, Xt, y[tr], par), Xe)

if __name__ == "__main__":
    d = muat_latih(); F = Fitur(d); y = d["log_revenue"].to_numpy(); g = d["imdb_id"].to_numpy(); N = len(y); T = []
    sg = lambda k, s: fold_berstrata_berkelompok(y, g, k, 10, s)
    def sebagai_fold(sp):
        f = np.zeros(N, int)
        for k, (_, te) in enumerate(sp): f[te] = k
        return f
    skema = [(f"berstrata+berkelompok {k}-fold", s, sg(k, s)) for k in (3, 5, 10) for s in SEEDS]
    skema += [("KFold acak 5-fold", s, sebagai_fold(KFold(5, shuffle=True, random_state=s).split(y))) for s in SEEDS]
    skema += [("GroupKFold 5-fold", s, sebagai_fold(GroupKFold(5, shuffle=True, random_state=s).split(y, groups=g))) for s in SEEDS]
    for n in MODEL:
        for nm, s, f in skema:
            for k in range(f.max() + 1): T.append((dict(uji="skema", varian=nm, seed=s, fold=k, model=n), np.flatnonzero(f != k), np.flatnonzero(f == k), "median"))
        for s in SEEDS:
            f = sg(5, s)
            for k in range(5):
                tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k); T.append((dict(uji="imputasi", varian="rata-rata", seed=s, fold=k, model=n), tr, te, "rata-rata"))
                gr = np.random.default_rng(1000 * s + k).permutation(np.unique(g[tr]))
                for q in (0.5, 0.625, 0.75, 0.875):
                    T.append((dict(uji="ukuran", varian=str(q), seed=s, fold=k, model=n), tr[np.isin(g[tr], gr[:round(q * len(gr))])], te, "median"))
    t0 = time.perf_counter(); P = Parallel(n_jobs=10)(delayed(satu)(F, y, tr, te, i["model"], im) for i, tr, te, im in T); print("detik", round(time.perf_counter() - t0))
    R = pd.DataFrame([{**i, "n_latih": len(tr), "n_nilai": len(te), "RMSE_log": rmse(y[te], p), "MAE_log": np.abs(y[te] - p).mean(), "rata2_target_nilai": y[te].mean(),
                       "imdb_terpecah": len(np.intersect1d(g[tr], g[te]))} for (i, tr, te, _), p in zip(T, P)])
    a = R[(R.uji == "skema") & (R.varian == "berstrata+berkelompok 5-fold")]; L = pd.read_csv(f"{DIR}/skor_per_fold.csv"); L = L[(L.model == "LR") & (L.konfigurasi == "K1")]
    assert np.allclose(a[a.model == "LR_K1"].RMSE_log, L.RMSE_log, atol=1e-9)
    R.to_csv(f"{DIR}/cek_keputusan_per_fold.csv", index=False)
    # ketelitian skor menurut jumlah film penilaian: bootstrap prediksi out-of-fold seed 42
    o = {n: np.full(N, np.nan) for n in MODEL}
    for (i, tr, te, _), p in zip(T, P):
        if i["uji"] == "skema" and i["varian"] == "berstrata+berkelompok 5-fold" and i["seed"] == 42: o[i["model"]][te] = p
    e = {n: (y - o[n]) ** 2 for n in MODEL}; rng = np.random.default_rng(42); B = []
    for pr, n in [("60/20/20", 3307), ("70/15/15", 2480), ("80/10/10", 1654)]:
        ix = rng.integers(0, N, (4000, n)); r = {m: np.sqrt(e[m][ix].mean(1)) for m in MODEL}; z = r["LightGBM_akhir"] - r["LR_K1"]
        h = lambda v: (np.percentile(v, 97.5) - np.percentile(v, 2.5)) / 2
        B.append({"proporsi": pr, "n_nilai": n, "setengah_lebar95_RMSE_LightGBM": h(r["LightGBM_akhir"]), "setengah_lebar95_selisih": h(z), "selisih": z.mean()})
    pd.DataFrame(B).to_csv(f"{DIR}/cek_ketelitian.csv", index=False)
    # aturan dengan ambang lain dan metrik MAE, dari skor yang sudah ada
    S = pd.read_csv(f"{DIR}/skor_per_fold.csv"); TU = pd.read_csv(f"{DIR}/hasil_tuning.csv"); AK = pd.read_csv(f"{DIR}/skor_model_utama_per_fold.csv").sort_values(["seed", "fold"])["LGBM_akhir"].to_numpy()
    v = lambda m, k, c="RMSE_log": S[(S.model == m) & (S.konfigurasi == k)].sort_values(["seed", "fold"])[c].to_numpy(); tu = lambda c: TU.sort_values(["seed", "fold"])[c].to_numpy(); C = []
    for c in ("RMSE_log", "MAE_log"):
        X = {"LR: B vs K1": v("LR", "B", c) - v("LR", "K1", c), "LightGBM: K1 vs B": v("LightGBM", "K1", c) - v("LightGBM", "B", c), "Tuning vs tetap": tu(c) - v("LightGBM", "K1", c),
             "LightGBM tuning vs LR B": tu(c) - v("LR", "B", c), "LightGBM tuning vs LR K1": tu(c) - v("LR", "K1", c)}
        if c == "RMSE_log": X["Tanpa runtime_hilang vs lengkap"] = AK - tu(c)
        for n, x in X.items():
            b = banding(x)
            for t in (0.005, 0.010, 0.015, 0.020):
                C.append({"metrik": c, "perbandingan": n, "ambang": t, "selisih": b["selisih"], "batas_atas95": b["batas_atas95"], "lebih_baik": b["selisih"] <= -t and b["batas_atas95"] < 0, "setara": b["batas_atas95"] < t})
    pd.DataFrame(C).to_csv(f"{DIR}/cek_ambang_metrik.csv", index=False)
    pd.options.display.width = 220; pd.options.display.max_columns = 30
    print(R.groupby(["uji", "model", "varian"], sort=False).agg(n_latih=("n_latih", "mean"), rmse=("RMSE_log", "mean"), sd=("RMSE_log", "std"), mae=("MAE_log", "mean"), sd_target=("rata2_target_nilai", "std"), pecah=("imdb_terpecah", "sum")).round(4))
    for n in MODEL:
        x = a[a.model == n].RMSE_log.to_numpy(); U = R[(R.model == n) & (R.uji != "skema")]
        for vr, q in U.groupby("varian", sort=False): w = q.RMSE_log.to_numpy() - x; print(n, vr, "selisih vs penuh/median", w.mean().round(5), "sd", w.std(ddof=1).round(4), "lebih buruk", (w > 0).sum(), "ub", round(banding(w)["batas_atas95"], 4))
    print(pd.DataFrame(B).round(4)); print(pd.DataFrame(C).round(4).to_string())
    print(S[S.konfigurasi.isin(["A", "K1", "B", "C", "K1-S", "D"])].groupby(["model", "konfigurasi"])[["RMSE_log", "MAE_log"]].mean().round(4))
