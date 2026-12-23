"""Tahap 8b: tuning LightGBM (nested CV) pada fitur LightGBM terpilih, lalu pilih model dan finalis (F.4 langkah 2-4).
Pekerjaan dibagi per fold luar dengan 1 thread per proses; kesamaan dengan n_jobs=8 diperiksa lebih dahulu."""
from joblib import Parallel, delayed
from scipy.stats import loguniform, uniform
from sklearn.model_selection import ParameterSampler
from pipeline_fitur import *

RUANG = {"n_estimators": [100, 200, 300, 500, 800], "learning_rate": loguniform(0.01, 0.2), "num_leaves": [7, 15, 31, 63],
         "min_child_samples": [10, 20, 50, 100], "subsample": uniform(0.6, 0.4), "subsample_freq": [1],
         "colsample_bytree": uniform(0.4, 0.6), "reg_lambda": loguniform(0.001, 10)}
KANDIDAT = list(ParameterSampler(RUANG, n_iter=20, random_state=42))

def cari(F, y, g, tr, unit, klip, seed):
    fd = fold_berstrata_berkelompok(y[tr], g[tr], 3, 10, seed); S = np.zeros((20, 3))
    for k in range(3):
        i, j = tr[fd != k], tr[fd == k]; Xi, Xj, _, _ = bangun(F, i, j, unit, klip)
        for c, p in enumerate(KANDIDAT): S[c, k] = rmse(y[j], prediksi(latih("LightGBM", Xi, y[i], {**p, "n_jobs": 1}), Xj))
    return S.mean(1)

def satu(F, y, g, s, f, k, unit, klip):
    t0 = time.perf_counter(); tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
    v = cari(F, y, g, tr, unit, klip, s); b = int(v.argmin())
    Xt, Xe, _, _ = bangun(F, tr, te, unit, klip); m = latih("LightGBM", Xt, y[tr], {**KANDIDAT[b], "n_jobs": 1}); p = prediksi(m, Xe)
    m0 = latih("LightGBM", Xt, y[tr], {"n_jobs": 1})
    return {"model": "LightGBM-tuned", "konfigurasi": KF, "seed": s, "fold": k, "n_unit": len(unit), "n_kolom": Xt.shape[1], "RMSE_log_latih": rmse(y[tr], prediksi(m, Xt)),
            **metrik(y[te], p, y[tr]), "waktu_detik": time.perf_counter() - t0, "kandidat": b, "RMSE_dalam": v[b], **KANDIDAT[b], "cek_tetap_1thread": rmse(y[te], prediksi(m0, Xe))}, te, p

PIL = json.load(open(f"{DIR}/pilihan_fitur.json")); KF = PIL["LightGBM"]["terpilih"]
if __name__ == "__main__":
    d = muat_latih(); F = Fitur(d); y = d["log_revenue"].to_numpy(); g = d["imdb_id"].to_numpy()
    U = pd.read_csv(f"{DIR}/unit_terpilih_per_fold.csv"); unit0, klip, sel, _ = spek(KF); T = []
    for s in SEEDS:
        f = fold_berstrata_berkelompok(y, g, 5, 10, s)
        for k in range(5):
            q = U[(U.model == "LightGBM") & (U.konfigurasi == KF) & (U.seed == s) & (U.fold == k) & U.dipertahankan]["unit"].tolist() if sel else unit0
            T.append((s, f, k, [u for u in unit0 if u in q], klip))
    H = Parallel(n_jobs=10, verbose=5)(delayed(satu)(F, y, g, *t) for t in T)
    R = pd.DataFrame([h[0] for h in H]); A = pd.read_csv(f"{DIR}/skor_per_fold.csv").set_index(["model", "konfigurasi", "seed", "fold"])["RMSE_log"]
    tet = A.loc[("LightGBM", KF)].loc[list(zip(R.seed, R.fold))].to_numpy()
    print("beda 1 thread vs 8 thread (maks):", np.abs(tet - R["cek_tetap_1thread"]).max()); R.to_csv(f"{DIR}/hasil_tuning.csv", index=False)
    pd.concat([pd.DataFrame({"id": d["id"].to_numpy()[te], "seed": r["seed"], "fold": r["fold"], "tuned": p}) for r, te, p in H]).to_csv(f"{DIR}/prediksi_oof_tuned.csv", index=False)
    tun = R["RMSE_log"].to_numpy(); amb = lambda m, k: A.loc[(m, k)].loc[list(zip(R.seed, R.fold))].to_numpy()
    lr = PIL["LR"]["terpilih"]; out = {"fitur": PIL}
    h1 = banding(tun - tet); out["tuning_vs_tetap"] = h1; pakai = "tuned" if h1["lebih_baik"] else "tetap"; L = tun if pakai == "tuned" else tet
    h2 = banding(L - amb("LR", lr)); out["LightGBM_vs_LR"] = h2
    fin = ("LightGBM-" + pakai, KF, L) if h2["lebih_baik"] else ("LR", lr, amb("LR", lr))
    h3 = banding(fin[2] - amb("LR", "K1")) if (fin[0], fin[1]) != ("LR", "K1") else None; out["finalis_vs_K1_LR"] = h3
    Q = pd.read_csv(f"{DIR}/ringkasan_konfigurasi.csv").set_index(["model", "konfigurasi"])["n_unit"]
    lolos = h3 is not None and (h3["lebih_baik"] or (h3["setara"] and fin[0] == "LR" and Q["LR", fin[1]] < Q["LR", "K1"]))
    out["finalis"] = {"model": fin[0], "konfigurasi": fin[1]} if lolos else {"model": "LR", "konfigurasi": "K1"}
    json.dump(out, open(f"{DIR}/keputusan.json", "w"), indent=2, default=float)
    print("tuned mean", tun.mean(), tun.std(ddof=1), "latih", R.RMSE_log_latih.mean()); print(json.dumps(out, indent=1, default=float)); print(R["kandidat"].value_counts().to_dict())
