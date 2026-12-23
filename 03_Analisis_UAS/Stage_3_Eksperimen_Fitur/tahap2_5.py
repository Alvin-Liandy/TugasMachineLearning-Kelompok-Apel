"""Tahap 2-5: fold, reproduksi UTS, uji leakage, dan pengukuran waktu (target diacak)."""
from pipeline_fitur import *
d = muat_latih(); F = Fitur(d); y = d["log_revenue"].to_numpy(); g = d["imdb_id"].to_numpy()
fold = {s: fold_berstrata_berkelompok(y, g, 5, 10, s) for s in SEEDS}
sidik = lambda f: hashlib.md5(pd.DataFrame({"id": d["id"].to_numpy(), "fold": f}).to_csv(index=False, lineterminator="\n").encode()).hexdigest()
assert sidik(fold[42]) == KONFIG["cv"]["sidik_fold_seed42"]
for s, f in fold.items():
    assert pd.Series(f).groupby(g).nunique().max() == 1; print("seed", s, sidik(f), np.bincount(f))
pd.DataFrame({"id": d["id"], "imdb_id": g, **{f"fold_seed{s}": f for s, f in fold.items()}}).to_csv(f"{DIR}/fold_cv.csv", index=False)
UTS = {"A": [2.0953, 2.1234, 2.0660, 2.0377, 2.0672], "K1": [1.8899, 1.9102, 1.8446, 1.8726, 1.8472]}
for k, v in UTS.items():
    r = [b["RMSE_log"] for b in evaluasi(F, y, g, k, "LR", fold[42], 42)[0]]
    print("reproduksi", k, np.round(r, 4), "mean", round(np.mean(r), 4), "selisih maks", np.abs(np.round(r, 4) - v).max()); assert np.abs(np.round(r, 4) - v).max() < 1.01e-4
# leakage: isi fitur dan target fold nilai diacak -> matriks latih dan hasil seleksi tidak boleh berubah
assert not {"vote_count", "vote_average", "popularity"} & set(d.columns)
rng = np.random.default_rng(0)
for k in range(5):
    tr, te = np.flatnonzero(fold[42] != k), np.flatnonzero(fold[42] == k); d2 = d.copy(); pm = rng.permutation(te)
    kol = [c for c in d.columns if c not in ("id", "imdb_id", "split")]; d2.loc[te, kol] = d.loc[pm, kol].to_numpy()
    for c in ["budget_bersih", "runtime_bersih"]: d2[c] = d2[c].astype(float); d2.loc[te, c] = d2.loc[te, c] * 7 + 13
    d2["adult"] = d2["adult"].astype(bool); F2 = Fitur(d2); y2 = y.copy(); y2[te] = 0
    X1, _, u1, n1 = bangun(F, tr, te, UNIT["B"], True); X2, _, u2, n2 = bangun(F2, tr, te, UNIT["B"], True)
    assert n1 == n2 and np.allclose(X1, X2, atol=1e-12)
    if k == 0: assert seleksi(F, y, g, tr, UNIT["B"], True, "LR", 42, True)[0] == seleksi(F2, y2, g, tr, UNIT["B"], True, "LR", 42, True)[0]
print("leakage: matriks latih identik di 5 fold; seleksi identik di fold 0")
# waktu: target diacak, skor tidak ditampilkan
ya = rng.permutation(y); tr = np.flatnonzero(fold[42] != 0); tot = {}
for m in ["LR", "LightGBM"]:
    tot[m] = 0
    for k, filt in [("A", False), ("K1", True), ("B", True)]:
        t0 = time.perf_counter(); seleksi(F, ya, g, tr, UNIT[k], k == "B", m, 42, filt); w = time.perf_counter() - t0; tot[m] += w; print("waktu seleksi", m, k, round(w, 1), "detik")
    print("proyeksi", m, "15 fold:", round(tot[m] * 15 / 60, 1), "menit")
