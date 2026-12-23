"""Tahap 11: evaluasi akhir di set uji, SATU KALI (rencana, langkah 7). Skrip menolak berjalan bila hasil sudah ada.
Finalis terkunci, K1 + Linear Regression, dan B0 (rata-rata) dilatih pada latih + validasi, lalu dinilai bersamaan di set uji.
Ditetapkan sebelum set uji dibuka: hasil dilaporkan apa adanya; finalis dinyatakan lebih baik dari K1 bila seluruh interval
bootstrap 95% selisih RMSE_log di bawah nol; fitur, parameter, dan model tidak diubah setelahnya.
Uji coba kode tanpa set uji: python tahap11_uji.py --uji-coba (hanya data latih, tidak menulis file)."""
import sys
from pipeline_fitur import *
COBA = "--uji-coba" in sys.argv; HASIL = f"{DIR}/hasil_uji.json"
assert COBA or not os.path.exists(HASIL), "Set uji sudah dipakai. Hasil ada di hasil_uji.json."
FIN = json.load(open(f"{DIR}/keputusan.json"))["finalis_terkunci"]
p = os.path.join(ROOT, KONFIG["data"]["D8"]); assert hashlib.md5(open(p, "rb").read()).hexdigest() == KONFIG["data"]["md5_D8"]
d = pd.read_csv(p, low_memory=False)
if COBA:
    d = d[d["split"] == "train"].reset_index(drop=True); f = fold_berstrata_berkelompok(d["log_revenue"].to_numpy(), d["imdb_id"].to_numpy(), 5, 10, 42)
    tr, te = np.flatnonzero(f != 0), np.flatnonzero(f == 0)
else:
    tr, te = np.flatnonzero(d["split"].isin(["train", "val"])), np.flatnonzero(d["split"] == "test"); assert (len(tr), len(te), len(d)) == (14053, 2484, 16537)
assert not set(d["imdb_id"].iloc[tr]) & set(d["imdb_id"].iloc[te])
F = Fitur(d); y = d["log_revenue"].to_numpy(); g = d["imdb_id"].to_numpy()[te]
def nilai(model, unit, param=None):
    Xt, Xe, _, nm = bangun(F, tr, te, unit); m = latih(model, Xt, y[tr], param); q = prediksi(m, Xe)
    return q, {"n_unit": len(unit), "n_kolom": len(nm), "RMSE_log_latih": rmse(y[tr], prediksi(m, Xt)), **metrik(y[te], q, y[tr])}
Q, H = {}, {}
Q["finalis"], H["finalis"] = nilai("LightGBM", FIN["unit"], FIN["hyperparameter"])
Q["LR_K1"], H["LR_K1"] = nilai("LR", UNIT["K1"])
Q["B0"] = np.full(len(te), y[tr].mean()); H["B0"] = {"n_unit": 0, "n_kolom": 0, "RMSE_log_latih": rmse(y[tr], y[tr].mean()), **metrik(y[te], Q["B0"], y[tr])}
# bootstrap per imdb_id: interval RMSE_log setiap model dan selisih berpasangan
_, ix = np.unique(g, return_inverse=True); nG = ix.max() + 1; n = np.bincount(ix); s = {k: np.bincount(ix, (y[te] - q) ** 2) for k, q in Q.items()}
rng = np.random.default_rng(42); B = {k: [] for k in Q}
for _ in range(2000):
    i = rng.integers(0, nG, nG)
    for k in Q: B[k].append(np.sqrt(s[k][i].sum() / n[i].sum()))
B = {k: np.array(v) for k, v in B.items()}; ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
for k in Q: H[k]["RMSE_log_bootstrap95"] = ci(B[k])
H["selisih"] = {f"finalis - {k}": {"RMSE_log": H["finalis"]["RMSE_log"] - H[k]["RMSE_log"], "bootstrap95": ci(B["finalis"] - B[k])} for k in ("LR_K1", "B0")}
H.update({"finalis_lebih_baik_dari_K1": H["selisih"]["finalis - LR_K1"]["bootstrap95"][1] < 0, "n_latih": len(tr), "n_uji": len(te), "RMSE_log_CV_finalis": FIN["RMSE_log_CV"], "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "set_uji_dibaca": not COBA})
if not COBA:
    json.dump(H, open(HASIL, "x"), indent=2, default=float)
    pd.DataFrame({"id": d["id"].to_numpy()[te], "imdb_id": g, "y": y[te], **Q}).to_csv(f"{DIR}/prediksi_uji.csv", index=False)
print("UJI COBA (data latih saja)" if COBA else "HASIL SET UJI"); print(json.dumps(H, indent=1, default=float))
