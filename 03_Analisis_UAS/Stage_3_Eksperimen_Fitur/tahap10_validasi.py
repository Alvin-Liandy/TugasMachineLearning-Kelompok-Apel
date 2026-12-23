"""Tahap 10: konfirmasi finalis terkunci di set validasi, SATU KALI. Skrip menolak berjalan bila hasil sudah ada.
Pembanding LR K1 sudah pernah dinilai di set ini (Rebuild E.4f: 1,8500); dihitung ulang hanya untuk bootstrap berpasangan."""
from pipeline_fitur import *
HASIL = f"{DIR}/hasil_validasi.json"
assert not os.path.exists(HASIL), "Set validasi sudah dipakai. Hasil ada di hasil_validasi.json."
FIN = json.load(open(f"{DIR}/keputusan.json"))["finalis_terkunci"]
p = os.path.join(ROOT, KONFIG["data"]["D8"]); assert hashlib.md5(open(p, "rb").read()).hexdigest() == KONFIG["data"]["md5_D8"]
d = pd.read_csv(p, low_memory=False); d = d[d["split"].isin(["train", "val"])].reset_index(drop=True)       # baris uji dibuang
tr, va = np.flatnonzero(d["split"] == "train"), np.flatnonzero(d["split"] == "val"); assert (len(tr), len(va)) == (11573, 2480)
assert not set(d["imdb_id"].iloc[tr]) & set(d["imdb_id"].iloc[va])
F = Fitur(d); y = d["log_revenue"].to_numpy(); g = d["imdb_id"].to_numpy()[va]
def nilai(model, unit, param=None):
    Xt, Xv, _, nm = bangun(F, tr, va, unit); m = latih(model, Xt, y[tr], param); q = prediksi(m, Xv)
    return q, {"n_unit": len(unit), "n_kolom": len(nm), "RMSE_log_latih": rmse(y[tr], prediksi(m, Xt)), **metrik(y[va], q, y[tr])}
qk, hk = nilai("LR", UNIT["K1"]); assert abs(hk["RMSE_log"] - 1.8500) < 5e-5, "LR K1 tidak mereproduksi Rebuild E.4f"   # diperiksa sebelum finalis dinilai
qf, hf = nilai("LightGBM", FIN["unit"], FIN["hyperparameter"]); assert hf["n_kolom"] == FIN["n_kolom_seluruh_latih"]
# bootstrap berpasangan per imdb_id
_, ix = np.unique(g, return_inverse=True); nG = ix.max() + 1; n = np.bincount(ix)
sf, sk = np.bincount(ix, (y[va] - qf) ** 2), np.bincount(ix, (y[va] - qk) ** 2); rng = np.random.default_rng(42); D = []
for _ in range(2000):
    i = rng.integers(0, nG, nG); D.append(np.sqrt(sf[i].sum() / n[i].sum()) - np.sqrt(sk[i].sum() / n[i].sum()))
H = {"finalis": hf, "LR_K1": hk, "selisih_RMSE_log": hf["RMSE_log"] - hk["RMSE_log"], "bootstrap95": list(np.percentile(D, [2.5, 97.5])),
     "ambang": 1.8500, "terkonfirmasi": bool(hf["RMSE_log"] < 1.8500), "RMSE_log_CV_finalis": FIN["RMSE_log_CV"], "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "set_uji_dibaca": False}
json.dump(H, open(HASIL, "w"), indent=2, default=float)
pd.DataFrame({"id": d["id"].to_numpy()[va], "imdb_id": g, "y": y[va], "finalis": qf, "LR_K1": qk}).to_csv(f"{DIR}/prediksi_validasi.csv", index=False)
print(json.dumps(H, indent=1, default=float))
