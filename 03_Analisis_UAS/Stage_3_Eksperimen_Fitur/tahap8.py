"""Tahap 8a: gabungkan skor, uji berpasangan, dan pilih fitur per model (F.4 langkah 1)."""
import sys, glob
from pipeline_fitur import *
S = sys.argv[1]
gab = lambda n: pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{S}/{n}_*_4?.csv"))], ignore_index=True)
R, U, O = gab("skor"), gab("unit"), gab("oof")
assert R.groupby(["model", "konfigurasi"]).size().eq(15).all() and not O.isna().any().any()
R.to_csv(f"{DIR}/skor_per_fold.csv", index=False); U.to_csv(f"{DIR}/unit_terpilih_per_fold.csv", index=False); O.to_csv(f"{DIR}/prediksi_oof.csv", index=False)
P = R.pivot(index=["seed", "fold"], columns=["model", "konfigurasi"], values="RMSE_log")
def ringkas(R):
    q = R.groupby(["model", "konfigurasi"], sort=False).agg(RMSE_log=("RMSE_log", "mean"), SD=("RMSE_log", "std"), RMSE_log_latih=("RMSE_log_latih", "mean"), MAE_log=("MAE_log", "mean"),
        R2_log=("R2_log", "mean"), MedAE_USD=("MedAE_USD", "mean"), n_di_atas_maks=("n_prediksi_di_atas_maks", "sum"), n_unit=("n_unit", "mean"), n_kolom=("n_kolom", "mean"), detik=("waktu_detik", "mean"))
    q["RMSE_log_seed42"] = R[R.seed == 42].groupby(["model", "konfigurasi"])["RMSE_log"].mean(); return q
Q = ringkas(R); Q.to_csv(f"{DIR}/ringkasan_konfigurasi.csv")
rows = []
def uji(tanya, a, b):                     # a - b
    h = banding((P[a] - P[b]).to_numpy()); d42 = P[a].loc[42] - P[b].loc[42]
    rows.append({"pertanyaan": tanya, "uji": f"{a[0]} {a[1]}", "acuan": f"{b[0]} {b[1]}", **h, "E2c_seed42": bool((d42 < 0).all() and abs(d42.mean()) > P[a].loc[42].std())}); return h
for m in ["LR", "LightGBM"]:
    uji("FE UTS", (m, "K1"), (m, "A")); uji("Q1 paket FE UAS", (m, "B"), (m, "K1"))
    for f in KONFIG["paket_FE"]["uji_satuan"]: uji("Q1 uji satuan", (m, f"K1+{f}"), (m, "K1"))
    for a, b in [("C", "A"), ("K1-S", "K1"), ("D", "B")]: uji("Q2 seleksi", (m, a), (m, b))
    uji("gabungan (bukan efek FE)", (m, "D"), (m, "K1"))
for k in DASAR: uji("Q3 model", ("LightGBM", k), ("LR", k))
T = pd.DataFrame(rows); T.to_csv(f"{DIR}/uji_berpasangan.csv", index=False)
pilih = {}
for m in ["LR", "LightGBM"]:
    q = Q.loc[m].loc[list(DASAR)]; ter = q["RMSE_log"].idxmin()
    setara = [k for k in DASAR if k == ter or banding((P[(m, k)] - P[(m, ter)]).to_numpy())["setara"]]
    w = q.loc[setara].sort_values(["n_unit", "n_kolom"]).index[0]; pilih[m] = {"terendah": ter, "setara": setara, "terpilih": w}
json.dump(pilih, open(f"{DIR}/pilihan_fitur.json", "w"), indent=2)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(Q.round(4).to_string()); print(T.round(4).to_string()); print(json.dumps(pilih)); print((U.groupby(["model", "konfigurasi", "unit"])["dipertahankan"].sum().unstack([0, 1])).to_string())
