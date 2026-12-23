"""Tahap 9: sensitivitas L1-L5 dan diagnosis finalis. Acuan pembanding: LR K1.
Bila finalis memakai tuning, L1, L2, L3, L5 memakai hyperparameter fold yang sama (tidak dituning ulang); L4 dituning ulang pada film <= 2014."""
from tahap8b_tuning import *
K = json.load(open(f"{DIR}/keputusan.json")); MF, KFG = K["finalis"]["model"], K["finalis"]["konfigurasi"]
assert not spek(KFG)[2] or not MF.startswith("LightGBM"), "Finalis berseleksi: skrip perlu diperluas"
d = muat_latih(); F = Fitur(d); y = d["log_revenue"].to_numpy(); g = d["imdb_id"].to_numpy(); m0 = "LR" if MF == "LR" else "LightGBM"
fold = {s: fold_berstrata_berkelompok(y, g, 5, 10, s) for s in SEEDS}
TN = pd.read_csv(f"{DIR}/hasil_tuning.csv").set_index(["seed", "fold"])["kandidat"]
par = lambda s, k: {**KANDIDAT[int(TN[s, k])]} if MF == "LightGBM-tuned" else None
def cv(konfig, model, ubah=None, nan_asli=False, sub=None, pakai_par=True):
    u, klip, _, _ = spek(konfig); u = ubah(u) if ubah else u; R = []; sub = np.ones(len(y), bool) if sub is None else sub; O = {}
    for s in SEEDS:
        o = np.full(len(y), np.nan)
        for k in range(5):
            tr, te = np.flatnonzero((fold[s] != k) & sub), np.flatnonzero((fold[s] == k) & sub); Xt, Xe, _, _ = bangun(F, tr, te, u, klip, nan_asli)
            p = prediksi(latih(model, Xt, y[tr], par(s, k) if pakai_par and model != "LR" else None), Xe); o[te] = p; R.append(rmse(y[te], p))
        O[s] = o
    return np.array(R), O
dasar, OF = cv(KFG, m0); lr, OL = cv("K1", "LR")
asli = pd.read_csv(f"{DIR}/{'hasil_tuning' if MF == 'LightGBM-tuned' else 'skor_per_fold'}.csv")
if MF != "LightGBM-tuned": asli = asli[(asli.model == m0) & (asli.konfigurasi == KFG)]
assert np.abs(asli.sort_values(["seed", "fold"])["RMSE_log"].to_numpy() - dasar).max() < 1e-6, "finalis tidak tereproduksi"
B = [{"kode": "finalis", "uji": f"{MF} {KFG}", "RMSE_log": dasar.mean(), "SD": dasar.std(ddof=1)}]
def catat(kode, uji, r): B.append({"kode": kode, "uji": uji, "RMSE_log": r.mean(), "SD": r.std(ddof=1), **banding(r - dasar)})
if "runtime_hilang" in spek(KFG)[0]: r1, _ = cv(KFG, m0, lambda u: [x for x in u if x != "runtime_hilang"]); catat("L1", "tanpa runtime_hilang", r1)
catat("L2", "ditambah tanggal_hilang", cv(KFG, m0, lambda u: u + ["tanggal_hilang"])[0])
if m0 == "LightGBM": catat("L3", "NaN bawaan", cv(KFG, m0, nan_asli=True)[0])
B = pd.DataFrame(B); B.to_csv(f"{DIR}/sensitivitas_L1_L3.csv", index=False); print(B.round(4).to_string())
sub = d["revenue"].to_numpy() >= 10000; a, b = cv(KFG, m0, sub=sub)[0], cv("K1", "LR", sub=sub)[0]; l5 = {"n_film": int(sub.sum()), "finalis": a.mean(), "LR_K1": b.mean(), **banding(a - b)}
print("L5", l5)
th = F.num["tahun_rilis"]; tr = np.flatnonzero(th <= 2014); u, klip, _, _ = spek(KFG); T4 = []
p4 = None
if MF == "LightGBM-tuned": p4 = KANDIDAT[int(cari(F, y, g, tr, u, klip, 42).argmin())]
for nm, m in [("2015-2018", (th >= 2015) & (th <= 2018)), (">=2019", th >= 2019)]:
    te = np.flatnonzero(m)
    for lab, mod, kf, pp in [("finalis", m0, KFG, p4), ("LR K1", "LR", "K1", None)]:
        uu, kl, _, _ = spek(kf); Xt, Xe, _, _ = bangun(F, tr, te, uu, kl); p = prediksi(latih(mod, Xt, y[tr], pp), Xe)
        T4.append({"blok": nm, "model": lab, "n_latih": len(tr), "n_nilai": len(te), "RMSE_log": rmse(y[te], p), "R2_log": metrik(y[te], p, y[tr])["R2_log"], "mean_residual": float((y[te] - p).mean())})
T4 = pd.DataFrame(T4); T4.to_csv(f"{DIR}/sensitivitas_L4_temporal.csv", index=False); print(T4.round(4).to_string())
json.dump({"L4_param": p4, "L5": l5}, open(f"{DIR}/sensitivitas_L5.json", "w"), indent=2, default=float)
ef, el = [np.stack([y - O[s] for s in SEEDS]) for O in (OF, OL)]; G = {}
G["revenue (USD)"] = pd.cut(d["revenue"], [0, 1e4, 1e6, 1e7, 1e8, np.inf], labels=["<10rb", "10rb-1jt", "1-10jt", "10-100jt", ">=100jt"], right=False).astype(str)
G["budget"] = pd.qcut(F.num["log_budget"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"]).astype(str); G["budget"] = pd.Series(G["budget"]).replace("nan", "hilang")
G["runtime"] = pd.Series(pd.cut(F.num["runtime_bersih"], [0, 60, 90, 120, 180, 300, 5000], labels=["<=60", "61-90", "91-120", "121-180", "181-300", ">300"]).astype(str)).replace("nan", "hilang")
G["tahun"] = pd.Series(pd.cut(th, [1900, 1979, 1989, 1999, 2009, 2014, 2018, 2030], labels=["<=1979", "1980an", "1990an", "2000an", "2010-14", "2015-18", ">=2019"]).astype(str)).replace("nan", "tanpa tanggal")
E = []
for n, s in G.items():
    for v in pd.unique(np.asarray(s)):
        q = np.asarray(s) == v; E.append({"kelompok": n, "nilai": v, "n": int(q.sum()), "RMSE_finalis": np.sqrt((ef[:, q] ** 2).mean()), "RMSE_LR_K1": np.sqrt((el[:, q] ** 2).mean()), "residual_finalis": ef[:, q].mean(), "residual_LR_K1": el[:, q].mean()})
E = pd.DataFrame(E); E.to_csv(f"{DIR}/galat_per_kelompok.csv", index=False); print(E.sort_values(["kelompok", "nilai"]).round(3).to_string())
