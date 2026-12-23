"""Terapkan aturan L1 dan kunci finalis. Hyperparameter akhir dicari dengan prosedur yang sama pada seluruh data latih (seed 42)."""
from tahap8b_tuning import *
K = json.load(open(f"{DIR}/keputusan.json")); B = pd.read_csv(f"{DIR}/sensitivitas_L1_L3.csv").set_index("kode")
assert K["finalis"] == {"model": "LightGBM-tuned", "konfigurasi": "K1"}
unit = list(UNIT["K1"]); buang = str(B.loc["L1", "setara"]) == "True"
if buang: unit.remove("runtime_hilang")
d = muat_latih(); F = Fitur(d); y = d["log_revenue"].to_numpy(); g = d["imdb_id"].to_numpy(); tr = np.arange(len(y))
v = cari(F, y, g, tr, unit, False, 42); b = int(v.argmin())
Xt, _, _, nm = bangun(F, tr, tr[:1], unit)
K["L1"] = {"runtime_hilang_dibuang": buang, "selisih": B.loc["L1", "selisih"], "batas_atas95": B.loc["L1", "batas_atas95"]}
K["finalis_terkunci"] = {"model": "LightGBM", "unit": unit, "n_kolom_seluruh_latih": len(nm), "hyperparameter": {**LGB_TETAP, **KANDIDAT[b]}, "indeks_kandidat": b,
    "RMSE_log_CV": B.loc["L1" if buang else "finalis", "RMSE_log"], "SD": B.loc["L1" if buang else "finalis", "SD"], "set_validasi_dibaca": False, "set_uji_dibaca": False}
json.dump(K, open(f"{DIR}/keputusan.json", "w"), indent=2, default=float); print(json.dumps(K["finalis_terkunci"], indent=1, default=float), K["L1"])
