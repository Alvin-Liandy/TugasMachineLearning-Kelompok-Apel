"""Tahap 6-7: semua konfigurasi untuk satu model. Pemakaian: python tahap6_7.py <LR|LightGBM> <folder keluaran sementara> <seed...>"""
import sys
from pipeline_fitur import *
model, out, seeds = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]]
d = muat_latih(); F = Fitur(d); y = d["log_revenue"].to_numpy(); g = d["imdb_id"].to_numpy()
KF = ["A", "K1", "B"] + [f"K1+{f}" for f in KONFIG["paket_FE"]["uji_satuan"]] + ["C", "K1-S", "D"]
for s in seeds:
    f = fold_berstrata_berkelompok(y, g, 5, 10, s); R, L, O = [], [], pd.DataFrame({"id": d["id"], "seed": s, "fold": f, "model": model})
    for k in KF:
        r, o, l = evaluasi(F, y, g, k, model, f, s); R += r; L += l; O[k] = o
    for n, t in [("skor", pd.DataFrame(R)), ("unit", pd.DataFrame(L)), ("oof", O)]: t.to_csv(f"{out}/{n}_{model}_{s}.csv", index=False)
    print(model, s, "selesai", flush=True)
