"""Turn paper_results/yolov8*_s<seed>.json into the dashboard's data files (YOLO only).

Writes dashboard_data/{models,grid,seeds}.json, each {rows, meta}.
Means and sample standard deviations are over all completed training runs
(4 YOLOv8n, 3 YOLOv8m); latency and box jitter come from seed 0.
Values are rounded as the paper prints them (percent to 0.1, ECE to 0.001).
"""
import json
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).parent
RES = HERE / "paper_results"
OUT = HERE / "dashboard_data"
OUT.mkdir(exist_ok=True)

MODELS = [("yolov8n", "YOLOv8n", "nano"), ("yolov8m", "YOLOv8m", "medium")]
CORRS = [("gaussian_noise", "Gaussian noise"), ("motion_blur", "Motion blur"),
         ("brightness", "Brightness"), ("occlusion", "Occlusion")]

R = {}
for f in sorted(RES.glob("yolov8*_s[0-9].json")):
    r = json.loads(f.read_text())
    R.setdefault(r["model"], {})[r["seed"]] = r

code = Path(__file__).read_text()
meta = [{"label": "build_dashboard_data.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "paper_results/yolov8n_s{0,1,3,4}.json and yolov8m_s{0,2,3}.json from paper_pipeline.py (Modal, NVIDIA T4)"}]
c_ = lambda r, k: r["conditions"][k]
mpc_of = lambda r: mean(c_(r, f"{c}_s{s}")["map50"] for c, _ in CORRS for s in range(1, 6))


def runs(m, fn):
    return [fn(R[m][s]) for s in sorted(R[m])]


def ms(vals, d):
    return round(mean(vals), d), round(stdev(vals) if len(vals) > 1 else 0.0, d)


models, grid, seeds = [], [], []
for m, label, size in MODELS:
    r0 = R[m][0]
    row = {"model": m, "label": label, "size": size, "runs": len(R[m]),
           "params_m": round(r0["config"]["params_M"], 1),
           "latency_ms": round(r0["latency"]["median_ms"], 1),
           "stability_px": round(r0["stability"]["mean_px"], 2)}
    fields = {
        "clean_map50": (lambda r: c_(r, "clean")["map50"] * 100, 1),
        "clean_map5095": (lambda r: c_(r, "clean")["map"] * 100, 1),
        "precision": (lambda r: c_(r, "clean")["precision"] * 100, 1),
        "recall": (lambda r: c_(r, "clean")["recall"] * 100, 1),
        "fpr90": (lambda r: c_(r, "clean")["fdr_at_r90"] * 100, 1),
        "ece_clean": (lambda r: c_(r, "clean")["ece"], 3),
        "mpc": (lambda r: mpc_of(r) * 100, 1),
        "rpc": (lambda r: mpc_of(r) / c_(r, "clean")["map50"] * 100, 1),
        "ece_blur_s5": (lambda r: c_(r, "motion_blur_s5")["ece"], 3),
        "ece_noise_s5": (lambda r: c_(r, "gaussian_noise_s5")["ece"], 3),
        "ece_s5_all": (lambda r: mean(c_(r, f"{c}_s5")["ece"] for c, _ in CORRS), 3),
        "cw_noise_s5": (lambda r: c_(r, "gaussian_noise_s5")["confident_wrong_rate"] * 100, 1),
        "occ_s5": (lambda r: c_(r, "occlusion_s5")["map50"] * 100, 1),
    }
    for k, (fn, d) in fields.items():
        row[k], row[f"{k}_sd"] = ms(runs(m, fn), d)
    models.append(row)

    for s in range(6):
        for c, cl in CORRS:
            key = "clean" if s == 0 else f"{c}_s{s}"
            if s == 0 and c != CORRS[0][0]:
                continue  # one clean row per model
            v = runs(m, lambda r, key=key: c_(r, key)["map50"] * 100)
            grid.append({"model": m, "label": label, "corruption": "clean" if s == 0 else c,
                         "corruption_label": "Clean" if s == 0 else cl, "severity": s,
                         "map50": round(mean(v), 1), "lo": round(min(v), 1), "hi": round(max(v), 1),
                         "ece": round(mean(runs(m, lambda r, key=key: c_(r, key)["ece"])), 3),
                         "confident_wrong": round(mean(runs(m, lambda r, key=key: c_(r, key)["confident_wrong_rate"] * 100)), 1)})

    for s in sorted(R[m]):
        rs = R[m][s]
        seeds.append({"model": m, "label": label, "seed": s,
                      "clean_map50": round(c_(rs, "clean")["map50"] * 100, 1),
                      "mpc": round(mpc_of(rs) * 100, 1),
                      "blur_s5": round(c_(rs, "motion_blur_s5")["map50"] * 100, 1),
                      "occ_s5": round(c_(rs, "occlusion_s5")["map50"] * 100, 1),
                      "noise_s5": round(c_(rs, "gaussian_noise_s5")["map50"] * 100, 1),
                      "ece_noise_s5": round(c_(rs, "gaussian_noise_s5")["ece"], 3)})

for name, rows in [("models", models), ("grid", grid), ("seeds", seeds)]:
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}))
    print(name, len(rows))
