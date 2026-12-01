"""Build the project site's static assets from the YOLO results.

    cd demo && .venv/bin/python build_site_data.py

Writes site/data/site_data.json (YOLOv8n and YOLOv8m, mean and sample sd over all
completed seeds; latency and stability from seed 0), the corruption gallery tiles
in site/img/gallery/, and copies ../paper_yolo/paper_yolo.pdf to site/paper.pdf.
"""
import datetime as dt
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import mannwhitneyu

from corruptions import CORRUPTIONS, corrupt

HERE = Path(__file__).parent
ROOT = HERE.parent
RES = ROOT / "paper_results"
SITE = HERE / "site"
DENOMS = ["10", "20", "50", "100", "200", "500", "2000"]
MODELS = [("yolov8n", "YOLOv8n", "nano"), ("yolov8m", "YOLOv8m", "medium")]
CORR_META = {
    "gaussian_noise": ("Sensor noise", "Gaussian noise", ["σ 0.05", "σ 0.10", "σ 0.15", "σ 0.20", "σ 0.25"]),
    "motion_blur": ("Hand shake", "Motion blur", ["5 px", "10 px", "15 px", "20 px", "25 px"]),
    "brightness": ("Dim light", "Brightness", ["×0.9", "×0.8", "×0.7", "×0.6", "×0.5"]),
    "occlusion": ("Fingers in frame", "Occlusion", ["1 × 5%", "2 × 8%", "3 × 11%", "4 × 14%", "5 × 17%"]),
}
GALLERY_NOTE = "500_val_23.jpg"

(SITE / "data").mkdir(parents=True, exist_ok=True)
(SITE / "img" / "gallery").mkdir(parents=True, exist_ok=True)

R = {}
for f in sorted(RES.glob("yolov8*_s[0-9].json")):
    r = json.loads(f.read_text())
    R.setdefault(r["model"], {})[r["seed"]] = r
info = json.loads((RES / "dataset_info.json").read_text())

cond = lambda r, k: r["conditions"][k]
mpc_of = lambda r: np.mean([cond(r, f"{c}_s{s}")["map50"] for c in CORRUPTIONS for s in range(1, 6)])
r1 = lambda x: round(float(x), 1)
r2 = lambda x: round(float(x), 2)
r3 = lambda x: round(float(x), 3)


def per(m, fn):
    return np.array([fn(R[m][s]) for s in sorted(R[m])], dtype=float)


def msd(a, rnd):
    return rnd(np.mean(a)), rnd(np.std(a, ddof=1) if len(a) > 1 else 0.0)


X = {}
for m, _, _ in MODELS:
    X[m] = {
        "clean_map50": per(m, lambda r: cond(r, "clean")["map50"] * 100),
        "clean_map5095": per(m, lambda r: cond(r, "clean")["map"] * 100),
        "precision": per(m, lambda r: cond(r, "clean")["precision"] * 100),
        "recall": per(m, lambda r: cond(r, "clean")["recall"] * 100),
        "top1": per(m, lambda r: cond(r, "clean")["top1_acc"] * 100),
        "fpr90": per(m, lambda r: cond(r, "clean")["fdr_at_r90"] * 100),
        "ece_clean": per(m, lambda r: cond(r, "clean")["ece"]),
        "mpc": per(m, lambda r: mpc_of(r) * 100),
        "ece_blur_s5": per(m, lambda r: cond(r, "motion_blur_s5")["ece"]),
        "ece_noise_s5": per(m, lambda r: cond(r, "gaussian_noise_s5")["ece"]),
        "ece_s5_all": per(m, lambda r: np.mean([cond(r, f"{c}_s5")["ece"] for c in CORRUPTIONS])),
        "cw_noise_s5": per(m, lambda r: cond(r, "gaussian_noise_s5")["confident_wrong_rate"] * 100),
        "blur_s5": per(m, lambda r: cond(r, "motion_blur_s5")["map50"] * 100),
        "occ_s5": per(m, lambda r: cond(r, "occlusion_s5")["map50"] * 100),
        "noise_s5": per(m, lambda r: cond(r, "gaussian_noise_s5")["map50"] * 100),
    }
    X[m]["rpc"] = X[m]["mpc"] / X[m]["clean_map50"] * 100

models, grid, rel, perclass = [], {}, {}, {}
for m, label, size in MODELS:
    x, r0 = X[m], R[m][0]
    row = {"model": m, "label": label, "size": size, "seeds": sorted(R[m]),
           "params_m": r1(r0["config"]["params_M"]),
           "latency_ms": r1(r0["latency"]["median_ms"]), "latency_p90": r1(r0["latency"]["p90_ms"]),
           "stability_px": r2(r0["stability"]["mean_px"])}
    for k, rnd in [("clean_map50", r1), ("clean_map5095", r1), ("precision", r1), ("recall", r1), ("top1", r1),
                   ("fpr90", r1), ("ece_clean", r3), ("mpc", r1), ("rpc", r1), ("ece_blur_s5", r3),
                   ("ece_noise_s5", r3), ("ece_s5_all", r3), ("cw_noise_s5", r1), ("blur_s5", r1),
                   ("occ_s5", r1), ("noise_s5", r1)]:
        row[k], row[f"{k}_sd"] = msd(x[k], rnd)
    row["blur_drop"] = r1(np.mean(x["clean_map50"]) - np.mean(x["blur_s5"]))
    row["occ_drop"] = r1(np.mean(x["clean_map50"]) - np.mean(x["occ_s5"]))
    models.append(row)

    grid[m] = {}
    for c in CORRUPTIONS:
        pts = []
        for s in range(6):
            key = "clean" if s == 0 else f"{c}_s{s}"
            v = per(m, lambda r, key=key: cond(r, key)["map50"] * 100)
            pts.append({"s": s, "map50": r1(v.mean()), "lo": r1(v.min()), "hi": r1(v.max()),
                        "ece": r3(per(m, lambda r, key=key: cond(r, key)["ece"]).mean()),
                        "wrong": r1(per(m, lambda r, key=key: cond(r, key)["confident_wrong_rate"] * 100).mean())})
        grid[m][c] = pts

    rel[m] = {}
    for name, key in [("clean", "clean")] + [(c, f"{c}_s5") for c in CORRUPTIONS]:
        n = len(cond(r0, key)["ece_bins"])
        cnt, acc, conf = np.zeros(n), np.zeros(n), np.zeros(n)
        for s in R[m]:
            for i, (k, a, cf) in enumerate(cond(R[m][s], key)["ece_bins"]):
                if k:
                    cnt[i] += k; acc[i] += k * a; conf[i] += k * cf
        nz = cnt > 0
        acc[nz] /= cnt[nz]; conf[nz] /= cnt[nz]
        eces = per(m, lambda r, key=key: cond(r, key)["ece"])
        wrong = per(m, lambda r, key=key: cond(r, key)["confident_wrong_rate"] * 100)
        rel[m][name] = {
            "bins": [[int(cnt[i]), r3(acc[i]) if nz[i] else None, r3(conf[i]) if nz[i] else None] for i in range(n)],
            "ece": r3(eces.mean()), "ece_sd": r3(eces.std(ddof=1)), "wrong": r1(wrong.mean()),
            "wrong_sd": r1(wrong.std(ddof=1)), "n": int(cnt.sum()),
            "ece_pooled": r3(np.sum(cnt[nz] * np.abs(acc[nz] - conf[nz])) / cnt.sum()),
        }
    perclass[m] = {DENOMS[i]: r1(per(m, lambda r, i=i: cond(r, "clean")["ap50_per_class"][str(i)] * 100).mean())
                   for i in range(len(DENOMS))}

seeds = []
for m, _, _ in MODELS:
    for s in sorted(R[m]):
        rs = R[m][s]
        seeds.append({"model": m, "seed": s, "clean_map50": r1(cond(rs, "clean")["map50"] * 100),
                      "mpc": r1(mpc_of(rs) * 100), "blur_s5": r1(cond(rs, "motion_blur_s5")["map50"] * 100),
                      "occ_s5": r1(cond(rs, "occlusion_s5")["map50"] * 100),
                      "noise_s5": r1(cond(rs, "gaussian_noise_s5")["map50"] * 100),
                      "ece_noise_s5": r3(cond(rs, "gaussian_noise_s5")["ece"])})

tests = []
for label, k, dec in [("Clean mAP@0.5 (%)", "clean_map50", 1), ("Mean mAP under damage, mPC (%)", "mpc", 1),
                      ("mPC as share of clean, rPC (%)", "rpc", 1), ("Sensor noise S5 mAP (%)", "noise_s5", 1),
                      ("Hand shake S5 mAP (%)", "blur_s5", 1), ("Fingers S5 mAP (%)", "occ_s5", 1),
                      ("ECE, clean", "ece_clean", 3), ("ECE, sensor noise S5", "ece_noise_s5", 3),
                      ("ECE, hand shake S5", "ece_blur_s5", 3), ("Sure but wrong, noise S5 (%)", "cw_noise_s5", 1)]:
    a, b = X["yolov8n"][k], X["yolov8m"][k]
    u = mannwhitneyu(a, b, alternative="two-sided", method="exact")
    tests.append({"metric": label, "dec": dec, "yn": [round(float(a.mean()), dec), round(float(a.std(ddof=1)), dec)],
                  "ym": [round(float(b.mean()), dec), round(float(b.std(ddof=1)), dec)],
                  "U": int(u.statistic), "p": round(float(u.pvalue), 3)})

note = cv2.imread(str(HERE / "samples" / GALLERY_NOTE))
cv2.imwrite(str(SITE / "img" / "gallery" / "clean.jpg"), note, [cv2.IMWRITE_JPEG_QUALITY, 88])
for c in CORRUPTIONS:
    for s in range(1, 6):
        cv2.imwrite(str(SITE / "img" / "gallery" / f"{c}_{s}.jpg"), corrupt(note, c, s, GALLERY_NOTE),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

data = {
    "generated": dt.date.today().isoformat(),
    "denoms": DENOMS,
    "corruptions": [{"id": c, "label": CORR_META[c][0], "technical": CORR_META[c][1], "params": CORR_META[c][2]}
                    for c in CORRUPTIONS],
    "dataset": {"found": info["found_total"], "used": info["used_total"], "skipped": info["skipped_by_folder"],
                "split": info["split_counts"], "test_per_class": info["per_class"]["test"]},
    "models": models, "grid": grid, "reliability": rel, "perclass": perclass, "seeds": seeds, "tests": tests,
    "p_min": round(2 / 35, 3),
    "drs_default": {"t_rt": 33.3, "w_acc": 0.40, "w_cal": 0.35, "w_speed": 0.25},
    "gallery": {"note": "500", "dir": "img/gallery"},
}
(SITE / "data" / "site_data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
pdf = ROOT / "paper_yolo" / "paper_yolo.pdf"
if pdf.exists():
    shutil.copy(pdf, SITE / "paper.pdf")
print({m["model"]: (m["mpc"], m["ece_noise_s5"], m["cw_noise_s5"]) for m in models})
