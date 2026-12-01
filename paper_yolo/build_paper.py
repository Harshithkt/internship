"""Build the YOLO-only IEEE paper from paper_results/*.json.

    ../paper_results/.venv/bin/python build_paper.py

Computes every number (mean and sample sd over completed seeds), draws the figures,
fills template.tex into paper_yolo.tex. Compile with: tectonic paper_yolo.tex
"""
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import mannwhitneyu

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RES = HERE.parent / "paper_results"
C = ["gaussian_noise", "motion_blur", "brightness", "occlusion"]
CNAME = {"gaussian_noise": "Gaussian noise", "motion_blur": "Motion blur", "brightness": "Brightness",
         "occlusion": "Occlusion"}
DENOMS = ["10", "20", "50", "100", "200", "500", "2000"]
MODELS = ["yolov8n", "yolov8m"]
LABEL = {"yolov8n": "YOLOv8n", "yolov8m": "YOLOv8m"}
P = {"yolov8n": "Yn", "yolov8m": "Ym"}
COLOR = {"yolov8n": "#eb6834", "yolov8m": "#1baf7a"}  # validated pair (CVD-safe with markers)
MARK = {"yolov8n": "s", "yolov8m": "^"}
T_RT = 33.3

R = {}
for f in sorted(RES.glob("yolov8*_s[0-9].json")):
    r = json.loads(f.read_text())
    R.setdefault(r["model"], {})[r["seed"]] = r
info = json.loads((RES / "dataset_info.json").read_text())
SEEDS = {m: sorted(R[m]) for m in MODELS}


def per(m, fn):
    return np.array([fn(R[m][s]) for s in SEEDS[m]], dtype=float)


cond = lambda r, k: r["conditions"][k]
mpc_of = lambda r: np.mean([cond(r, f"{c}_s{s}")["map50"] for c in C for s in range(1, 6)])

# ---------------------------------------------------------------- per-seed metrics
X = {}
for m in MODELS:
    d = {
        "clean": per(m, lambda r: cond(r, "clean")["map50"] * 100),
        "cleans": per(m, lambda r: cond(r, "clean")["map"] * 100),
        "prec": per(m, lambda r: cond(r, "clean")["precision"] * 100),
        "rec": per(m, lambda r: cond(r, "clean")["recall"] * 100),
        "top1": per(m, lambda r: cond(r, "clean")["top1_acc"] * 100),
        "fpr": per(m, lambda r: cond(r, "clean")["fdr_at_r90"] * 100),
        "ece": per(m, lambda r: cond(r, "clean")["ece"]),
        "cwclean": per(m, lambda r: cond(r, "clean")["confident_wrong_rate"] * 100),
        "mpc": per(m, lambda r: mpc_of(r) * 100),
    }
    d["rpc"] = d["mpc"] / d["clean"] * 100
    for c in C:
        for s in range(1, 6):
            d[f"{c}_{s}"] = per(m, lambda r, c=c, s=s: cond(r, f"{c}_s{s}")["map50"] * 100)
        d[f"{c}_mean"] = per(m, lambda r, c=c: np.mean([cond(r, f"{c}_s{s}")["map50"] for s in range(1, 6)]) * 100)
        d[f"ece_{c}"] = per(m, lambda r, c=c: cond(r, f"{c}_s5")["ece"])
        d[f"cw_{c}"] = per(m, lambda r, c=c: cond(r, f"{c}_s5")["confident_wrong_rate"] * 100)
    for i, dn in enumerate(DENOMS):
        d[f"ap_{dn}"] = per(m, lambda r, i=i: cond(r, "clean")["ap50_per_class"][str(i)] * 100)
    d["ece_s5_all"] = np.mean([d[f"ece_{c}"] for c in C], axis=0)
    X[m] = d

mean = lambda a: float(np.mean(a))
sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
r0 = {m: R[m][0] for m in MODELS}
LAT = {m: r0[m]["latency"]["median_ms"] for m in MODELS}
LATP90 = {m: r0[m]["latency"]["p90_ms"] for m in MODELS}
STAB = {m: r0[m]["stability"]["mean_px"] for m in MODELS}
PARAMS = {m: r0[m]["config"]["params_M"] for m in MODELS}
XCHECK = {m: r0[m]["ultralytics_test_crosscheck"]["map50"] * 100 for m in MODELS}
BEST_EPOCHS = sorted({R[m][s]["best_epoch"] for m in MODELS for s in SEEDS[m]})


# ---------------------------------------------------------------- DRS
def drs(m, t=T_RT, w=(0.40, 0.35, 0.25), ece_key="ece_motion_blur"):
    sp = max(0.0, min(1.0, 1 - LAT[m] / t))
    a, c, s = w
    tot = a + c + s
    acc, cal, spd = a / tot * mean(X[m]["mpc"]) / 100, c / tot * (1 - mean(X[m][ece_key])), s / tot * sp
    return {"acc": acc, "cal": cal, "spd": spd, "speed": sp, "drs": acc + cal + spd}


D = {m: drs(m) for m in MODELS}
SENS = [
    ("Protocol (33.3\\,ms; 0.40/0.35/0.25)", {}),
    ("Budget 100\\,ms", {"t": 100}),
    ("Budget 200\\,ms", {"t": 200}),
    ("ECE averaged over all S5 conditions", {"ece_key": "ece_s5_all"}),
    ("Safety only (0.50/0.50/0)", {"w": (0.5, 0.5, 0.0)}),
]

# ---------------------------------------------------------------- tests
TESTS = [
    ("mAP@0.5, clean (\\%)", "clean", 1), ("mPC (\\%)", "mpc", 1), ("rPC (\\%)", "rpc", 1),
    ("mAP@0.5, noise S5 (\\%)", "gaussian_noise_5", 1), ("mAP@0.5, blur S5 (\\%)", "motion_blur_5", 1),
    ("mAP@0.5, occlusion S5 (\\%)", "occlusion_5", 1),
    ("ECE, clean", "ece", 3), ("ECE, noise S5", "ece_gaussian_noise", 3), ("ECE, blur S5", "ece_motion_blur", 3),
    ("Conf.\\ wrong, noise S5 (\\%)", "cw_gaussian_noise", 1),
]
TEST_RES = {}
for _, k, _ in TESTS:
    u = mannwhitneyu(X["yolov8n"][k], X["yolov8m"][k], alternative="two-sided", method="exact")
    TEST_RES[k] = (float(u.statistic), float(u.pvalue))
nN, nM = len(SEEDS["yolov8n"]), len(SEEDS["yolov8m"])
from math import comb
P_MIN = 2 / comb(nN + nM, nN)

# ---------------------------------------------------------------- macros
M = {}
f = lambda v, d=1: f"{v:.{d}f}"
for m in MODELS:
    p, x = P[m], X[m]
    for name, key, dec in [
        ("CleanMAP", "clean", 1), ("CleanMAPs", "cleans", 1), ("Prec", "prec", 1), ("Rec", "rec", 1),
        ("Topone", "top1", 1), ("FPR", "fpr", 1), ("ECE", "ece", 3), ("MPC", "mpc", 1), ("RPC", "rpc", 1),
        ("NoiseTwo", "gaussian_noise_2", 1), ("NoiseFive", "gaussian_noise_5", 1), ("NoiseMean", "gaussian_noise_mean", 1),
        ("BlurFive", "motion_blur_5", 1), ("OccFive", "occlusion_5", 1), ("BrightFive", "brightness_5", 1),
        ("ECENoise", "ece_gaussian_noise", 3), ("ECEBlur", "ece_motion_blur", 3), ("ECEOcc", "ece_occlusion", 3),
        ("ECEBright", "ece_brightness", 3), ("CWNoise", "cw_gaussian_noise", 1), ("CWBlur", "cw_motion_blur", 1),
        ("CWOcc", "cw_occlusion", 1), ("CWBright", "cw_brightness", 1), ("CWClean", "cwclean", 1),
    ]:
        M[f"{p}{name}"] = f(mean(x[key]), dec)
        M[f"{p}{name}sd"] = f(sd(x[key]), dec)
    M[f"{p}CWNoiseMin"] = f(np.min(X[m]["cw_gaussian_noise"]), 1)
    M[f"{p}CWNoiseMax"] = f(np.max(X[m]["cw_gaussian_noise"]), 1)
    M[f"{p}ECENoiseMin"] = f(np.min(X[m]["ece_gaussian_noise"]), 2)
    M[f"{p}ECENoiseMax"] = f(np.max(X[m]["ece_gaussian_noise"]), 2)
    M[f"{p}BlurDrop"] = f(mean(x["clean"]) - mean(x["motion_blur_5"]), 1)
    M[f"{p}OccDrop"] = f(mean(x["clean"]) - mean(x["occlusion_5"]), 1)
    M[f"{p}Lat"] = f(LAT[m], 1)
    M[f"{p}LatP"] = f(LATP90[m], 1)
    M[f"{p}Stab"] = f(STAB[m], 2)
    M[f"{p}Params"] = f(PARAMS[m], 1)
    M[f"{p}Seeds"] = str(len(SEEDS[m]))
    M[f"{p}SeedList"] = ", ".join(map(str, SEEDS[m]))
    M[f"{p}DRS"] = f(D[m]["drs"], 3)
    M[f"{p}Xcheck"] = f(XCHECK[m], 1)
M["ParamRatio"] = f(PARAMS["yolov8m"] / PARAMS["yolov8n"], 1)
M["PMin"] = f(P_MIN, 3)
for k, (u, p) in TEST_RES.items():
    M[f"p{re.sub(r'[^A-Za-z]', '', k).capitalize()}"] = f(p, 3)
M["Nfound"] = f"{info['found_total']:,}"
M["Ntotal"] = f"{info['used_total']:,}"
M["Ntrain"] = f"{info['split_counts']['train']:,}"
M["Nval"] = str(info["split_counts"]["val"])
M["Ntest"] = str(info["split_counts"]["test"])
pc = info["per_class"]["test"]
M["Nmin"], M["Nmax"] = str(min(pc.values())), str(max(pc.values()))
M["NBackground"] = str(info["skipped_by_folder"].get("Background", 0))
M["NUnlabelled"] = str(info["skipped_by_folder"].get("test", 0))
winner = max(MODELS, key=lambda m: D[m]["drs"])
M["Winner"] = LABEL[winner]
macros = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items())

# ---------------------------------------------------------------- table rows
pm = lambda a, d=1: f"{mean(a):.{d}f}\\,$\\pm$\\,{sd(a):.{d}f}"
rows = {}
rows["CLEANROWS"] = "\n".join(
    f"{LABEL[m]} ({len(SEEDS[m])}) & {pm(X[m]['clean'])} & {pm(X[m]['cleans'])} & {pm(X[m]['fpr'])} & {pm(X[m]['ece'], 3)} \\\\"
    for m in MODELS)
rows["PERCLASSROWS"] = "\n".join(
    f"\\INR {dn} & {pc[dn]} & {mean(X['yolov8n'][f'ap_{dn}']):.1f} & {mean(X['yolov8m'][f'ap_{dn}']):.1f} \\\\"
    for dn in DENOMS)
g = []
for c in C:
    g.append(f"\\multirow{{2}}{{*}}{{{CNAME[c]}}}")
    for m in MODELS:
        vals = " & ".join(f"{mean(X[m][f'{c}_{s}']):.1f}" for s in range(1, 6))
        g.append(f" & {LABEL[m]} & {vals} & {pm(X[m][f'{c}_mean'])} \\\\")
    g.append("\\midrule")
rows["GRIDROWS"] = "\n".join(g)
cal = [f"Clean & {pm(X['yolov8n']['ece'], 3)} & {pm(X['yolov8m']['ece'], 3)} & {pm(X['yolov8n']['cwclean'])} & {pm(X['yolov8m']['cwclean'])} \\\\"]
for c in C:
    cal.append(f"{CNAME[c]} (S5) & {pm(X['yolov8n'][f'ece_{c}'], 3)} & {pm(X['yolov8m'][f'ece_{c}'], 3)} & "
               f"{pm(X['yolov8n'][f'cw_{c}'])} & {pm(X['yolov8m'][f'cw_{c}'])} \\\\")
rows["CALROWS"] = "\n".join(cal)
rows["DRSROWS"] = "\n".join(
    f"{LABEL[m]} & {mean(X[m]['mpc']) / 100:.3f} & {1 - mean(X[m]['ece_motion_blur']):.3f} & {D[m]['speed']:.3f} & {LAT[m]:.1f} & {D[m]['drs']:.3f} \\\\"
    for m in MODELS)
sens = []
for name, kw in SENS:
    kw2 = {"t": kw.get("t", T_RT), "w": kw.get("w", (0.40, 0.35, 0.25)), "ece_key": kw.get("ece_key", "ece_motion_blur")}
    a, b = drs("yolov8n", **kw2)["drs"], drs("yolov8m", **kw2)["drs"]
    sens.append(f"{name} & {a:.3f} & {b:.3f} & {'YOLOv8n' if a > b else 'YOLOv8m'} \\\\")
rows["SENSROWS"] = "\n".join(sens)
rows["TESTROWS"] = "\n".join(
    f"{lab} & {pm(X['yolov8n'][k], d)} & {pm(X['yolov8m'][k], d)} & {TEST_RES[k][0]:.0f} & {TEST_RES[k][1]:.3f} \\\\"
    for lab, k, d in TESTS)

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e2e2e2", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#555555", "xtick.color": "#444444", "ytick.color": "#444444"})
fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.25), sharex=True, sharey=True)
xs = np.arange(6)
for c, ax in zip(C, axes.flat):
    for m in MODELS:
        arr = np.stack([X[m]["clean"]] + [X[m][f"{c}_{s}"] for s in range(1, 6)])  # 6 x seeds
        ax.fill_between(xs, arr.min(1), arr.max(1), color=COLOR[m], alpha=0.18, linewidth=0)
        ax.plot(xs, arr.mean(1), color=COLOR[m], marker=MARK[m], ms=3.8, lw=1.4, label=LABEL[m], mec="white", mew=0.5)
    ax.set_title(CNAME[c], fontsize=8, pad=3)
    ax.set_xticks(xs, ["0", "1", "2", "3", "4", "5"])
    ax.set_ylim(0, 102)
for ax in axes[1]:
    ax.set_xlabel("severity (0 = clean)")
for ax in axes[:, 0]:
    ax.set_ylabel("mAP@0.5 (%)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
plt.tight_layout(pad=0.25, rect=(0, 0, 1, 0.94))
plt.savefig(HERE / "robustness_curves_yolo.pdf")
plt.close()


def pooled_bins(m, key):
    n = len(cond(r0[m], key)["ece_bins"])
    cnt, acc, conf = np.zeros(n), np.zeros(n), np.zeros(n)
    for s in SEEDS[m]:
        for i, (k, a, cf) in enumerate(cond(R[m][s], key)["ece_bins"]):
            if k:
                cnt[i] += k; acc[i] += k * a; conf[i] += k * cf
    nz = cnt > 0
    acc[nz] /= cnt[nz]; conf[nz] /= cnt[nz]
    ece = float(np.sum(cnt[nz] * np.abs(acc[nz] - conf[nz])) / cnt.sum())
    return cnt, acc, conf, ece


panels = [("clean", "Clean"), ("motion_blur_s5", "Motion blur S5"), ("gaussian_noise_s5", "Noise S5")]
fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.75), sharex=True, sharey=True)
for i, m in enumerate(MODELS):
    for j, (key, title) in enumerate(panels):
        ax = axes[i, j]
        cnt, acc, conf, ece = pooled_bins(m, key)
        n = len(cnt)
        centers = (np.arange(n) + 0.5) / n
        nz = cnt > 0
        ax.bar(centers[nz], acc[nz], width=1 / n - 0.01, color=COLOR[m], linewidth=0)
        over = nz & (conf > acc)
        ax.bar(centers[over], (conf - acc)[over], bottom=acc[over], width=1 / n - 0.01, color="#c0392b", alpha=0.28, linewidth=0)
        ax.plot([0, 1], [0, 1], ls="--", color="#555555", lw=0.7)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(False)
        ax.set_title(f"{LABEL[m]}, {title}\npooled ECE {ece:.3f}", fontsize=6.5, pad=2)
        ax.tick_params(labelsize=6)
    axes[i, 0].set_ylabel("accuracy", fontsize=7)
for j in range(3):
    axes[1, j].set_xlabel("confidence", fontsize=7)
plt.tight_layout(pad=0.25)
plt.savefig(HERE / "reliability_yolo.pdf")
plt.close()

# ---------------------------------------------------------------- fill template
tex = (HERE / "template.tex").read_text()
tex = tex.replace("%<<MACROS>>", macros)
for k, v in rows.items():
    tex = tex.replace(f"%<<{k}>>", v)
left = re.findall(r"%<<[A-Z]+>>", tex)
assert not left, left
(HERE / "paper_yolo.tex").write_text(tex)
print("seeds", SEEDS, "best epochs", BEST_EPOCHS, "p_min", round(P_MIN, 4))
print("DRS", {m: round(D[m]["drs"], 3) for m in MODELS})
print("\n".join(sens))
