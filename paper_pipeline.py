"""Measure every number reported in the IAMPro paper, on Modal (T4).

Stages:
  modal run paper_pipeline.py --stage prep                 # dataset + corruption figure
  modal run paper_pipeline.py --stage train --seeds 0      # 3 models, seed 0 (+latency, stability)
  modal run paper_pipeline.py --stage train --seeds 1,2,3,4
  modal run paper_pipeline.py --stage aggregate            # tables, LaTeX macros, figures

Design decisions (all stated so the paper can describe them exactly):
  * Dataset construction follows the notebook: images whose parent folder is a
    denomination; fixed centred 0.9x0.9 box; 70/15/15 split with seed 42.
    Paths are sorted before shuffling so the split is reproducible.
  * Images are downscaled once so the longest side is <= 512 px (the model
    input size). Corruptions are applied at that resolution.
  * Corruption parameters are exactly Table I of the paper. Each corrupted
    image is generated deterministically from (image, type, severity), so all
    models see byte-identical inputs.
  * Model selection uses the val split; every reported number is on test.
  * One evaluator for all three models (torchmetrics/pycocotools COCO mAP).
"""
import json
import math
import os
import shutil
import time
import zlib
from pathlib import Path

import modal

app = modal.App("iampro-paper")
vol = modal.Volume.from_name("iampro-data", create_if_missing=True)
V = Path("/data")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "ultralytics==8.3.40",
        "kagglehub",
        "opencv-python-headless",
        "numpy<2.2",
        "pandas",
        "matplotlib",
        "scipy",
        "tqdm",
        "torchmetrics==1.6.0",
        "pycocotools",
    )
)

DENOMS = ["10", "20", "50", "100", "200", "500", "2000"]
CORRS = ["gaussian_noise", "motion_blur", "brightness", "occlusion"]
PARAMS = {  # Table I
    "gaussian_noise": [0.05, 0.10, 0.15, 0.20, 0.25],      # sigma on [0,1] scale
    "motion_blur": [5, 10, 15, 20, 25],                     # linear kernel length, px
    "brightness": [0.90, 0.80, 0.70, 0.60, 0.50],           # multiplicative factor
    "occlusion": [(1, .05), (2, .08), (3, .11), (4, .14), (5, .17)],  # n / area each
}
MODELS = ["frcnn", "yolov8n", "yolov8m"]
MAX_SIDE = 512
ECE_BINS = 15
ECE_MIN_SCORE = 0.3   # detections considered for ECE (Kuppers et al. 2020)
PR_THRESH = 0.5       # operating threshold for precision / recall


# ----------------------------------------------------------------------------
# Corruptions
# ----------------------------------------------------------------------------
def _rng(*key):
    import numpy as np
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


def mb_kernel(k, angle):
    import cv2
    import numpy as np
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), angle, 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    return ker / ker.sum()


def corrupt(img, ctype, sev, key):
    import cv2
    import numpy as np
    if ctype == "clean":
        return img
    rng = _rng(key, ctype, sev)
    p = PARAMS[ctype][sev - 1]
    if ctype == "gaussian_noise":
        f = img.astype(np.float32) / 255 + rng.normal(0, p, img.shape).astype(np.float32)
        return (np.clip(f, 0, 1) * 255).round().astype(np.uint8)
    if ctype == "motion_blur":
        return cv2.filter2D(img, -1, mb_kernel(int(p), rng.uniform(0, 180)),
                            borderType=cv2.BORDER_REFLECT)
    if ctype == "brightness":
        return np.clip(img.astype(np.float32) * p, 0, 255).round().astype(np.uint8)
    if ctype == "occlusion":
        n, a = p
        out = img.copy()
        H, W = img.shape[:2]
        for _ in range(n):
            r = rng.uniform(0.5, 2.0)
            area = a * H * W
            ph = min(H, max(1, int(round(math.sqrt(area * r)))))
            pw = min(W, max(1, int(round(math.sqrt(area / r)))))
            y = int(rng.integers(0, H - ph + 1))
            x = int(rng.integers(0, W - pw + 1))
            out[y:y + ph, x:x + pw] = 0
        return out
    raise ValueError(ctype)


# ----------------------------------------------------------------------------
# Stage 1: dataset
# ----------------------------------------------------------------------------
@app.function(image=image, cpu=4.0, memory=8192, volumes={V: vol}, timeout=3600)
def prepare():
    import random
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import kagglehub
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    t0 = time.time()
    shm = subprocess.run(["df", "-h", "/dev/shm"], capture_output=True, text=True).stdout
    os.environ["KAGGLEHUB_CACHE"] = str(V / "kaggle")
    root = Path(kagglehub.dataset_download("vishalmane109/indian-currency-note-images-dataset-2020"))
    all_imgs = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    items, skipped = [], {}
    for p in all_imgs:
        if p.parent.name in DENOMS:
            items.append((p, p.parent.name))
        else:
            skipped[p.parent.name] = skipped.get(p.parent.name, 0) + 1
    random.Random(42).shuffle(items)
    n = len(items)
    ntr, nva = int(0.7 * n), int(0.15 * n)
    splits = {"train": items[:ntr], "val": items[ntr:ntr + nva], "test": items[ntr + nva:]}

    ds = V / "ds"
    if ds.exists():
        shutil.rmtree(ds)
    used, collisions, jobs, manifest = set(), 0, [], {}
    for s, its in splits.items():
        (ds / s / "images").mkdir(parents=True)
        (ds / s / "labels").mkdir(parents=True)
        manifest[s] = []
        for p, d in its:
            stem, i = p.stem, 1
            while stem in used:
                stem, i, collisions = f"{p.stem}_{i}", i + 1, collisions + (i == 1)
            used.add(stem)
            manifest[s].append([stem + ".jpg", DENOMS.index(d), str(p.relative_to(root))])
            jobs.append((p, ds / s / "images" / f"{stem}.jpg", ds / s / "labels" / f"{stem}.txt",
                         DENOMS.index(d)))

    def work(j):
        src, dst, lab, c = j
        img = cv2.imread(str(src))
        if img is None:
            return None
        h, w = img.shape[:2]
        sc = MAX_SIDE / max(h, w)
        if sc < 1:
            img = cv2.resize(img, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lab.write_text(f"{c} 0.5 0.5 0.9 0.9\n")
        return (w, h)

    with ThreadPoolExecutor(8) as ex:
        sizes = list(ex.map(work, jobs))
    bad = sum(s is None for s in sizes)
    sizes = [s for s in sizes if s]

    info = {
        "found_total": len(all_imgs),
        "used_total": n,
        "skipped_by_folder": skipped,
        "unreadable": bad,
        "name_collisions_renamed": collisions,
        "split_counts": {s: len(v) for s, v in manifest.items()},
        "per_class": {s: {DENOMS[c]: sum(1 for x in v if x[1] == c) for c in range(7)}
                      for s, v in manifest.items()},
        "orig_size_median_wh": [float(np.median([s[0] for s in sizes])),
                                float(np.median([s[1] for s in sizes]))],
        "dev_shm": shm,
    }
    (ds / "manifest.json").write_text(json.dumps({"splits": manifest, "info": info}, indent=1))

    # Figure: corruption progression on one test Rs.500 note
    fig_dir = V / "figures"
    fig_dir.mkdir(exist_ok=True)
    name = next(x[0] for x in manifest["test"] if x[1] == DENOMS.index("500"))
    img = cv2.imread(str(ds / "test" / "images" / name))
    fig, ax = plt.subplots(4, 5, figsize=(10, 7.2))
    rows = ["Gaussian noise", "Motion blur", "Brightness", "Occlusion"]
    for r, c in enumerate(CORRS):
        for s in range(1, 6):
            a = ax[r, s - 1]
            a.imshow(cv2.cvtColor(corrupt(img, c, s, name), cv2.COLOR_BGR2RGB))
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(f"S{s}", fontsize=11)
            if s == 1:
                a.set_ylabel(rows[r], fontsize=10)
    plt.tight_layout()
    plt.savefig(fig_dir / "corruption_progression.png", dpi=200, bbox_inches="tight")
    vol.commit()
    info["elapsed_s"] = time.time() - t0
    return info


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def to_tensor(img):
    import torch
    return torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)


class YoloW:
    def __init__(self, weights):
        from ultralytics import YOLO
        self.m = YOLO(str(weights))

    def predict(self, imgs, conf=0.001):
        out = []
        for i in range(0, len(imgs), 32):
            rs = self.m.predict(imgs[i:i + 32], imgsz=512, conf=conf, iou=0.7, max_det=100,
                                half=True, verbose=False)
            for r in rs:
                b = r.boxes
                out.append((b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                            b.cls.cpu().numpy().astype(int)))
        return out

    def latency_fn(self):
        return lambda img: self.m.predict(img, imgsz=512, conf=0.25, half=False, verbose=False)


class FrcnnW:
    def __init__(self, model):
        self.m = model.eval()

    def predict(self, imgs, conf=0.001):
        import torch
        self.m.eval()
        self.m.roi_heads.score_thresh = conf
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), 16):
                ts = [to_tensor(x).cuda() for x in imgs[i:i + 16]]
                with torch.autocast("cuda", dtype=torch.float16):
                    rs = self.m(ts)
                for r in rs:
                    out.append((r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy(),
                                r["labels"].cpu().numpy().astype(int) - 1))
        self.m.roi_heads.score_thresh = 0.05
        return out

    def latency_fn(self):
        import torch

        def f(img):
            with torch.no_grad():
                r = self.m([to_tensor(img).cuda()])[0]
                return {k: v.cpu() for k, v in r.items()}
        return f


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def gt_iou(b, W, H):
    import numpy as np
    g = np.array([.05 * W, .05 * H, .95 * W, .95 * H], dtype=np.float32)
    if len(b) == 0:
        return np.zeros(0)
    ix = np.clip(np.minimum(b[:, 2], g[2]) - np.maximum(b[:, 0], g[0]), 0, None)
    iy = np.clip(np.minimum(b[:, 3], g[3]) - np.maximum(b[:, 1], g[1]), 0, None)
    inter = ix * iy
    ua = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
    return inter / np.maximum(ua, 1e-9)


def evaluate(preds, classes, shapes):
    import numpy as np
    import torch
    from torchmetrics.detection import MeanAveragePrecision

    m_all = MeanAveragePrecision(iou_type="bbox", backend="pycocotools")
    m_50 = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.5], class_metrics=True,
                                backend="pycocotools")
    P, T, sc, tp, top1 = [], [], [], [], []
    for (b, s, l), c, (H, W) in zip(preds, classes, shapes):
        P.append(dict(boxes=torch.tensor(b, dtype=torch.float32).reshape(-1, 4),
                      scores=torch.tensor(s, dtype=torch.float32),
                      labels=torch.tensor(l, dtype=torch.int64)))
        T.append(dict(boxes=torch.tensor([[.05 * W, .05 * H, .95 * W, .95 * H]], dtype=torch.float32),
                      labels=torch.tensor([c], dtype=torch.int64)))
        ious = gt_iou(b, W, H)
        order = np.argsort(-s)
        matched = False
        for j in order:  # greedy, score order: one GT per image
            ok = (not matched) and ious[j] >= 0.5 and l[j] == c
            matched |= ok
            sc.append(float(s[j]))
            tp.append(bool(ok))
        if len(s):
            j = order[0]
            top1.append((float(s[j]), bool(ious[j] >= 0.5 and l[j] == c)))
        else:
            top1.append((0.0, False))
    m_all.update(P, T)
    m_50.update(P, T)
    r, r50 = m_all.compute(), m_50.compute()
    per_cls = {int(k): float(v) for k, v in zip(r50["classes"].tolist(), r50["map_per_class"].tolist())}

    N = len(classes)
    sc, tp = np.array(sc), np.array(tp, dtype=bool)
    keep = sc >= PR_THRESH
    TP, FP = int((tp & keep).sum()), int((~tp & keep).sum())
    prec = TP / max(TP + FP, 1)
    rec = TP / N

    o = np.argsort(-sc)
    ctp, cfp = np.cumsum(tp[o]), np.cumsum(~tp[o])
    hit = np.nonzero(ctp >= 0.9 * N)[0]
    if len(hit):
        i = hit[0]
        fdr90, thr90 = float(cfp[i] / (i + 1)), float(sc[o][i])
    else:
        fdr90, thr90 = float("nan"), float("nan")

    m = sc >= ECE_MIN_SCORE
    edges = np.linspace(0, 1, ECE_BINS + 1)
    idx = np.clip(np.digitize(sc[m], edges[1:-1]), 0, ECE_BINS - 1)
    bins, ece, n_m = [], 0.0, int(m.sum())
    for k in range(ECE_BINS):
        sel = idx == k
        cnt = int(sel.sum())
        acc = float(tp[m][sel].mean()) if cnt else None
        conf = float(sc[m][sel].mean()) if cnt else None
        bins.append([cnt, acc, conf])
        if cnt:
            ece += cnt / n_m * abs(acc - conf)

    t1s = np.array([x[0] for x in top1])
    t1ok = np.array([x[1] for x in top1])
    return {
        "n": N,
        "map50": float(r["map_50"]), "map": float(r["map"]), "map75": float(r["map_75"]),
        "ap50_per_class": per_cls,
        "precision": prec, "recall": rec, "tp": TP, "fp": FP,
        "fdr_at_r90": fdr90, "thr_at_r90": thr90,
        "ece": float(ece), "ece_n": n_m, "ece_bins": bins,
        "top1_acc": float(t1ok.mean()),
        "confident_wrong_rate": float(((t1s >= PR_THRESH) & ~t1ok).mean()),
        "mean_top1_conf_correct": float(t1s[t1ok].mean()) if t1ok.any() else None,
        "mean_top1_conf_wrong": float(t1s[~t1ok].mean()) if (~t1ok).any() else None,
    }


def stability(w, imgs, names, frames=30):
    """30-frame sequence per note: blur length ramps 1->25 px at a fixed angle,
    plus a random sub-pixel translation per frame (removed before measuring).
    Returns per-note RMS of std(box centre x, y), averaged over notes."""
    import cv2
    import numpy as np
    sig = []
    for img, name in zip(imgs, names):
        rng = _rng(name, "stability")
        ang = rng.uniform(0, 180)
        H, W = img.shape[:2]
        fr, sh = [], []
        for i in range(frames):
            k = int(round(1 + 24 * i / (frames - 1)))
            x = img if k < 2 else cv2.filter2D(img, -1, mb_kernel(k, ang), borderType=cv2.BORDER_REFLECT)
            dx, dy = rng.uniform(-1, 1, 2)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            fr.append(cv2.warpAffine(x, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
            sh.append((dx, dy))
        cs = []
        for (b, s, l), (dx, dy) in zip(w.predict(fr), sh):
            if len(s):
                j = int(np.argmax(s))
                cs.append(((b[j, 0] + b[j, 2]) / 2 - dx, (b[j, 1] + b[j, 3]) / 2 - dy))
        if len(cs) >= 2:
            a = np.array(cs)
            sig.append(math.sqrt(0.5 * (a[:, 0].var(ddof=1) + a[:, 1].var(ddof=1))))
    return {"mean_px": float(np.mean(sig)), "median_px": float(np.median(sig)), "n_notes": len(sig)}


def latency(fn, imgs, warm=100, n=1000):
    import numpy as np
    import torch
    for i in range(warm):
        fn(imgs[i % len(imgs)])
    ts = []
    for i in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn(imgs[i % len(imgs)])
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return {"median_ms": float(np.median(ts)), "mean_ms": float(ts.mean()),
            "p90_ms": float(np.percentile(ts, 90)), "n": n, "warmup": warm, "precision": "fp32",
            "batch": 1}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_yolo(variant, seed, yaml_path, workdir):
    import pandas as pd
    from ultralytics import YOLO
    m = YOLO(f"{variant}.pt")
    m.train(data=str(yaml_path), epochs=10, imgsz=512, batch=32, patience=3, seed=seed,
            deterministic=True, device=0, workers=4, project=str(workdir), name="train",
            exist_ok=True, plots=False, verbose=False)
    best = Path(m.trainer.best)
    df = pd.read_csv(best.parent.parent / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    return best, df.to_dict(orient="records")


def train_frcnn(seed, ds_root, val_imgs, val_cls, val_shapes, epochs=10, patience=3):
    import copy
    import random

    import cv2
    import numpy as np
    import torch
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    # One large GT box per image: the default 512-RoI / 25%-positive sampler is
    # ~all easy background, so the class head barely trains. Use 64 RoIs, 50% pos.
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
                                    min_size=512, max_size=512,
                                    box_batch_size_per_image=64, box_positive_fraction=0.5)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, len(DENOMS) + 1)
    model.cuda()
    man = json.loads((ds_root / "manifest.json").read_text())["splits"]["train"]

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(man)

        def __getitem__(self, i):
            name, c, _ = man[i]
            img = cv2.imread(str(ds_root / "train" / "images" / name))
            if random.random() < 0.5:
                img = img[:, ::-1]  # box is centred, so it is flip-invariant
            H, W = img.shape[:2]
            return to_tensor(img), {
                "boxes": torch.tensor([[.05 * W, .05 * H, .95 * W, .95 * H]], dtype=torch.float32),
                "labels": torch.tensor([c + 1], dtype=torch.int64)}

    dl = torch.utils.data.DataLoader(DS(), batch_size=16, shuffle=True, num_workers=4,
                                     drop_last=True, collate_fn=lambda b: tuple(zip(*b)),
                                     generator=torch.Generator().manual_seed(seed))
    params = [p for p in model.parameters() if p.requires_grad]
    base_lr, warm_iters = 0.01, 200
    opt = torch.optim.SGD(params, lr=base_lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    w = FrcnnW(model)
    best_fit, best_state, best_ep, bad, hist, it = -1, None, -1, 0, [], 0
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for imgs, tg in dl:
            lr = base_lr * (0.1 if ep >= 7 else 1.0)
            if it < warm_iters:
                lr *= 0.001 + (1 - 0.001) * it / warm_iters
            for g in opt.param_groups:
                g["lr"] = lr
            imgs = [x.cuda(non_blocking=True) for x in imgs]
            tg = [{k: v.cuda() for k, v in t.items()} for t in tg]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = sum(model(imgs, tg).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss); nb += 1; it += 1
        ev = evaluate(w.predict(val_imgs), val_cls, val_shapes)
        fit = 0.1 * ev["map50"] + 0.9 * ev["map"]  # same fitness Ultralytics uses
        tr_imgs = [cv2.imread(str(ds_root / "train" / "images" / x[0])) for x in man[:300]]
        tr = evaluate(w.predict(tr_imgs), [x[1] for x in man[:300]], [i.shape[:2] for i in tr_imgs])
        hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_map50": ev["map50"],
                     "val_map": ev["map"], "val_top1": ev["top1_acc"],
                     "train300_top1": tr["top1_acc"], "lr": lr})
        print(hist[-1], flush=True)
        if fit > best_fit:
            best_fit, best_ep, bad = fit, ep + 1, 0
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist, best_ep


# ----------------------------------------------------------------------------
# Stage 2: train + evaluate one (model, seed)
# ----------------------------------------------------------------------------
@app.function(image=image, gpu="T4", cpu=4.0, memory=16384, volumes={V: vol}, timeout=3 * 3600)
def job(model_name: str, seed: int, extras: bool):
    import cv2
    import torch

    import tempfile

    t0 = time.time()
    # Fresh dir per input: Modal can reuse a container after a preemption/restart.
    work = Path(tempfile.mkdtemp(prefix=f"{model_name}_s{seed}_"))
    os.chdir(work)
    local = work / "ds"
    shutil.copytree(V / "ds", local)
    yaml_path = local / "data.yaml"
    yaml_path.write_text(f"path: {local}\ntrain: train/images\nval: val/images\ntest: test/images\n"
                         f"nc: 7\nnames: {DENOMS}\n")
    man = json.loads((local / "manifest.json").read_text())["splits"]

    def load(split):
        names = [x[0] for x in man[split]]
        imgs = [cv2.imread(str(local / split / "images" / n)) for n in names]
        return names, imgs, [x[1] for x in man[split]], [im.shape[:2] for im in imgs]

    vn, vi, vc, vs = load("val")
    tn, ti, tc, ts = load("test")
    res = {"model": model_name, "seed": seed, "gpu": torch.cuda.get_device_name(0),
           "torch": torch.__version__}
    wdir = V / "weights"
    wdir.mkdir(exist_ok=True)

    if model_name == "frcnn":
        model, hist, best_ep = train_frcnn(seed, local, vi, vc, vs)
        res.update(train_history=hist, best_epoch=best_ep,
                   config={"optimizer": "SGD", "lr0": 0.01, "momentum": 0.9, "weight_decay": 1e-4,
                           "warmup_iters": 200, "lr_drop": "x0.1 from epoch 8", "epochs_max": 10,
                           "patience": 3, "batch": 16, "imgsz": 512, "amp": True,
                           "augment": "horizontal flip p=0.5",
                           "roi_sampler": "64 RoIs/img, 50% positive",
                           "params_M": sum(p.numel() for p in model.parameters()) / 1e6})
        torch.save(model.state_dict(), wdir / f"frcnn_s{seed}.pt")
        w = FrcnnW(model)
    else:
        best, hist = train_yolo(model_name, seed, yaml_path, work / "runs")
        shutil.copy(best, wdir / f"{model_name}_s{seed}.pt")
        w = YoloW(best)
        res["train_history"] = hist
        res["best_epoch"] = int(max(hist, key=lambda r: 0.1 * r["metrics/mAP50(B)"] +
                                    0.9 * r["metrics/mAP50-95(B)"])["epoch"])
        from ultralytics import YOLO
        uv = YOLO(str(best)).val(data=str(yaml_path), split="test", imgsz=512, batch=32,
                                 plots=False, verbose=False)
        res["ultralytics_test_crosscheck"] = {"map50": float(uv.box.map50), "map": float(uv.box.map),
                                              "mp": float(uv.box.mp), "mr": float(uv.box.mr)}
        res["config"] = {"params_M": sum(p.numel() for p in w.m.model.parameters()) / 1e6}
    res["train_s"] = time.time() - t0

    res["val_clean"] = evaluate(w.predict(vi), vc, vs)
    res["conditions"] = {"clean": evaluate(w.predict(ti), tc, ts)}
    for c in CORRS:
        for s in range(1, 6):
            imgs = [corrupt(im, c, s, n) for im, n in zip(ti, tn)]
            res["conditions"][f"{c}_s{s}"] = evaluate(w.predict(imgs), tc, ts)
            print(model_name, seed, c, s, round(res["conditions"][f"{c}_s{s}"]["map50"], 4), flush=True)
    if extras:
        res["latency"] = latency(w.latency_fn(), ti)
        res["stability"] = stability(w, ti, tn)
    res["elapsed_s"] = time.time() - t0
    out = V / "results"
    out.mkdir(exist_ok=True)
    txt = json.dumps(res, indent=1)
    (out / f"{model_name}_s{seed}.json").write_text(txt)
    vol.commit()
    return txt  # plain text: local side has no torch/numpy to unpickle


# ----------------------------------------------------------------------------
# Stage 3: aggregate -> LaTeX macros, table rows, figures, summary
# ----------------------------------------------------------------------------
LABEL = {"frcnn": "Faster R-CNN", "yolov8n": "YOLOv8n", "yolov8m": "YOLOv8m"}
MACRO = {"frcnn": "FR", "yolov8n": "Yn", "yolov8m": "Ym"}
COLOR = {"frcnn": "#2a78d6", "yolov8n": "#eb6834", "yolov8m": "#1baf7a"}  # validated, light
MARK = {"frcnn": "o", "yolov8n": "s", "yolov8m": "^"}
T_RT = 33.3


@app.function(image=image, cpu=2.0, memory=8192, volumes={V: vol}, timeout=1800)
def aggregate():
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import wilcoxon

    R = {}
    for f in sorted((V / "results").glob("*.json")):
        r = json.loads(f.read_text())
        R.setdefault(r["model"], {})[r["seed"]] = r
    seeds = sorted(set.intersection(*[set(R[m]) for m in MODELS]))
    man = json.loads((V / "ds" / "manifest.json").read_text())
    info = man["info"]
    conds = [f"{c}_s{s}" for c in CORRS for s in range(1, 6)]

    def per_seed(m, fn):
        return np.array([fn(R[m][s]) for s in seeds], dtype=float)

    def C(m, cond, key):
        return per_seed(m, lambda r: r["conditions"][cond][key])

    S = {}
    for m in MODELS:
        clean = C(m, "clean", "map50")
        grid = np.stack([C(m, c, "map50") for c in conds])          # 20 x seeds
        mpc = grid.mean(0)
        lat = R[m][0]["latency"]["median_ms"]
        ece_blur = C(m, "motion_blur_s5", "ece")
        speed = max(0.0, min(1.0, 1 - lat / T_RT))
        drs = 0.40 * mpc + 0.35 * (1 - ece_blur) + 0.25 * speed
        S[m] = {
            "clean_map50": clean, "clean_map": C(m, "clean", "map"),
            "fdr90": C(m, "clean", "fdr_at_r90"), "ece": C(m, "clean", "ece"),
            "prec": C(m, "clean", "precision"), "rec": C(m, "clean", "recall"),
            "top1": C(m, "clean", "top1_acc"),
            "grid": grid, "mpc": mpc, "rpc": mpc / clean,
            "blurdrop": clean - C(m, "motion_blur_s5", "map50"),
            "occdrop": clean - C(m, "occlusion_s5", "map50"),
            "ece_s5": {c: C(m, f"{c}_s5", "ece") for c in CORRS},
            "conf_wrong_s5": {c: C(m, f"{c}_s5", "confident_wrong_rate") for c in CORRS},
            "lat": lat, "lat_all": R[m][0]["latency"], "speed": speed, "drs": drs,
            "stab": R[m][0]["stability"]["mean_px"],
            "perclass": {k: per_seed(m, lambda r: r["conditions"]["clean"]["ap50_per_class"][str(k)]
                                     if str(k) in r["conditions"]["clean"]["ap50_per_class"]
                                     else r["conditions"]["clean"]["ap50_per_class"][k])
                         for k in range(7)},
            "best_epoch": per_seed(m, lambda r: r["best_epoch"]),
            "params_M": R[m][0]["config"]["params_M"],
            "train_min": per_seed(m, lambda r: r["train_s"] / 60),
            "crosscheck": [R[m][s].get("ultralytics_test_crosscheck") for s in seeds],
        }
    mean = lambda a: float(np.mean(a))
    sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else 0.0

    # Wilcoxon FR vs YOLOv8m, Holm-corrected
    stats = []
    if len(seeds) >= 5:
        tests = [("mAP@0.5, clean", S["frcnn"]["clean_map50"] * 100, S["yolov8m"]["clean_map50"] * 100),
                 ("mAP@0.5, blur S5", C("frcnn", "motion_blur_s5", "map50") * 100,
                  C("yolov8m", "motion_blur_s5", "map50") * 100),
                 ("mAP@0.5, occlusion S5", C("frcnn", "occlusion_s5", "map50") * 100,
                  C("yolov8m", "occlusion_s5", "map50") * 100),
                 ("ECE, blur S5", S["frcnn"]["ece_s5"]["motion_blur"], S["yolov8m"]["ece_s5"]["motion_blur"])]
        for name, a, b in tests:
            d = a - b
            p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b, alternative="two-sided").pvalue)
            stats.append({"test": name, "median_delta": float(np.median(d)), "p": p,
                          "fr": a.tolist(), "ym": b.tolist()})
        order = np.argsort([t["p"] for t in stats])
        k, running = len(stats), 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (k - rank) * stats[i]["p"]))
            stats[i]["p_holm"] = running

    # ---------------- LaTeX macros ----------------
    L = [f"% Generated by paper_pipeline.py aggregate. Seeds: {seeds}. Means over seeds;",
         "% test split; latency & stability from seed 0.", ""]
    def nc(name, val):
        L.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    blocks = [("clean mAP@0.5 (%)", "cleanMAP", lambda m: f"{mean(S[m]['clean_map50']) * 100:.1f}"),
              ("clean mAP@[.5:.95] (%)", "cleanMAPs", lambda m: f"{mean(S[m]['clean_map']) * 100:.1f}"),
              ("false-detection share at 0.90 recall (%)", "fpr", lambda m: f"{mean(S[m]['fdr90']) * 100:.1f}"),
              ("latency median ms, bs1, FP32, T4", "lat", lambda m: f"{S[m]['lat']:.1f}"),
              ("mPC (%)", "mpc", lambda m: f"{mean(S[m]['mpc']) * 100:.2f}"),
              ("rPC (%)", "rpc", lambda m: f"{mean(S[m]['rpc']) * 100:.2f}"),
              ("motion blur S5 drop (pp)", "blurdrop", lambda m: f"{mean(S[m]['blurdrop']) * 100:.1f}"),
              ("occlusion S5 drop (pp)", "occdrop", lambda m: f"{mean(S[m]['occdrop']) * 100:.1f}"),
              ("ECE clean", "ece", lambda m: f"{mean(S[m]['ece']):.3f}"),
              ("ECE motion blur S5", "eceblur", lambda m: f"{mean(S[m]['ece_s5']['motion_blur']):.3f}"),
              ("box-centre std px, 30 frames", "locvar", lambda m: f"{S[m]['stab']:.2f}"),
              ("DRS", "drs", lambda m: f"{mean(S[m]['drs']):.3f}"),
              ("precision @0.5 conf (%)", "prec", lambda m: f"{mean(S[m]['prec']) * 100:.1f}"),
              ("recall @0.5 conf (%)", "rec", lambda m: f"{mean(S[m]['rec']) * 100:.1f}")]
    for title, key, fn in blocks:
        L.append(f"% ---- {title} ----")
        for m in MODELS:
            mk = {"cleanMAP": "cleanMAP", "cleanMAPs": "cleanMAPs"}.get(key, key)
            nc(f"{MACRO[m]}{mk}", fn(m))
        L.append("")
    L.append("% ---- Wilcoxon (raw two-sided exact p), Faster R-CNN vs YOLOv8m ----")
    for name, t in zip(["pclean", "pblur", "pocc", "pece"], stats or [None] * 4):
        nc(name, f"{t['p']:.4g}" if t else "n/a")
    L.append("")
    pc = info["per_class"]["test"]
    L += ["% ---- Dataset ----"]
    nc("Ntotal", info["used_total"]); nc("Ntrain", info["split_counts"]["train"])
    nc("Nval", info["split_counts"]["val"]); nc("Ntest", info["split_counts"]["test"])
    nc("Nmin", min(pc.values())); nc("Nmax", max(pc.values()))
    winner = max(MODELS, key=lambda m: mean(S[m]["drs"]))
    nc("WINNER", LABEL[winner])
    macros = "\n".join(L) + "\n"

    # ---------------- table rows ----------------
    T = []
    T.append("% ===== Table: per-class AP@0.5 (test split) =====")
    for k in range(7):
        T.append(f"\\INR {DENOMS[k]} & {pc[DENOMS[k]]} & " + " & ".join(
            f"{mean(S[m]['perclass'][k]) * 100:.1f}" for m in MODELS) + " \\\\")
    T.append("\\midrule")
    T.append(f"\\textbf{{All}} & \\textbf{{{info['split_counts']['test']}}} & " + " & ".join(
        f"{mean(S[m]['clean_map50']) * 100:.1f}" for m in MODELS) + " \\\\")
    T.append("\n% ===== Table: corruption grid mAP@0.5 (%) =====")
    names = {"gaussian_noise": "Gaussian noise", "motion_blur": "Motion blur",
             "brightness": "Brightness", "occlusion": "Occlusion"}
    for ci, c in enumerate(CORRS):
        T.append(f"\\multirow{{3}}{{*}}{{{names[c]}}}")
        for m in MODELS:
            vals = [mean(S[m]["grid"][ci * 5 + s]) * 100 for s in range(5)]
            T.append(f" & {LABEL[m]:12s} & " + " & ".join(f"{v:.1f}" for v in vals) +
                     f" & {np.mean(vals):.1f} \\\\")
        T.append("\\midrule")
    T.append("\n% ===== Table: ECE by condition =====")
    T.append("Clean & " + " & ".join(f"{mean(S[m]['ece']):.3f}" for m in MODELS) + " \\\\")
    for c in CORRS:
        T.append(f"{names[c]} (S5) & " + " & ".join(f"{mean(S[m]['ece_s5'][c]):.3f}" for m in MODELS) + " \\\\")
    T.append("\n% ===== Table: DRS decomposition =====")
    for m in MODELS:
        T.append(f"{LABEL[m]} & {mean(S[m]['mpc']):.3f} & {1 - mean(S[m]['ece_s5']['motion_blur']):.3f} & "
                 f"{S[m]['speed']:.3f} & {mean(S[m]['drs']):.3f} \\\\")
    if stats:
        T.append("\n% ===== Table: Wilcoxon, Faster R-CNN vs YOLOv8m (Delta = FR - Ym) =====")
        for t in stats:
            dec = 3 if "ECE" in t["test"] else 2
            T.append(f"{t['test']:24s} & {t['median_delta']:+.{dec}f} & {t['p']:.4g} & "
                     f"{'Yes' if t['p_holm'] < 0.05 else 'No'} \\\\")
    tables = "\n".join(T) + "\n"

    # ---------------- figures ----------------
    fig_dir = V / "figures"
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6})
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.0), sharey=True)
    x = np.arange(6)
    for ci, (c, ax) in enumerate(zip(CORRS, axes)):
        for m in MODELS:
            mu = [mean(S[m]["clean_map50"]) * 100] + [mean(S[m]["grid"][ci * 5 + s]) * 100 for s in range(5)]
            er = [sd(S[m]["clean_map50"]) * 100] + [sd(S[m]["grid"][ci * 5 + s]) * 100 for s in range(5)]
            ax.errorbar(x, mu, yerr=er if len(seeds) > 1 else None, color=COLOR[m], marker=MARK[m],
                        ms=4, lw=1.5, capsize=2, label=LABEL[m])
        ax.set_title(names[c], fontsize=8.5)
        ax.set_xticks(x, ["clean", "S1", "S2", "S3", "S4", "S5"], fontsize=7)
    axes[0].set_ylabel("mAP@0.5 (%)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    plt.tight_layout(pad=0.3)
    plt.savefig(fig_dir / "robustness_curves.png", dpi=300)
    plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.2), sharex=True, sharey=True)
    centers = (np.arange(ECE_BINS) + 0.5) / ECE_BINS
    for j, m in enumerate(MODELS):
        for i, (cond, title) in enumerate([("clean", "clean"), ("motion_blur_s5", "motion blur S5")]):
            ax = axes[i, j]
            b = R[m][0]["conditions"][cond]["ece_bins"]
            acc = np.array([v[1] if v[0] else np.nan for v in b])
            ax.bar(centers, np.nan_to_num(acc), width=1 / ECE_BINS - 0.006, color=COLOR[m],
                   edgecolor="none", label="accuracy")
            ax.plot([0, 1], [0, 1], ls="--", color="#52514e", lw=1)
            e = R[m][0]["conditions"][cond]["ece"]
            ax.set_title(f"{LABEL[m]}, {title}  (ECE {e:.3f})", fontsize=8)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            if i == 1:
                ax.set_xlabel("confidence")
            if j == 0:
                ax.set_ylabel("accuracy")
    plt.tight_layout(pad=0.3)
    plt.savefig(fig_dir / "reliability_diagrams.png", dpi=300)
    plt.close()

    plt.rcParams.update({"axes.grid": False})
    name = next(x[0] for x in man["splits"]["test"] if x[1] == DENOMS.index("500"))
    img = cv2.imread(str(V / "ds" / "test" / "images" / name))
    h, w = img.shape[:2]
    fig, ax = plt.subplots(4, 5, figsize=(7.16, 7.16 / 5 * h / w * 4 + 0.4))
    for r, c in enumerate(CORRS):
        for s in range(1, 6):
            a = ax[r, s - 1]
            a.imshow(cv2.cvtColor(corrupt(img, c, s, name), cv2.COLOR_BGR2RGB))
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if r == 0:
                a.set_title(f"S{s}", fontsize=8)
            if s == 1:
                a.set_ylabel(names[c].replace(" ", "\n"), fontsize=7)
    plt.subplots_adjust(wspace=0.03, hspace=0.05, left=0.07, right=1, top=0.95, bottom=0)
    plt.savefig(fig_dir / "corruption_progression.png", dpi=300)
    plt.close()

    # ---------------- summary ----------------
    summary = {"seeds": seeds, "winner_by_drs": LABEL[winner], "dataset": info, "wilcoxon": stats,
               "per_model": {}}
    for m in MODELS:
        s = S[m]
        summary["per_model"][m] = {
            "clean_map50": [mean(s["clean_map50"]), sd(s["clean_map50"])],
            "clean_map": [mean(s["clean_map"]), sd(s["clean_map"])],
            "precision": mean(s["prec"]), "recall": mean(s["rec"]), "top1_acc": mean(s["top1"]),
            "fdr_at_r90": mean(s["fdr90"]), "ece_clean": mean(s["ece"]),
            "ece_s5": {c: mean(v) for c, v in s["ece_s5"].items()},
            "confident_wrong_rate_s5": {c: mean(v) for c, v in s["conf_wrong_s5"].items()},
            "mpc": [mean(s["mpc"]), sd(s["mpc"])], "rpc": [mean(s["rpc"]), sd(s["rpc"])],
            "blur_drop_pp": mean(s["blurdrop"]) * 100, "occ_drop_pp": mean(s["occdrop"]) * 100,
            "latency": s["lat_all"], "speednorm": s["speed"], "stability_px": s["stab"],
            "drs": [mean(s["drs"]), sd(s["drs"])],
            "best_epoch_per_seed": s["best_epoch"].tolist(), "params_M": s["params_M"],
            "train_minutes_per_seed": s["train_min"].tolist(),
            "ultralytics_crosscheck": s["crosscheck"],
            "train_history_seed0": R[m][0]["train_history"],
            "config": R[m][0].get("config"),
        }
    vol.commit()
    out = {"results_macros.tex": macros, "results_tables.tex": tables,
           "summary.json": json.dumps(summary, indent=1)}
    figs = {p.name: p.read_bytes() for p in fig_dir.glob("*.png")}
    return out, figs


@app.local_entrypoint()
def main(stage: str = "prep", seeds: str = "0", models: str = ",".join(MODELS)):
    here = Path(__file__).parent / "paper_results"
    here.mkdir(exist_ok=True)
    if stage == "prep":
        info = prepare.remote()
        print(json.dumps(info, indent=1))
        (here / "dataset_info.json").write_text(json.dumps(info, indent=1))
    elif stage == "train":
        sl = [int(s) for s in seeds.split(",")]
        calls = [(m, s, s == 0) for s in sl for m in models.split(",")]
        for (m, s, _), r in zip(calls, job.starmap(calls, return_exceptions=True)):
            if isinstance(r, Exception):
                print(f"FAILED {m} seed {s}: {r!r}")
                continue
            r = json.loads(r)
            (here / f"{m}_s{s}.json").write_text(json.dumps(r, indent=1))
            c = r["conditions"]
            print(f"DONE {m} seed {s}: clean mAP50={c['clean']['map50']:.4f} "
                  f"blurS5={c['motion_blur_s5']['map50']:.4f} occS5={c['occlusion_s5']['map50']:.4f} "
                  f"ECE={c['clean']['ece']:.4f} elapsed={r['elapsed_s'] / 60:.1f} min")
    elif stage == "aggregate":
        texts, figs = aggregate.remote()
        for k, v in texts.items():
            (here / k).write_text(v)
        for k, v in figs.items():
            (here / k).write_bytes(v)
        print(texts["results_macros.tex"])
        print(texts["results_tables.tex"])
    else:
        raise SystemExit(f"unknown stage {stage}")
