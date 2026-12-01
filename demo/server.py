"""Note Check: project site and live demo for the IAMPro YOLOv8 currency-detector study.

    cd demo && .venv/bin/uvicorn server:app --port 8000
    open http://localhost:8000

Serves the static site in site/ and a small API that runs the two trained
detectors, YOLOv8n and YOLOv8m (seed-0 weights in weights/), on CPU. Damage comes from the paper's own
corruption code (corruptions.py), so a test note at a given severity is the exact
image the benchmark scored.
"""
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from corruptions import CORRUPTIONS, corrupt

HERE = Path(__file__).parent
DENOMS = ["10", "20", "50", "100", "200", "500", "2000"]
KIND = {"yolov8n": "nano", "yolov8m": "medium"}
MAX_SIDE = 512
MAX_UPLOAD = 15 * 1024 * 1024
torch.set_grad_enabled(False)


def load_models():
    from ultralytics import YOLO

    return {
        "yolov8n": ("YOLOv8n", YOLO(str(HERE / "weights" / "yolov8n_s0.pt"))),
        "yolov8m": ("YOLOv8m", YOLO(str(HERE / "weights" / "yolov8m_s0.pt"))),
    }


MODELS = load_models()
SAMPLES = json.loads((HERE / "samples" / "samples.json").read_text())
SAMPLE_LABEL = {s["file"]: s["label"] for s in SAMPLES}


def detect(key, img):
    """(boxes xyxy, scores, class ids 0..6) for a BGR image."""
    _, model = MODELS[key]
    r = model.predict(img, imgsz=512, conf=0.01, iou=0.7, max_det=100, verbose=False, device="cpu")[0]
    b = r.boxes
    return b.xyxy.numpy(), b.conf.numpy(), b.cls.numpy().astype(int)


def read_note(key, img):
    """Top answer, its box, and the best score each denomination received."""
    H, W = img.shape[:2]
    t = time.perf_counter()
    boxes, scores, cls = detect(key, img)
    ms = (time.perf_counter() - t) * 1000
    best = {d: 0.0 for d in DENOMS}
    where = {}
    for b, s, c in zip(boxes, scores, cls):
        d = DENOMS[int(c)]
        if s > best[d]:
            best[d], where[d] = float(s), b
    top = max(DENOMS, key=lambda d: best[d])
    if best[top] <= 0:
        top = None
    box = None
    if top:
        b = where[top]
        box = [float(b[0] / W), float(b[1] / H), float(b[2] / W), float(b[3] / H)]
    return {"model": key, "label": MODELS[key][0], "kind": KIND[key], "denomination": top,
            "confidence": best[top] if top else 0.0, "box": box,
            "scores": [round(best[d], 4) for d in DENOMS], "ms": round(ms, 1)}


def jpeg_url(img, width=None, quality=90):
    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def decode(raw: bytes):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "That file isn't an image this demo can read. Try a JPEG or PNG photo.")
    h, w = img.shape[:2]
    sc = MAX_SIDE / max(h, w)
    if sc < 1:
        img = cv2.resize(img, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
    return img


async def load_source(sample: str, image: UploadFile | None):
    if sample:
        if sample not in SAMPLE_LABEL:
            raise HTTPException(404, "That sample note isn't in this demo.")
        return decode((HERE / "samples" / sample).read_bytes()), sample, SAMPLE_LABEL[sample]
    if image is not None:
        raw = await image.read()
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, "That photo is larger than 15 MB. Try a smaller one.")
        return decode(raw), "upload", None
    raise HTTPException(400, "Choose a sample note, upload a photo or take one with the camera first.")


def check_damage(corruption: str, severity: int):
    if corruption == "none":
        return
    if corruption not in CORRUPTIONS or not 0 <= severity <= 5:
        raise HTTPException(400, "Pick a damage type and a severity from 1 to 5.")


app = FastAPI(title="Note Check")


@app.get("/api/health")
def health():
    return {"ok": True, "models": [{"model": k, "label": v[0], "kind": KIND[k]} for k, v in MODELS.items()]}


@app.get("/api/samples")
def samples():
    return [{"file": s["file"], "label": s["label"], "url": f"/samples/{s['file']}"} for s in SAMPLES]


@app.post("/api/predict")
async def predict(corruption: str = Form("none"), severity: int = Form(0),
                  sample: str = Form(""), image: UploadFile | None = File(None)):
    check_damage(corruption, severity)
    base, key, truth = await load_source(sample, image)
    img = corrupt(base, corruption, severity, key) if corruption != "none" and severity > 0 else base
    return {"truth": truth, "corruption": corruption, "severity": severity,
            "original": jpeg_url(base), "image": jpeg_url(img),
            "results": [read_note(k, img) for k in MODELS]}


@app.post("/api/sweep")
async def sweep(corruption: str = Form(...), sample: str = Form(""), image: UploadFile | None = File(None)):
    if corruption not in CORRUPTIONS:
        raise HTTPException(400, "Pick a damage type to sweep.")
    base, key, truth = await load_source(sample, image)
    frames = []
    for s in range(6):
        img = corrupt(base, corruption, s, key) if s else base
        reads = []
        for k in MODELS:
            r = read_note(k, img)
            reads.append({"model": k, "denomination": r["denomination"], "confidence": r["confidence"],
                          "truth_score": r["scores"][DENOMS.index(truth)] if truth else None})
        frames.append({"severity": s, "thumb": jpeg_url(img, width=220, quality=80), "results": reads})
    return {"truth": truth, "corruption": corruption, "frames": frames}


app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")
app.mount("/", StaticFiles(directory=HERE / "site", html=True), name="site")
