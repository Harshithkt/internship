# Note Check

Project site and live demo for *Does Capacity Buy Reliability? Robustness and
Calibration of YOLOv8 Detectors for Assistive Indian Currency Recognition under Visual
Degradation* (IEEE CS Bangalore Chapter IAMPro 2026). It compares YOLOv8n and YOLOv8m.

The site has two parts:

- **Static results** (`site/`): findings, robustness explorer, calibration, the
  Deployment Readiness Score lab, per-class and per-seed detail, method, limits and
  citation, averaged over all completed training runs (4 YOLOv8n, 3 YOLOv8m).
  Works on any static host.
- **Live demo** (`server.py`): runs YOLOv8n and YOLOv8m on a note photo
  (test sample, upload or camera), applies the paper's own damage functions, and
  shows each model's answer, confidence, per-denomination scores and a severity
  sweep. When no server answers, the demo section explains how to start it.

## Run locally

```bash
cd demo
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn server:app --port 8000
# open http://localhost:8000
```

Needs `weights/yolov8n_s0.pt` and `weights/yolov8m_s0.pt` (from the paper's seed-0 runs) and `../paper_pipeline.py` (the damage code).
The camera works on `localhost` or over HTTPS.

## Rebuild the results data

After new runs land in `../paper_results/`:

```bash
.venv/bin/python build_site_data.py
```

This rewrites `site/data/site_data.json`, the gallery tiles in `site/img/gallery/` and
copies `../paper_yolo/paper_yolo.pdf` to `site/paper.pdf`.

## Publish

- **Results only:** upload the `site/` folder to GitHub Pages, Netlify or any static
  host. The live demo section shows setup instructions instead of the models.
- **With the live demo:** the models need a Python server with about 1.5 GB of RAM.
  `Dockerfile` builds one; build it from the repository root:

  ```bash
  docker build -f demo/Dockerfile -t note-check .
  docker run -p 8000:8000 note-check
  ```

  The image can be deployed to any container host (for example Hugging Face Spaces
  with the Docker SDK, Render or Fly.io). The Dockerfile has not been built or tested yet.

The two weight files are 6 MB and 52 MB, under GitHub's 100 MB per-file limit.
