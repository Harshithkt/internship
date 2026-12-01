# Does Capacity Buy Reliability?

Robustness and calibration of YOLOv8 detectors for assistive Indian currency recognition
under visual degradation. IEEE Computer Society Bangalore Chapter Internship and Mentorship
Program (IAMPro) 2026.

Harshith K T, Likhitha K M, Krupa G (R V University, Bengaluru) · Mentor: Dr. Usha J (RVCE)

## Summary

Apps that read banknotes aloud for blind and low-vision users run small single-stage
detectors. We compare YOLOv8n (3.0M parameters) and YOLOv8m (25.9M) on the Kaggle Indian
Currency Notes dataset under four corruptions at five severities (sensor noise, hand-shake
blur, dim light, occlusion), over 4 and 3 training runs.

| Mean over runs, held-out test split | YOLOv8n | YOLOv8m |
|---|---|---|
| Clean mAP@0.5 | 96.4 ± 0.6 | 93.2 ± 2.1 |
| Mean mAP@0.5 over 20 corrupted conditions (mPC) | 71.4 ± 1.3 | 70.7 ± 2.1 |
| ECE, sensor noise severity 5 | 0.412 ± 0.144 | 0.779 ± 0.016 |
| Confidently wrong answers, sensor noise severity 5 | 47.1% | 85.2% |
| Latency, NVIDIA T4, FP32, batch 1 | 8.6 ms | 10.4 ms |

The larger model is no more robust, is consistently worse calibrated, and helps only under
occlusion. YOLOv8n ranks first on the Deployment Readiness Score under every weighting tested.
See the paper for the full protocol, statistics and limitations.

## Repository

| Path | What it is |
|---|---|
| `paper_yolo/paper_yolo.pdf` | The paper (IEEE conference format) |
| `paper_yolo/` | LaTeX source, figures and `build_paper.py`, which computes every number from the results |
| `paper_pipeline.py` | Experiment pipeline run on Modal: dataset build, corruptions, training, evaluation |
| `paper_results/` | Per-run results (`yolov8n_s*.json`, `yolov8m_s*.json`), dataset split and info |
| `demo/` | Project website and live demo (FastAPI + static site); see `demo/README.md` |
| `dashboard_data/` | Data files and page for the interactive results dashboard |
| `IAMPro_Full_Training_Pipeline_Colab.ipynb` | Original Colab training notebook |
| `modal_run.py` | Runs the Colab notebook on Modal |

## Reproduce

```bash
pip install modal && modal setup
modal run paper_pipeline.py --stage prep
modal run paper_pipeline.py --stage train --seeds 0 --models yolov8n,yolov8m
cd paper_yolo && python build_paper.py     # numbers, figures, paper_yolo.tex
```

Run the website and live demo locally:

```bash
cd demo
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn server:app --port 8000
```

## Data

Indian Currency Note Images Dataset 2020, V. Mane, Kaggle:
https://www.kaggle.com/datasets/vishalmane109/indian-currency-note-images-dataset-2020.
`demo/samples/` holds 14 test-split images from it for the demo.
