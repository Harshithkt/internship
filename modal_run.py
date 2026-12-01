"""Run IAMPro_Full_Training_Pipeline_Colab.ipynb on Modal (T4 GPU).

Usage:  modal run modal_run.py
Outputs land in ./modal_outputs/
Cost cap: the function has a hard 2h timeout. T4 ($0.59/h) + 4 CPU + 16 GiB
for 2h is roughly $1.8 worst case, well under the $10 budget.
"""
import json
from pathlib import Path

import modal

NOTEBOOK = Path(__file__).parent / "IAMPro_Full_Training_Pipeline_Colab.ipynb"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "ultralytics==8.3.40",
        "kagglehub",
        "opencv-python-headless",
        "albumentations",
        "seaborn",
        "scipy",
        "scikit-learn",
        "pandas",
        "matplotlib",
        "tqdm",
    )
)

app = modal.App("iampro-training", image=image)


def build_script() -> str:
    nb = json.loads(NOTEBOOK.read_text())
    parts = ["import matplotlib\nmatplotlib.use('Agg')\n"]
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        s = src.strip()
        if s == "!nvidia-smi":
            src = "import subprocess; subprocess.run(['nvidia-smi'])"
        elif s.startswith("!pip"):
            continue  # deps baked into the image
        elif "google.colab" in src:
            continue  # Colab upload/download helpers
        # Bug fix: Ultralytics names the 2nd run 'train2', not 'train-2'.
        src = src.replace(
            "YOLO('./runs/detect/train/weights/best.pt')",
            "YOLO(str(yolov8n.trainer.save_dir / 'weights' / 'best.pt'))",
        ).replace(
            "YOLO('./runs/detect/train-2/weights/best.pt')",
            "YOLO(str(yolov8m.trainer.save_dir / 'weights' / 'best.pt'))",
        )
        parts.append(f"print('\\n########## CELL {i} ##########', flush=True)\n{src}\n")
    return "\n".join(parts)


@app.function(gpu="T4", cpu=4.0, memory=16384, timeout=2 * 60 * 60)
def run_pipeline(script: str) -> dict:
    import os
    import traceback

    work = Path("/root/work")
    work.mkdir(exist_ok=True)
    os.chdir(work)
    error = None
    try:
        exec(compile(script, "notebook", "exec"), {"__name__": "__main__"})
    except Exception:
        error = traceback.format_exc()
        print(error)

    out = {}
    wanted = ["training_results.json", "model_results.csv", "training_results.png",
              "evaluation_results.json"]
    for name in wanted:
        p = work / name
        if p.exists():
            out[name] = p.read_bytes()
    for p in (work / "runs").rglob("*") if (work / "runs").exists() else []:
        if p.is_file() and (p.suffix in {".png", ".csv", ".jpg", ".yaml"} or p.name == "best.pt"):
            out[str(p.relative_to(work))] = p.read_bytes()
    return {"files": out, "error": error}


@app.local_entrypoint()
def main():
    result = run_pipeline.remote(build_script())
    dest = Path(__file__).parent / "modal_outputs"
    for name, data in result["files"].items():
        f = dest / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    print(f"\nSaved {len(result['files'])} files to {dest}")
    if result["error"]:
        print("PIPELINE FAILED:\n" + result["error"])
