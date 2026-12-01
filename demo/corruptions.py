"""The paper's corruption functions, loaded from paper_pipeline.py.

The demo and the benchmark share one implementation, so a test note at a given
severity is byte-identical to the image the paper scored.
"""
import ast
import math
import zlib
from pathlib import Path

HERE = Path(__file__).parent
_SRC = next(p for p in (HERE / "paper_pipeline.py", HERE.parent / "paper_pipeline.py") if p.exists())
_KEEP = {"PARAMS", "_rng", "mb_kernel", "corrupt"}
_tree = ast.parse(_SRC.read_text())
_mod = ast.Module(body=[n for n in _tree.body
                        if (isinstance(n, ast.FunctionDef) and n.name in _KEEP) or
                        (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in _KEEP for t in n.targets))],
                  type_ignores=[])
_ns = {"math": math, "zlib": zlib}
exec(compile(_mod, str(_SRC), "exec"), _ns)

corrupt = _ns["corrupt"]
PARAMS = _ns["PARAMS"]
CORRUPTIONS = ["gaussian_noise", "motion_blur", "brightness", "occlusion"]
