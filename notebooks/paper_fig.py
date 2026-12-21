
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import paper_style2 as ps
import project_config as cfg

PAPER_DIR = cfg.FIGURES_DIR / "paper"
SINGLE, DOUBLE = 3.35, 7.1          # inches: 85 mm and 180 mm

def setup(theme):
    t = ps.apply(theme)
    p = t["palette"]
    t["pipe_colors"] = {"N2": p[0], "N6": p[1], "N0": p[2], "nested": "#222222", "v2": "#8A8A8A"}
    t["pipe_labels"] = {"N2": "N2 (primary)", "N6": "N6 (all features)", "N0": "N0 (no sub-band)",
                        "nested": "Nested selection", "v2": "v2 reference"}
    t["pipe_markers"] = {"N2": "o", "N6": "s", "N0": "^", "nested": "D", "v2": "x"}
    t["dur_colors"] = ps.dur_colors(4)
    return t

def pipe_key(label):
    if label.startswith("NESTED"): return "nested"
    if label.startswith("v2"): return "v2"
    return label.split("_")[0]

def save(fig, name, theme):
    d = PAPER_DIR / theme
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = d / f"{name}.{ext}"
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite: {p}")
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{name}.{ext}")
    return d / f"{name}.pdf"
