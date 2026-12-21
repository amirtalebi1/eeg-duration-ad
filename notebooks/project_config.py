"""Central configuration for the EEG recording-duration study.
Imported by every notebook so paths, seeds and design constants live in one place."""

import json
import os
import platform
import sys
from pathlib import Path

# ---------------------------------------------------------------- Paths
# Edit only here.
# Repository version: paths are relative to the repository root.
# Put ds004504 in <repo>/datasets/ds004504, or set the environment variable DS004504_ROOT.
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = Path(os.environ.get("DS004504_ROOT", REPO_ROOT / "datasets" / "ds004504"))
PROJECT_DIR = REPO_ROOT / "outputs"

DATA_DIR = PROJECT_DIR / "data"        # manifests, feature tables, predictions
TABLES_DIR = PROJECT_DIR / "tables"    # tables reported in the paper
FIGURES_DIR = PROJECT_DIR / "figures"  # figures reported in the paper
LOGS_DIR = PROJECT_DIR / "logs"        # environment and run logs

for _directory in (DATA_DIR, TABLES_DIR, FIGURES_DIR, LOGS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- Design
RANDOM_STATE = 42
DURATIONS = (30, 60, 120, 240)       # seconds
N_SPLITS = 5                         # CV folds
N_REPEATS = 10                       # CV repetitions
N_BOOTSTRAP = 2000
GROUP_MAP = {"A": "AD", "C": "CN", "F": "FTD"}


# ---------------------------------------------------------------- Helpers
def save_table(df, name, index=False):
    """Save a DataFrame as CSV in the tables folder and return the path."""
    path = TABLES_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


def save_figure(fig, name, dpi=300):
    """Save a matplotlib figure as PNG and PDF in the figures folder."""
    for extension in ("png", "pdf"):
        fig.savefig(
            FIGURES_DIR / f"{name}.{extension}",
            dpi=dpi,
            bbox_inches="tight",
        )


def log_environment(notebook_name):
    """Write Python and package versions to the logs folder; return them."""
    import importlib

    packages = [
        "numpy", "pandas", "scipy", "sklearn",
        "mne", "matplotlib", "xgboost",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.import_module(package).__version__
        except Exception:
            versions[package] = "not installed"

    info = {
        "notebook": notebook_name,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "random_state": RANDOM_STATE,
        "packages": versions,
    }
    path = LOGS_DIR / f"environment_{notebook_name}.json"
    path.write_text(json.dumps(info, indent=2))
    return info
