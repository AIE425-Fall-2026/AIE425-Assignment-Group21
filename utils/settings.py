"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: utils/settings.py (Track D - Central Experimental Configuration)

Defines relative project paths, the fixed random seed (425), experimental grids,
and shared I/O and timing helpers for the MovieLens 1M study.
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 220,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "sans-serif",
    "font.size": 9.5,
})

RANDOM_SEED = 425

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_FOLDER = PROJECT_ROOT / "dataset"
RESULTS_FOLDER = PROJECT_ROOT / "results"
SPLITS_FOLDER = RESULTS_FOLDER / "splits"
SEC1_FOLDER = RESULTS_FOLDER / "section1"
SEC2_FOLDER = RESULTS_FOLDER / "section2"
SEC3_FOLDER = RESULTS_FOLDER / "section3"
FINAL_FOLDER = RESULTS_FOLDER / "final"

DATASET_SOURCE_URL = "https://grouplens.org/datasets/movielens/1m/"
RAW_RATINGS_DAT = DATASET_FOLDER / "ratings.dat"
RAW_MOVIES_DAT = DATASET_FOLDER / "movies.dat"
RAW_USERS_DAT = DATASET_FOLDER / "users.dat"

CLEAN_RATINGS_GZ = DATASET_FOLDER / "ratings_clean.csv.gz"
CLEAN_MOVIES_CSV = DATASET_FOLDER / "movies_clean.csv"
CLEAN_USERS_CSV = DATASET_FOLDER / "users_clean.csv"
PREP_SUMMARY_JSON = DATASET_FOLDER / "preprocessing_summary.json"

TEST_RATIO = 0.20
VALID_RATIO = 0.20
TARGET_USER_COUNT = 30
MIN_TRAIN_RATINGS_TARGET = 20
MIN_TEST_RATINGS_TARGET = 10

SCALE_MIN = 1.0
SCALE_MAX = 5.0
MIN_OVERLAP = 2
DEFAULT_TOPK = 10
BETA_CANDIDATES = [5, 10, 20, 40]
NEIGHBOR_K_GRID = [5, 10, 20, 40]
CLUSTER_K_GRID = [5, 10, 15, 20, 30, 50]

UB_MEASURES = ["RC", "MC", "PC"]
MEASURE_LABELS = {
    "RC": "Raw Cosine",
    "MC": "Mean-Centered Cosine",
    "PC": "Pearson Correlation",
    "ACOS": "Adjusted Cosine (Item)",
}

KMEANS_RESTARTS = 10
KMEANS_MAX_STEPS = 300
KMEANS_SHIFT_TOL = 1e-6
BENCHMARK_REPEATS = 5
ZERO_TOL = 1e-9


def init_result_folders():
    """Ensure all standard output folders exist."""
    for folder in (SPLITS_FOLDER, SEC1_FOLDER, SEC2_FOLDER, SEC3_FOLDER, FINAL_FOLDER):
        folder.mkdir(parents=True, exist_ok=True)


def write_csv(df: pd.DataFrame, target: Path, float_fmt: str = "%.17g"):
    """Write a DataFrame to CSV with full precision retained."""
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False, float_format=float_fmt)


def write_json(payload, target: Path):
    """Serialize a Python dict/list to UTF-8 formatted JSON."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(source: Path):
    """Load a UTF-8 JSON file."""
    return json.loads(source.read_text(encoding="utf-8"))


def export_plot(fig, target: Path):
    """Save a Matplotlib figure cleanly and close it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def section_header(title: str):
    """Print a clean progress banner."""
    bar = "=" * 76
    print(f"\n{bar}\n  {title}\n{bar}")


class StageWatch:
    """Wall-clock and CPU-time context manager for empirical runtime measurements."""
    def __enter__(self):
        self._w0 = time.perf_counter()
        self._c0 = time.process_time()
        self.wall = 0.0
        self.cpu = 0.0
        return self

    def __exit__(self, *exc):
        self.wall = time.perf_counter() - self._w0
        self.cpu = time.process_time() - self._c0
