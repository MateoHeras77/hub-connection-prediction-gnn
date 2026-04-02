"""Utility functions for the hub connection prediction project."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return the best available torch device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Airport metadata
# ---------------------------------------------------------------------------

REGIONS = ["North America", "Europe", "Asia-Pacific", "Latin America", "Middle East", "Africa"]

SIZE_CATEGORIES = ["Large Hub", "Medium Hub", "Small Hub", "Non-Hub"]

# Realistic IATA codes for simulated network (YYZ-centric hub-and-spoke)
HUB = "YYZ"

DOMESTIC_AIRPORTS = [
    "YVR", "YUL", "YOW", "YWG", "YEG", "YYC", "YHZ", "YQB", "YXE", "YQR",
    "YQT", "YFC", "YYJ", "YXU", "YLW", "YQG", "YDF", "YYT", "YZF", "YXY",
]

INTERNATIONAL_AIRPORTS = [
    "JFK", "LAX", "ORD", "MIA", "SFO", "LHR", "CDG", "FRA", "AMS", "NRT",
    "ICN", "PEK", "DXB", "DOH", "SIN", "HKG", "GRU", "MEX", "CUN", "BOG",
    "LIM", "SCL", "EZE", "PTY", "SJU", "BDA", "NAS", "ADD", "JNB", "CAI",
]

ALL_AIRPORTS = [HUB] + DOMESTIC_AIRPORTS + INTERNATIONAL_AIRPORTS

AIRPORT_REGION_MAP: dict[str, str] = {}
for code in [HUB] + DOMESTIC_AIRPORTS:
    AIRPORT_REGION_MAP[code] = "North America"
for code in ["LHR", "CDG", "FRA", "AMS"]:
    AIRPORT_REGION_MAP[code] = "Europe"
for code in ["NRT", "ICN", "PEK", "SIN", "HKG"]:
    AIRPORT_REGION_MAP[code] = "Asia-Pacific"
for code in ["GRU", "MEX", "CUN", "BOG", "LIM", "SCL", "EZE", "PTY", "SJU"]:
    AIRPORT_REGION_MAP[code] = "Latin America"
for code in ["DXB", "DOH", "CAI"]:
    AIRPORT_REGION_MAP[code] = "Middle East"
for code in ["ADD", "JNB"]:
    AIRPORT_REGION_MAP[code] = "Africa"
for code in ["JFK", "LAX", "ORD", "MIA", "SFO", "BDA", "NAS"]:
    AIRPORT_REGION_MAP[code] = "North America"
