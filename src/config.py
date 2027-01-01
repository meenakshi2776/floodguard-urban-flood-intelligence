"""Shared constants: paths, the cities FloodGuard covers, and category lists."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
ASSET_DIR = ROOT / "assets"

APP_NAME = "FloodGuard"
TAGLINE = "Understand Flood Risks. Prepare Better. Protect Communities."
AUTHOR = "Meenakshi Singanamala"
AUTHOR_URL = "https://github.com/meenakshi2776"
REPO_URL = "https://github.com/meenakshi2776/floodguard-urban-flood-intelligence"

DISCLAIMER = (
    "FloodGuard is an informational risk-analysis tool. It does not issue official flood "
    "warnings and cannot tell you that a place is safe. In an emergency call 112 and follow "
    "IMD, NDMA and local authority instructions."
)


@dataclass(frozen=True)
class City:
    """A city with bundled rainfall. Coordinates are the points sent to Open-Meteo."""

    name: str
    state: str
    lat: float
    lon: float
    # Regular expression matched against the "Districts" column of the flood inventory.
    district_pattern: str


CITIES: dict[str, City] = {
    c.name: c
    for c in [
        City("Ahmedabad", "Gujarat", 23.02, 72.57, r"ahmadabad|ahmedabad"),
        City("Bengaluru", "Karnataka", 12.97, 77.59, r"bangalore|bengaluru"),
        City("Chennai", "Tamil Nadu", 13.08, 80.27, r"chennai|madras"),
        City("Delhi", "Delhi", 28.61, 77.21, r"delhi"),
        City("Hyderabad", "Telangana", 17.39, 78.49, r"hyderabad"),
        City("Jaipur", "Rajasthan", 26.91, 75.79, r"\bjaipur\b"),
        City("Kolkata", "West Bengal", 22.57, 88.36, r"kolkata|calcutta"),
        City("Lucknow", "Uttar Pradesh", 26.85, 80.95, r"lucknow"),
        City("Mumbai", "Maharashtra", 19.08, 72.88, r"mumbai"),
        City("Pune", "Maharashtra", 18.52, 73.86, r"\bpune\b"),
    ]
}

INCIDENT_CATEGORIES = [
    "Road waterlogging",
    "Street flooding",
    "Drainage overflow",
    "Blocked drainage",
    "River or lake overflow",
    "Other water-related incident",
]
REPORT_STATUSES = ["Submitted", "Under Review", "Verified", "Resolved", "Rejected"]
OPEN_STATUSES = ["Submitted", "Under Review", "Verified"]

# IMD daily rainfall intensity classes (mm in 24 hours).
HEAVY_MM = 64.5
VERY_HEAVY_MM = 115.6
EXTREME_MM = 204.5

RISK_LEVELS = ["Low Risk", "Moderate Risk", "High Risk"]
NO_DATA = "Insufficient Data"
