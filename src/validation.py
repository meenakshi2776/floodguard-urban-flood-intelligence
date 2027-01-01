"""Validation of user input: rainfall CSVs, coordinates, images and report text."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_CSV_BYTES = 10 * 1024 * 1024
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_STORED_SIDE = 1600
IMAGE_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "webp"]
DESCRIPTION_LIMITS = (10, 1000)
LOCALITY_LIMITS = (2, 120)


class ValidationError(ValueError):
    """Input that cannot be used. The message is written for the person using the app."""


@dataclass
class Issue:
    level: str  # "error", "warning" or "info"
    message: str


@dataclass
class CheckedData:
    data: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)
    set_aside: pd.DataFrame = field(default_factory=pd.DataFrame)  # rows not used, with a reason


def validate_coordinates(lat: float | None, lon: float | None) -> tuple[float, float] | None:
    """Return a valid pair, None when both are blank, or raise."""
    if lat is None and lon is None:
        return None
    if lat is None or lon is None:
        raise ValidationError("Enter both latitude and longitude, or leave both blank.")
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):  # also rejects NaN
        raise ValidationError("Latitude must be between -90 and 90, and longitude between -180 and 180.")
    if lat == 0 and lon == 0:
        raise ValidationError("0, 0 is in the Atlantic Ocean. Check the coordinates or leave them blank.")
    return round(lat, 6), round(lon, 6)


def parse_coordinates(text: str) -> tuple[float, float] | None:
    """Read 'lat, lon' typed into a search box. None means it is not a coordinate pair."""
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*", text or "")
    return validate_coordinates(float(m[1]), float(m[2])) if m else None


def clean_text(value: str, limits: tuple[int, int], label: str) -> str:
    """Strip control characters and enforce a length range."""
    value = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", value or "").strip()
    lo, hi = limits
    if len(value) < lo:
        raise ValidationError(f"{label} needs at least {lo} characters.")
    if len(value) > hi:
        raise ValidationError(f"{label} can be at most {hi} characters; this has {len(value)}.")
    return value


def process_image(raw: bytes) -> tuple[bytes, str]:
    """Check an upload by its content and return a re-encoded JPEG.

    Re-encoding drops EXIF data (including GPS position) and anything hidden after the
    image data. The original file and its name are never stored.
    """
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValidationError(f"The image is larger than {MAX_IMAGE_BYTES // 1024 // 1024} MB.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in IMAGE_TYPES:
                raise ValidationError("Use a JPEG, PNG or WebP image.")
            if im.width * im.height > MAX_IMAGE_PIXELS:
                raise ValidationError("The image has too many pixels. Resize it and try again.")
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((MAX_STORED_SIDE, MAX_STORED_SIDE))
            out = io.BytesIO()
            im.save(out, "JPEG", quality=82, optimize=True)
    except ValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValidationError("This file could not be read as an image. Try another photo.") from exc
    return out.getvalue(), "image/jpeg"
