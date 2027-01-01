import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import database


@pytest.fixture
def engine(tmp_path):
    return database.make_engine(f"sqlite:///{tmp_path / 'test.db'}")


@pytest.fixture
def daily():
    """Ten years of daily rain with a wet season. Synthetic, for testing code only."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2010-01-01", "2019-12-31")
    wet = dates.month.isin([6, 7, 8, 9])
    rain = np.where(wet, rng.gamma(0.6, 15, len(dates)), rng.gamma(0.1, 5, len(dates))).round(1)
    return pd.DataFrame({"date": dates, "location": "Mumbai", "rainfall_mm": rain})


@pytest.fixture
def photo():
    im = Image.new("RGB", (2400, 1200), "navy")
    exif = Image.Exif()
    exif[0x010F] = "SecretCameraMaker"
    out = io.BytesIO()
    im.save(out, "JPEG", exif=exif)
    return out.getvalue()
