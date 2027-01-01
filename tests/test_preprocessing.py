import pandas as pd
import pytest

from src.preprocessing import clean_rainfall, map_columns, parse_dates, read_csv
from src.validation import ValidationError


def clean(text: str):
    return clean_rainfall(read_csv(text.encode()))


def messages(result) -> str:
    return " ".join(i.message for i in result.issues)


def test_column_aliases():
    assert map_columns(["Station Name", "DATE", "Rainfall (mm)", "Lat", "Lon"]) == {
        "date": "DATE", "location": "Station Name", "latitude": "Lat", "longitude": "Lon", "rainfall_mm": "Rainfall (mm)"}


def test_missing_column_is_explained():
    with pytest.raises(ValidationError, match="rainfall column.*Columns found: date, height"):
        clean("date,height\n2024-01-01,3\n")


@pytest.mark.parametrize("raw", [b"", b"date,rainfall_mm\n"])
def test_empty_files(raw):
    with pytest.raises(ValidationError):
        clean_rainfall(read_csv(raw))


def test_bad_rows_are_set_aside_with_reasons():
    r = clean("date,location,rainfall_mm\n2024-01-01,A,5\n2024-13-45,A,2\n2024-01-02,A,-4\n2024-01-03,A,lots\n2024-01-04,A,9999\n2024-01-05,A,\n")
    assert r.data["rainfall_mm"].tolist()[0] == 5
    assert pd.isna(r.data["rainfall_mm"].iloc[1])  # blank stays unknown, not zero
    assert set(r.set_aside["reason"]) == {"Invalid or missing date", "Negative rainfall", "Rainfall is not a number", "Above the world 24-hour record"}
    assert r.set_aside["source_row"].tolist() == [3, 4, 5, 6]
    assert "unknown, not as zero" in messages(r)


def test_duplicates_exact_and_conflicting():
    r = clean("date,location,rainfall_mm\n2024-01-01,A,5\n2024-01-01,A,5\n2024-01-01,A,8\n2024-01-01,B,5\n")
    assert len(r.data) == 2 and r.data["rainfall_mm"].tolist() == [5, 5]
    assert sorted(r.set_aside["reason"]) == ["Exact duplicate", "Second value for the same place and date"]


def test_date_formats():
    d, style = parse_dates(pd.Series(["03/04/2024", "25/04/2024"]))
    assert d[0] == pd.Timestamp("2024-04-03") and "day first" in style
    d, style = parse_dates(pd.Series(["04/03/2024", "04/25/2024"]))
    assert d[0] == pd.Timestamp("2024-04-03") and "month first" in style
    assert "ISO" in parse_dates(pd.Series(["2024-04-03"]))[1]


def test_outliers_are_flagged_but_kept():
    rows = "\n".join(f"2024-01-{i:02d},{4 + i % 3}" for i in range(1, 31))
    r = clean(f"date,rain\n{rows}\n2024-01-31,600\n")
    assert r.data["rainfall_mm"].max() == 600 and r.data["possible_outlier"].sum() == 1


def test_gaps_semicolons_and_out_of_range_extras():
    r = clean("date;rain;humidity\n2024-01-01;5;55\n2024-01-05;5;400\n")
    assert "3 calendar day(s) are absent" in messages(r)
    assert pd.isna(r.data["humidity_pct"].iloc[1]) and r.data["rainfall_mm"].iloc[1] == 5


def test_binary_file_is_rejected():
    with pytest.raises(ValidationError):
        clean_rainfall(read_csv(bytes(range(256)) * 20))
