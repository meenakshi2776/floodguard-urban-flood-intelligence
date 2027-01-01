"""Turn an uploaded rainfall CSV into clean daily data, reporting every change made."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from src.validation import MAX_CSV_BYTES, CheckedData, Issue, ValidationError

ALIASES = {
    "date": ["date", "day", "datetime", "timestamp", "time", "observation_date"],
    "location": ["location", "city", "station", "station_name", "place", "site", "district", "name"],
    "latitude": ["latitude", "lat"],
    "longitude": ["longitude", "lon", "lng", "long"],
    "rainfall_mm": [
        "rainfall_mm", "rainfall", "rain", "rain_mm", "precipitation", "precipitation_mm",
        "precipitation_sum", "prcp", "precip", "rain_sum", "prectotcorr", "daily_rainfall",
    ],
    "temperature_c": ["temperature_c", "temperature", "temp", "temp_c", "t2m", "tavg", "temperature_2m_mean"],
    "humidity_pct": ["humidity_pct", "humidity", "relative_humidity", "rh", "rh2m", "relative_humidity_2m_mean"],
}
# The highest 24-hour rainfall on record is 1,825 mm (WMO, Foc-Foc, La Reunion, 1966).
MAX_POSSIBLE_MM = 1825
DEFAULT_LOCATION = "Uploaded data"


def _key(name: object) -> str:
    text = str(name).strip().lower().replace("(mm)", "_mm").replace("(°c)", "_c").replace("(%)", "")
    return "_".join("".join(c if c.isalnum() else " " for c in text).split())


def map_columns(columns) -> dict[str, str]:
    """Match a file's headings to FloodGuard's names. First match wins."""
    found: dict[str, str] = {}
    for target, names in ALIASES.items():
        keys = {_key(c): c for c in reversed(list(columns))}
        hit = next((keys[n] for n in names if n in keys), None)
        if hit is not None:
            found[target] = hit
    return found


def parse_dates(raw: pd.Series) -> tuple[pd.Series, str]:
    """Parse ISO dates first, then pick day-first or month-first, whichever fits more rows."""
    text = raw.astype("string").str.strip()
    iso = pd.to_datetime(text, format="ISO8601", errors="coerce", utc=True).dt.tz_localize(None)
    rest = iso.isna() & text.notna()
    if not rest.any():
        return iso.dt.normalize(), "ISO (YYYY-MM-DD)"
    dayfirst = pd.to_datetime(text[rest], format="mixed", dayfirst=True, errors="coerce")
    slashed = text[rest].str.extract(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-]").astype(float)
    # A second number above 12 can only be a day, so the file is month-first.
    if (slashed[1] > 12).any() and not (slashed[0] > 12).any():
        dayfirst = pd.to_datetime(text[rest], format="mixed", dayfirst=False, errors="coerce")
        style = "month first (MM/DD/YYYY)"
    else:
        style = "day first (DD/MM/YYYY)"
    return iso.where(~rest, dayfirst).dt.normalize(), style


def read_csv(raw: bytes) -> pd.DataFrame:
    if not raw:
        raise ValidationError("The file is empty.")
    if len(raw) > MAX_CSV_BYTES:
        raise ValidationError(f"The file is larger than {MAX_CSV_BYTES // 1024 // 1024} MB.")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=None, engine="python")
            break
        except UnicodeDecodeError:
            continue
        except Exception as exc:  # the parser raises many types on malformed files
            raise ValidationError("This file could not be read as a CSV. Check that it has a header row.") from exc
    else:
        raise ValidationError("The file is not plain text. Export it as CSV (UTF-8) and try again.")
    if df.empty:
        raise ValidationError("The file has headings but no rows.")
    return df


def clean_rainfall(df: pd.DataFrame) -> CheckedData:
    """Validate and standardise rainfall data.

    Nothing is dropped quietly: each step adds an issue, and rows that cannot be used are
    returned in `set_aside` with the reason. Missing rainfall stays missing, never zero.
    """
    cols = map_columns(df.columns)
    missing = [c for c in ("date", "rainfall_mm") if c not in cols]
    if missing:
        names = {"date": "a date column (for example 'date')", "rainfall_mm": "a rainfall column (for example 'rainfall_mm')"}
        raise ValidationError(
            f"The file needs {' and '.join(names[m] for m in missing)}. "
            f"Columns found: {', '.join(map(str, df.columns[:12]))}."
        )
    issues: list[Issue] = []
    renamed = [f"'{src}' as {dst}" for dst, src in cols.items() if str(src) != dst]
    if renamed:
        issues.append(Issue("info", "Read " + ", ".join(renamed) + "."))
    unused = [str(c) for c in df.columns if c not in cols.values()]
    if unused:
        issues.append(Issue("info", f"Ignored columns: {', '.join(unused[:10])}."))

    out = pd.DataFrame({dst: df[src].to_numpy() for dst, src in cols.items()})
    out.insert(0, "source_row", np.arange(2, len(out) + 2))  # row number as seen in a spreadsheet
    reasons = pd.Series("", index=out.index)

    raw_dates = out["date"]
    out["date"], style = parse_dates(raw_dates)
    if not style.startswith("ISO"):
        issues.append(Issue("info", f"Dates were read as {style}. Use YYYY-MM-DD to avoid any ambiguity."))
    reasons[out["date"].isna()] = "Invalid or missing date"
    future = out["date"] > pd.Timestamp.now() + pd.Timedelta(days=16)
    reasons[future] = "Date is in the future"

    if "location" in out:
        out["location"] = out["location"].astype("string").str.strip().replace("", pd.NA).fillna("Unnamed location").astype(str)
    else:
        out["location"] = DEFAULT_LOCATION
        issues.append(Issue("info", "No location column, so all rows are treated as one place."))

    rain_text = out["rainfall_mm"]
    out["rainfall_mm"] = pd.to_numeric(rain_text, errors="coerce")
    unreadable = out["rainfall_mm"].isna() & rain_text.notna()
    reasons[unreadable & (reasons == "")] = "Rainfall is not a number"
    reasons[(out["rainfall_mm"] < 0) & (reasons == "")] = "Negative rainfall"
    reasons[(out["rainfall_mm"] > MAX_POSSIBLE_MM) & (reasons == "")] = "Above the world 24-hour record"

    for c, lo, hi in (("latitude", -90, 90), ("longitude", -180, 180), ("temperature_c", -60, 60), ("humidity_pct", 0, 100)):
        if c in out:
            v = pd.to_numeric(out[c], errors="coerce")
            bad = v.notna() & ~v.between(lo, hi)
            if bad.any():
                issues.append(Issue("warning", f"{int(bad.sum())} {c} value(s) outside {lo} to {hi} were blanked. Rainfall in those rows is kept."))
            out[c] = v.mask(bad)

    usable = reasons == ""
    aside = [out[~usable].assign(date=raw_dates[~usable], rainfall_mm=rain_text[~usable], reason=reasons[~usable])]
    good = out[usable]

    key = ["location", "date"]
    exact = good.duplicated([*key, "rainfall_mm"])
    good, dup = good[~exact], good[exact]
    if len(dup):
        issues.append(Issue("info", f"{len(dup)} exact duplicate row(s) were set aside."))
        aside.append(dup.assign(reason="Exact duplicate"))
    good = good.sort_values(key, kind="stable")
    conflict = good.duplicated(key)
    if conflict.any():
        n = int(conflict.sum())
        aside.append(good[conflict].assign(reason="Second value for the same place and date"))
        good = good[~conflict]
        issues.append(Issue("warning", f"{n} row(s) gave a second, different value for the same place and date. The first was kept; compare them in the table of rows set aside."))

    for reason, n in reasons[~usable].value_counts().items():
        issues.append(Issue("warning", f"{n} row(s) set aside: {reason.lower()}."))
    if good.empty:
        raise ValidationError("No usable rows were left after checking dates and rainfall values.")

    blank = int(good["rainfall_mm"].isna().sum())
    if blank:
        issues.append(Issue("warning", f"{blank} day(s) have no rainfall value. They are treated as unknown, not as zero."))
    span = good.groupby("location")["date"].agg(["min", "max", "nunique"])
    gaps = int(((span["max"] - span["min"]).dt.days + 1 - span["nunique"]).sum())
    if gaps:
        issues.append(Issue("warning", f"{gaps} calendar day(s) are absent between the first and last dates. Totals covering them are understated."))

    flags = outlier_flags(good)
    if flags.any():
        issues.append(Issue("warning", f"{int(flags.sum())} unusually high value(s) are flagged as possible outliers. They are kept, because extreme rain is often real; check them against the source."))
    good = good.assign(possible_outlier=flags).sort_values(key, ignore_index=True)
    aside = [a for a in aside if len(a)]
    rejected = pd.concat(aside) if aside else pd.DataFrame()
    return CheckedData(good, issues, rejected.astype({"date": str}) if aside else rejected)


def outlier_flags(df: pd.DataFrame) -> pd.Series:
    """Flag wet-day values far outside a place's own distribution.

    Rainfall is strongly skewed, so the usual IQR fence would flag ordinary monsoon days.
    The fence is applied to log-rainfall on wet days, and only from 50 mm upwards.
    """
    flags = pd.Series(False, index=df.index)
    for _, g in df[df["rainfall_mm"] >= 1].groupby("location"):
        if len(g) >= 20:
            v = np.log(g["rainfall_mm"])
            q1, q3 = v.quantile([0.25, 0.75])
            flags[g.index[(v > q3 + 1.5 * (q3 - q1)) & (g["rainfall_mm"] >= 50)]] = True
    return flags
