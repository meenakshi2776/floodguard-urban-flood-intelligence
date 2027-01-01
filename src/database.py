"""Report storage on SQLAlchemy Core: PostgreSQL when configured, SQLite otherwise.

Every statement is built with SQLAlchemy expressions, so values are always bound
parameters and never concatenated into SQL.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    event,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from src.config import CITIES, INCIDENT_CATEGORIES, REPORT_STATUSES, ROOT

meta = MetaData()
categories = Table("incident_categories", meta, Column("id", Integer, primary_key=True), Column("name", String(60), unique=True, nullable=False))
statuses = Table("report_statuses", meta, Column("id", Integer, primary_key=True), Column("name", String(30), unique=True, nullable=False))
locations = Table(
    "locations", meta,
    Column("id", Integer, primary_key=True),
    Column("city", String(60), unique=True, nullable=False),
    Column("state", String(60), nullable=False),
)
reports = Table(
    "reports", meta,
    Column("report_id", String(20), primary_key=True),
    Column("category_id", ForeignKey("incident_categories.id"), nullable=False, index=True),
    Column("location_id", ForeignKey("locations.id"), nullable=False, index=True),
    Column("status_id", ForeignKey("report_statuses.id"), nullable=False, index=True),
    Column("locality", String(120), nullable=False),
    Column("description", Text, nullable=False),
    Column("latitude", Float),
    Column("longitude", Float),
    Column("show_on_map", Boolean, nullable=False, default=False),
    Column("submitted_at", DateTime, nullable=False, index=True),  # UTC
    Column("delete_code_hash", String(64), nullable=False),
)
images = Table(
    "report_images", meta,
    Column("report_id", ForeignKey("reports.report_id", ondelete="CASCADE"), primary_key=True),
    Column("mime", String(30), nullable=False),
    Column("content", LargeBinary, nullable=False),
)
history = Table(
    "report_status_history", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("report_id", ForeignKey("reports.report_id", ondelete="CASCADE"), nullable=False, index=True),
    Column("status_id", ForeignKey("report_statuses.id"), nullable=False),
    Column("changed_at", DateTime, nullable=False),  # UTC
    Column("changed_by", String(20), nullable=False),  # "reporter" or "moderator"
    Column("note", String(500), nullable=False, default=""),
)

DEFAULT_SQLITE = ROOT / "var" / "floodguard.db"


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)


def make_engine(url: str | None = None) -> Engine:
    """Connect and create any missing tables and lookup rows."""
    if not url:
        Path(DEFAULT_SQLITE).parent.mkdir(exist_ok=True)
        url = f"sqlite:///{DEFAULT_SQLITE}"
    # Providers hand out postgres:// or postgresql://; both mean psycopg2 here.
    if url.startswith(("postgres://", "postgresql://")):
        url = "postgresql+psycopg2://" + url.split("://", 1)[1]
    engine = create_engine(url, pool_pre_ping=True, future=True)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", lambda con, _: con.execute("PRAGMA foreign_keys=ON"))
    meta.create_all(engine)
    _seed(engine, categories, [{"name": n} for n in INCIDENT_CATEGORIES], "name")
    _seed(engine, statuses, [{"name": n} for n in REPORT_STATUSES], "name")
    _seed(engine, locations, [{"city": c.name, "state": c.state} for c in CITIES.values()] + [{"city": "Other", "state": ""}], "city")
    return engine


def _seed(engine: Engine, table: Table, rows: list[dict], key: str) -> None:
    with engine.connect() as con:
        have = set(con.scalars(select(table.c[key])))
    for row in rows:
        if row[key] not in have:
            try:
                with engine.begin() as con:
                    con.execute(insert(table).values(**row))
            except IntegrityError:  # another process added it first
                pass


def _id(con, table: Table, key: str, value: str) -> int:
    found = con.scalar(select(table.c.id).where(table.c[key] == value))
    if found is None:
        raise ValueError(f"Unknown {table.name} value: {value!r}")
    return found


def add_report(engine: Engine, *, report_id: str, category: str, city: str, locality: str, description: str,
               latitude: float | None, longitude: float | None, show_on_map: bool, delete_code_hash: str,
               image: tuple[bytes, str] | None = None, submitted_at: dt.datetime | None = None) -> None:
    """Insert a report, its image and its first history row in one transaction."""
    now = submitted_at or utcnow()
    with engine.begin() as con:
        status = _id(con, statuses, "name", "Submitted")
        con.execute(insert(reports).values(
            report_id=report_id, category_id=_id(con, categories, "name", category),
            location_id=_id(con, locations, "city", city), status_id=status, locality=locality,
            description=description, latitude=latitude, longitude=longitude, show_on_map=show_on_map,
            submitted_at=now, delete_code_hash=delete_code_hash))
        if image:
            con.execute(insert(images).values(report_id=report_id, content=image[0], mime=image[1]))
        con.execute(insert(history).values(report_id=report_id, status_id=status, changed_at=now, changed_by="reporter", note=""))


_PUBLIC = (
    select(reports.c.report_id, categories.c.name.label("category"), locations.c.city, statuses.c.name.label("status"),
           reports.c.submitted_at, reports.c.latitude, reports.c.longitude, reports.c.show_on_map)
    .join(categories, reports.c.category_id == categories.c.id)
    .join(locations, reports.c.location_id == locations.c.id)
    .join(statuses, reports.c.status_id == statuses.c.id)
)


def list_reports(engine: Engine) -> pd.DataFrame:
    """Fields safe to show publicly. Coordinates appear only with the reporter's consent,
    and free text never does, because nobody has reviewed it."""
    with engine.connect() as con:
        rows = con.execute(_PUBLIC.order_by(reports.c.submitted_at.desc())).mappings().all()
    df = pd.DataFrame(rows, columns=["report_id", "category", "city", "status", "submitted_at", "latitude", "longitude", "show_on_map"])
    df["submitted_at"] = pd.to_datetime(df["submitted_at"])
    df["show_on_map"] = df["show_on_map"].astype(bool)
    df[["latitude", "longitude"]] = df[["latitude", "longitude"]].astype(float).where(df["show_on_map"])
    return df


def get_report(engine: Engine, report_id: str) -> dict | None:
    """Everything about one report except the image, for someone who has its ID."""
    q = _PUBLIC.add_columns(reports.c.locality, reports.c.description, reports.c.delete_code_hash).where(reports.c.report_id == report_id)
    with engine.connect() as con:
        row = con.execute(q).mappings().first()
        if row is None:
            return None
        h = con.execute(
            select(statuses.c.name.label("status"), history.c.changed_at, history.c.changed_by, history.c.note)
            .join(statuses, history.c.status_id == statuses.c.id)
            .where(history.c.report_id == report_id).order_by(history.c.changed_at, history.c.id)
        ).mappings().all()
        has_image = con.scalar(select(images.c.report_id).where(images.c.report_id == report_id)) is not None
    return {**row, "history": [dict(x) for x in h], "has_image": has_image}


def get_image(engine: Engine, report_id: str) -> bytes | None:
    with engine.connect() as con:
        return con.scalar(select(images.c.content).where(images.c.report_id == report_id))


def set_status(engine: Engine, report_id: str, status: str, note: str = "") -> bool:
    with engine.begin() as con:
        sid = _id(con, statuses, "name", status)
        if con.execute(update(reports).where(reports.c.report_id == report_id).values(status_id=sid)).rowcount == 0:
            return False
        con.execute(insert(history).values(report_id=report_id, status_id=sid, changed_at=utcnow(), changed_by="moderator", note=note[:500]))
    return True


def delete_report(engine: Engine, report_id: str) -> bool:
    """Remove a report with its image and history."""
    with engine.begin() as con:
        con.execute(delete(images).where(images.c.report_id == report_id))
        con.execute(delete(history).where(history.c.report_id == report_id))
        return con.execute(delete(reports).where(reports.c.report_id == report_id)).rowcount == 1
