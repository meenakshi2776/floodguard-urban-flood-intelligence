"""Rules for community reports: submitting, deleting and moderator sign-in."""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass

from sqlalchemy.engine import Engine

from src import database as db
from src.config import CITIES, INCIDENT_CATEGORIES
from src.validation import (
    DESCRIPTION_LIMITS,
    LOCALITY_LIMITS,
    ValidationError,
    clean_text,
    process_image,
    validate_coordinates,
)

ALPHABET = "23456789ABCDEFGHJKMNPQRSTVWXYZ"  # no 0/O, 1/I/L or U
ID_PATTERN = re.compile(rf"FG-\d{{6}}-[{ALPHABET}]{{6}}")
PBKDF2_ROUNDS = 310_000


@dataclass(frozen=True)
class Receipt:
    report_id: str
    delete_code: str


def _random(n: int) -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(n))


def new_report_id(today: dt.date | None = None) -> str:
    return f"FG-{(today or dt.date.today()):%y%m%d}-{_random(6)}"


def normalise_id(text: str) -> str:
    value = (text or "").strip().upper()
    if not ID_PATTERN.fullmatch(value):
        raise ValidationError("Report IDs look like FG-260715-AB2CD3.")
    return value


def _hash_code(code: str) -> str:
    # The code is 50 random bits, so a fast hash is enough; it is not a chosen password.
    return hashlib.sha256(code.strip().upper().encode()).hexdigest()


def submit_report(engine: Engine, *, category: str, city: str, locality: str, description: str,
                  latitude: float | None = None, longitude: float | None = None, show_on_map: bool = False,
                  image: bytes | None = None) -> Receipt:
    """Validate and store a report. Returns its ID and one-time deletion code."""
    if category not in INCIDENT_CATEGORIES:
        raise ValidationError("Choose an incident type from the list.")
    if city not in CITIES and city != "Other":
        raise ValidationError("Choose a city from the list, or 'Other'.")
    coords = validate_coordinates(latitude, longitude)
    receipt = Receipt(new_report_id(), _random(10))
    db.add_report(
        engine, report_id=receipt.report_id, category=category, city=city,
        locality=clean_text(locality, LOCALITY_LIMITS, "Location"),
        description=clean_text(description, DESCRIPTION_LIMITS, "Description"),
        latitude=coords[0] if coords else None, longitude=coords[1] if coords else None,
        show_on_map=bool(coords and show_on_map), delete_code_hash=_hash_code(receipt.delete_code),
        image=process_image(image) if image else None,
    )
    return receipt


def code_matches(report: dict, code: str) -> bool:
    return hmac.compare_digest(report["delete_code_hash"], _hash_code(code))


def delete_with_code(engine: Engine, report_id: str, code: str) -> bool:
    """Delete a report if the code matches. Same answer for a wrong ID and a wrong code."""
    report = db.get_report(engine, normalise_id(report_id))
    return bool(report and code_matches(report, code) and db.delete_report(engine, report["report_id"]))


def hash_password(password: str) -> str:
    """Value for the ADMIN_PASSWORD_HASH secret."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ROUNDS).hex()
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt}${digest}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, rounds, salt, digest = stored.split("$")
        got = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(rounds)).hex()
    except ValueError:
        return False
    return hmac.compare_digest(got, digest)


if __name__ == "__main__":  # python -m src.reporting  ->  prints a hash for the secrets file
    from getpass import getpass

    first = getpass("New moderator password (12+ characters): ")
    if len(first) < 12 or first != getpass("Repeat it: "):
        raise SystemExit("Passwords must match and have at least 12 characters.")
    print(f'ADMIN_PASSWORD_HASH = "{hash_password(first)}"')
