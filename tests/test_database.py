import io

import pytest
from PIL import Image

from src import database as db
from src import reporting as rep
from src.validation import MAX_IMAGE_BYTES, ValidationError, process_image


def submit(engine, **kw):
    base = dict(category="Blocked drainage", city="Pune", locality="Near the bus stand", description="Drain is blocked and water is rising.")
    return rep.submit_report(engine, **{**base, **kw})


def test_round_trip(engine, photo):
    r = submit(engine, latitude=18.52, longitude=73.86, show_on_map=True, image=photo)
    assert rep.ID_PATTERN.fullmatch(r.report_id)
    got = db.get_report(engine, r.report_id)
    assert got["status"] == "Submitted" and got["has_image"] and len(got["history"]) == 1
    assert r.delete_code not in str(got)  # only its hash is stored


def test_position_is_private_without_consent(engine):
    submit(engine, latitude=18.52, longitude=73.86, show_on_map=False)
    df = db.list_reports(engine)
    assert df["latitude"].isna().all() and "description" not in df and "locality" not in df


def test_status_history_and_unknowns(engine):
    r = submit(engine)
    assert db.set_status(engine, r.report_id, "Resolved", "Cleared")
    assert [h["status"] for h in db.get_report(engine, r.report_id)["history"]] == ["Submitted", "Resolved"]
    assert not db.set_status(engine, "FG-000000-AAAAAA", "Resolved")
    with pytest.raises(ValueError):
        db.set_status(engine, r.report_id, "Nonsense")


def test_delete_needs_the_right_code(engine, photo):
    r = submit(engine, image=photo)
    assert not rep.delete_with_code(engine, r.report_id, "WRONGCODE1")
    assert rep.delete_with_code(engine, r.report_id.lower(), r.delete_code.lower())
    assert db.get_report(engine, r.report_id) is None and db.get_image(engine, r.report_id) is None


def test_sql_in_text_is_stored_as_text(engine):
    nasty = "'); DROP TABLE reports; -- water everywhere"
    r = submit(engine, description=nasty)
    assert db.get_report(engine, r.report_id)["description"] == nasty


@pytest.mark.parametrize("bad", [dict(category="Fire"), dict(city="Atlantis"), dict(locality=" "), dict(description="short"), dict(description="x" * 1001), dict(latitude=5), dict(image=b"<html>not an image</html>")])
def test_invalid_reports_store_nothing(engine, bad):
    with pytest.raises(ValidationError):
        submit(engine, **bad)
    assert db.list_reports(engine).empty


def test_image_is_reencoded_without_metadata(photo):
    assert b"SecretCameraMaker" in photo
    out, mime = process_image(photo + b"<?php hidden ?>")
    im = Image.open(io.BytesIO(out))
    assert mime == "image/jpeg" and max(im.size) == 1600 and not im.getexif()
    assert b"SecretCameraMaker" not in out and b"php" not in out


def test_image_limits():
    with pytest.raises(ValidationError, match="larger than 5 MB"):
        process_image(b"0" * (MAX_IMAGE_BYTES + 1))
    gif = io.BytesIO()
    Image.new("RGB", (5, 5)).save(gif, "GIF")
    with pytest.raises(ValidationError, match="JPEG, PNG or WebP"):
        process_image(gif.getvalue())


def test_passwords():
    h = rep.hash_password("correct horse battery")
    assert rep.check_password("correct horse battery", h) and not rep.check_password("wrong", h)
    assert not rep.check_password("x", "not-a-hash")


def test_opening_twice_keeps_data(tmp_path):
    url = f"sqlite:///{tmp_path / 'a.db'}"
    r = submit(db.make_engine(url))
    assert db.get_report(db.make_engine(url), r.report_id)
