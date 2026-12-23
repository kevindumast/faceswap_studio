"""Envoi depuis le téléphone : clé obligatoire, page servie, envois relayés vers les routes existantes."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from app.api.main import app

    with TestClient(app) as c:   # lance db.init
        yield c


@pytest.fixture(scope="module")
def phone(client):
    from app.api.phone import phone_app

    return TestClient(phone_app)


def _token():
    from app.api.phone import token

    return token()


def test_link_from_pc(client):
    r = client.get("/api/phone")
    assert r.status_code == 200
    d = r.json()
    assert d["enabled"] is True
    if d["url"]:   # PC sans réseau : pas de lien, mais pas d'erreur
        assert d["url"].endswith(f"/?t={_token()}")
        assert d["qr"].startswith("data:image/png")


def test_reset_changes_token(client):
    before = _token()
    client.post("/api/phone/reset")
    assert _token() != before


def test_phone_needs_token(phone):
    assert phone.get("/").status_code == 403
    assert phone.get("/?t=faux").status_code == 403
    assert phone.post("/video?t=faux", files={"file": ("a.mp4", b"x")}).status_code == 403
    assert phone.post("/photos?t=faux", files={"files": ("a.jpg", b"x")}, data={"consent": "true"}).status_code == 403


def test_phone_page(phone):
    r = phone.get(f"/?t={_token()}")
    assert r.status_code == 200
    assert "Envoyer au PC" in r.text
    assert "{{" not in r.text


def test_phone_relays_checks(phone):
    t = _token()
    assert phone.post(f"/video?t={t}", files={"file": ("a.txt", b"x")}).status_code == 415
    assert phone.post(f"/photos?t={t}", files={"files": ("a.jpg", b"x")}, data={"consent": "false"}).status_code == 422


def test_only_phone_routes_on_network(phone):
    assert phone.get(f"/api/videos?t={_token()}").status_code == 404
    assert phone.get("/docs").status_code == 404


def _done_job(client, title="clip"):
    import time

    from app import db

    vid, jid = db.new_id(), db.new_id()
    db.insert("videos", id=vid, kind="upload", title=title, status="ready", progress=1, source="x", created_at=time.time())
    db.insert("jobs", id=jid, video_id=vid, face_set_id="f", params={"start": 0.0, "end": 1.0}, status="done",
              created_at=time.time())
    d = db.folder("jobs", jid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    return jid


def test_result_link_opens_only_its_render(client, phone):
    from app.api.phone import job_key

    a, b = _done_job(client, "a <b>"), _done_job(client)
    r = client.get(f"/api/phone/job/{a}")
    assert r.status_code == 200
    if r.json()["url"]:
        assert r.json()["url"].endswith(f"/r/{a}?k={job_key(a)}") and r.json()["qr"].startswith("data:image/png")
    page = phone.get(f"/r/{a}?k={job_key(a)}")
    assert page.status_code == 200 and "a &lt;b&gt;" in page.text and "{{" not in page.text
    assert phone.get(f"/r/{a}/video.mp4?k={job_key(a)}").content.startswith(b"\x00\x00\x00\x18ftyp")
    dl = phone.get(f"/r/{a}/video.mp4?k={job_key(a)}&download=1")
    assert "attachment" in dl.headers["content-disposition"]
    assert phone.get(f"/r/{a}/video.mp4?k={job_key(b)}").status_code == 403      # clé d'un autre rendu
    assert phone.get(f"/r/{a}/video.mp4?k=faux").status_code == 403
    from app.api.phone import token
    assert phone.get(f"/r/{a}/video.mp4?k={token()}").status_code == 403         # la clé d'envoi n'ouvre pas les rendus


def test_result_link_unknown_render(client):
    assert client.get("/api/phone/job/inconnu123").status_code == 404
