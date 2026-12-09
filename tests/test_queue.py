"""File d'attente et projets : ordre, déplacements, voies du worker, pause de la file (sans lancer de rendu)."""
import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from app.api.main import app

    with TestClient(app) as c:
        yield c


def _clear():
    from app import db

    with db.connect() as c:
        c.execute("DELETE FROM jobs")
    db.set_meta("queue_paused", "0")


def _job(lane="gpu", status="queued", created=None, **params):
    from app import db

    jid = db.new_id()
    base = {"start": 0.0, "end": 2.0, "output": "segment", "stabilize": True, "ai_label": True, "mappings": [],
            "level": "face", "use_gpu": False}
    db.insert("jobs", id=jid, video_id="v0", face_set_id="f0", params=base | params, status=status,
              created_at=created or time.time(), lane=lane)
    return jid


def test_lane_of():
    from app.lanes import lane_of

    assert lane_of({"level": "face"}) == "gpu"
    assert lane_of({"level": "face", "use_gpu": True}) == "remote"
    assert lane_of({"level": "character", "engine": "space", "use_gpu": True}) == "remote"
    assert lane_of({"level": "character", "engine": "local"}) == "gpu"
    assert lane_of({"level": "head", "engine": "local"}) == "gpu"
    assert lane_of({"level": "face", "use_gpu": True, "review_step": "assemble"}) == "cpu"
    assert lane_of({"level": "face", "review_step": "fix"}) == "gpu"


def test_claim_by_lane_and_order(client):
    from app import db

    _clear()
    t = time.time()
    a = _job("gpu", created=t)
    b = _job("gpu", created=t + 1)
    r = _job("remote", created=t + 2)
    db.move_job(b, "top")
    assert db.claim_next_job("remote")["id"] == r
    assert db.claim_next_job("gpu")["id"] == b       # déplacé en tête
    assert db.claim_next_job("gpu")["id"] == a
    assert db.claim_next_job("gpu") is None


def test_queue_paused_blocks_claims(client):
    from app import db

    _clear()
    _job("gpu")
    client.post("/api/queue/pause")
    assert db.claim_next_job("gpu") is None
    assert client.get("/api/queue").json()["paused"] is True
    client.post("/api/queue/resume")
    assert db.claim_next_job("gpu") is not None


def test_move_and_queue_ahead(client):
    _clear()
    t = time.time()
    ids = [_job("gpu", created=t + i) for i in range(4)]
    _job("remote", created=t - 10)                    # autre voie : ne compte pas dans « rendus avant »
    q = client.post("/api/queue/move", json={"job_id": ids[3], "where": "top"}).json()
    order = [j["id"] for j in q["items"] if j["lane"] == "gpu"]
    assert order == [ids[3], ids[0], ids[1], ids[2]]
    assert client.get(f"/api/jobs/{ids[3]}").json()["queue_ahead"] == 0
    assert client.get(f"/api/jobs/{ids[2]}").json()["queue_ahead"] == 3
    q = client.post("/api/queue/move", json={"job_id": ids[0], "where": "bottom"}).json()
    assert [j["id"] for j in q["items"] if j["lane"] == "gpu"] == [ids[3], ids[1], ids[2], ids[0]]
    q = client.post("/api/queue/move", json={"job_id": ids[2], "where": "up"}).json()
    assert [j["id"] for j in q["items"] if j["lane"] == "gpu"] == [ids[3], ids[2], ids[1], ids[0]]
    done = _job("gpu", status="done")
    assert client.post("/api/queue/move", json={"job_id": done, "where": "top"}).status_code == 409
    lanes = {l["id"]: l for l in q["lanes"]}
    assert lanes["gpu"]["queued"] == 4 and lanes["remote"]["queued"] == 1


def test_cancel_queued(client):
    from app import db

    _clear()
    a = _job("gpu")
    running = _job("gpu", status="running")
    client.post("/api/queue/cancel-queued")
    assert db.job_status(a) == "cancelled" and db.job_status(running) == "running"


def test_projects_crud(client):
    p = client.post("/api/projects", json={"name": "Clip mariage", "state": {"step": 2, "videoId": None}}).json()
    assert p["name"] == "Clip mariage" and p["state"]["step"] == 2 and p["renders"] == 0
    assert any(x["id"] == p["id"] for x in client.get("/api/projects").json())
    up = client.patch(f"/api/projects/{p['id']}", json={"name": "Mariage", "state": {"step": 3, "faceSetId": "abc",
                                                                                     "level": "face_tone"}}).json()
    assert up["name"] == "Mariage" and up["state"]["step"] == 3
    var = client.post(f"/api/projects/{p['id']}/duplicate", json={"mode": "same"}).json()
    assert var["state"]["step"] == 2 and var["state"]["faceSetId"] == "abc" and var["id"] != p["id"]
    other = client.post(f"/api/projects/{p['id']}/duplicate", json={"mode": "new_video"}).json()
    assert other["state"]["step"] == 0 and other["state"]["videoId"] is None
    assert other["state"]["faceSetId"] == "abc" and other["state"]["keepPeople"] is True
    assert other["state"]["level"] == "face_tone"
    client.patch(f"/api/projects/{var['id']}", json={"archived": True})
    assert all(x["id"] != var["id"] for x in client.get("/api/projects").json())
    assert any(x["id"] == var["id"] for x in client.get("/api/projects?archived=true").json())

    from app import db

    jid = _job("gpu", status="done")
    db.update("jobs", jid, project_id=p["id"])
    listed = next(x for x in client.get("/api/projects").json() if x["id"] == p["id"])
    assert listed["counts"] == {"done": 1} and listed["thumb_url"].endswith(f"{jid}/preview.jpg")
    assert [j["id"] for j in client.get(f"/api/jobs?project_id={p['id']}").json()] == [jid]
    assert client.delete(f"/api/projects/{p['id']}").json()["ok"]
    assert db.get("jobs", jid)["project_id"] is None          # le rendu reste dans l'historique
    assert client.get(f"/api/projects/{p['id']}").status_code == 404


def test_project_running_blocks_delete(client):
    from app import db

    p = client.post("/api/projects", json={}).json()
    assert p["name"].startswith("Projet du")
    jid = _job("gpu", status="running")
    db.update("jobs", jid, project_id=p["id"])
    assert client.delete(f"/api/projects/{p['id']}").status_code == 409
    db.update("jobs", jid, status="done")


def test_migration_adds_columns(tmp_path, monkeypatch):
    """Base d'avant les projets : les colonnes manquantes sont ajoutées sans perdre les rendus."""
    import sqlite3

    from app import db

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, video_id TEXT NOT NULL, face_set_id TEXT NOT NULL, "
                  "params TEXT NOT NULL, status TEXT NOT NULL, stage TEXT, done INTEGER DEFAULT 0, total INTEGER "
                  "DEFAULT 0, sec_per_frame REAL, error TEXT, warnings TEXT, created_at REAL NOT NULL, "
                  "started_at REAL, finished_at REAL)")
        c.execute("INSERT INTO jobs (id, video_id, face_set_id, params, status, created_at) VALUES "
                  "('old1', 'v', 'f', '{\"start\": 0, \"end\": 1}', 'queued', 1)")
    monkeypatch.setattr(db, "db_path", lambda: path)
    db.init()
    db.init()   # deux fois (API puis worker) : sans erreur
    job = db.claim_next_job("gpu")
    assert job["id"] == "old1" and job["lane"] is None   # anciens rendus : voie gpu par défaut


def test_worker_lanes_run_in_parallel(monkeypatch):
    """Un rendu ZeroGPU démarre pendant qu'un rendu occupe la carte ; deux rendus carte ne tournent jamais ensemble."""
    import threading

    from app import db
    from app.worker import main as worker

    _clear()
    running: set[str] = set()
    overlap: list[set[str]] = []
    lock = threading.Lock()
    release = threading.Event()

    def fake_run(job):
        with lock:
            running.add(job["lane"])
            overlap.append(set(running))
        release.wait(5)
        with lock:
            running.discard(job["lane"])
        db.update("jobs", job["id"], status="done", finished_at=time.time())

    monkeypatch.setattr(worker, "run_job", fake_run)
    monkeypatch.setattr(worker, "follow_profile", lambda: None)
    t = time.time()
    g1, g2 = _job("gpu", created=t), _job("gpu", created=t + 1)
    r = _job("remote", created=t + 2)
    stop = threading.Event()
    threads = [threading.Thread(target=worker.lane_loop, args=(lane, stop), daemon=True) for lane in ("gpu", "remote")]
    for th in threads:
        th.start()
    deadline = time.time() + 5
    while time.time() < deadline and not any({"gpu", "remote"} <= s for s in overlap):
        time.sleep(0.05)
    assert any({"gpu", "remote"} <= s for s in overlap)          # en parallèle
    assert db.job_status(g2) == "queued"                          # la carte : un seul à la fois
    release.set()
    deadline = time.time() + 8
    while time.time() < deadline and not all(db.job_status(j) == "done" for j in (g1, g2, r)):
        time.sleep(0.05)
    assert all(db.job_status(j) == "done" for j in (g1, g2, r))
    stop.set()
    for th in threads:
        th.join(3)
