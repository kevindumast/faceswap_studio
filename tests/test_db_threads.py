"""Plusieurs voies du worker écrivent dans la base en même temps : aucune erreur, aucune écriture perdue."""
import threading
import time


def test_concurrent_claims_and_updates():
    from app import db

    db.init()
    with db.connect() as c:
        c.execute("DELETE FROM jobs")
    db.set_meta("queue_paused", "0")
    base = {"start": 0.0, "end": 1.0, "level": "face"}
    ids = []
    for i in range(15):
        jid = db.new_id()
        db.insert("jobs", id=jid, video_id="v", face_set_id="f", params=base, status="queued",
                  created_at=time.time() + i, lane=("gpu", "remote", "cpu")[i % 3])
        ids.append(jid)
    errors, claimed = [], []

    def lane(name):
        try:
            while True:
                job = db.claim_next_job(name)
                if job is None:
                    return
                claimed.append(job["id"])
                for k in range(3):
                    db.update("jobs", job["id"], stage="swap", done=k)
                    db.set_meta("worker_heartbeat", str(time.time()))
                db.update("jobs", job["id"], status="done")
        except Exception as exc:   # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=lane, args=(n,)) for n in ("gpu", "remote", "cpu", "gpu", "remote")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors
    assert sorted(claimed) == sorted(ids)                    # chaque rendu pris une fois, et une seule
    assert all(db.job_status(j) == "done" for j in ids)      # aucune écriture perdue


def test_keeper_keeps_wal_files_between_connections():
    """La connexion témoin tient vraiment le journal : après une écriture et la fermeture de sa connexion, les
    fichiers WAL restent là (sinon une autre connexion qui les utilise au même moment abîme la base)."""
    from pathlib import Path

    from app import db

    db.init()
    db.set_meta("keeper_test", "1")
    path = Path(str(db.db_path()))
    assert Path(f"{path}-wal").exists() and Path(f"{path}-shm").exists()
    with db.connect() as c:
        assert c.execute("PRAGMA quick_check").fetchone()[0] == "ok"
