"""Stockage : une base SQLite (file de jobs + métadonnées) et des dossiers par objet dans data/.

L'API et le worker sont deux process ; ils ne communiquent que par cette base.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from src.config import load_config

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,              -- upload | url
    title TEXT,
    url TEXT,
    status TEXT NOT NULL,            -- downloading | preparing | ready | error
    progress REAL DEFAULT 0,
    error TEXT,
    source TEXT,                     -- chemin du fichier original
    info TEXT,                       -- JSON VideoInfo
    filmstrip TEXT,                  -- JSON positions du sprite
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    face_set_id TEXT NOT NULL,
    params TEXT NOT NULL,            -- JSON RenderOptions
    status TEXT NOT NULL,            -- queued | running | cancelling | cancelled | done | error | paused | review
    stage TEXT,                      -- cut | swap | assemble
    done INTEGER DEFAULT 0,
    total INTEGER DEFAULT 0,
    sec_per_frame REAL,
    error TEXT,
    warnings TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS montages (
    id TEXT PRIMARY KEY,
    title TEXT,
    params TEXT NOT NULL,            -- JSON : séquences (rendus + légendes) et options
    status TEXT NOT NULL,            -- queued | running | cancelling | cancelled | done | error
    progress REAL DEFAULT 0,
    error TEXT,
    info TEXT,                       -- JSON : durée, taille
    created_at REAL NOT NULL,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    state TEXT NOT NULL,             -- JSON : étape, vidéo, passage, personnes, associations, niveau, rendu affiché
    archived INTEGER DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""

# Colonnes ajoutées après coup (bases existantes) : ajoutées au démarrage si elles manquent.
MIGRATIONS = {
    "jobs": {
        "project_id": "TEXT",        # projet qui a lancé le rendu (NULL : rendu d'avant les projets)
        "priority": "REAL",          # ordre dans la file (plus petit = plus tôt) ; NULL = created_at
        "lane": "TEXT",              # voie du worker : gpu (calcul sur ce PC) | remote (ZeroGPU) | cpu (assemblage)
    },
}

JSON_FIELDS = {"info", "filmstrip", "params", "warnings", "state"}


def data_dir() -> Path:
    return load_config().path("data")


def db_path() -> Path:
    return data_dir() / "app.db"


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def folder(kind: str, obj_id: str) -> Path:
    """data/videos/<id>, data/faces/<id>, data/jobs/<id>. L'id est validé pour éviter toute traversée."""
    if not obj_id.isalnum():
        raise ValueError("id invalide")
    return data_dir() / kind / obj_id


_keepers: dict[str, sqlite3.Connection] = {}
_keepers_lock = threading.Lock()


def _keep_open(path: str) -> None:
    """Connexion témoin, jamais utilisée, ouverte tant que le process vit. Sans elle, sous Windows, la dernière
    connexion fermée efface les fichiers WAL pendant qu'une autre voie du worker en ouvre une : « disk I/O error »
    et écriture perdue. Tant qu'une connexion reste ouverte, les fichiers WAL ne sont jamais effacés.

    Elle doit avoir lu la base au moins une fois : SQLite n'ouvre vraiment le fichier (et le verrou partagé sur le
    journal WAL) qu'à la première requête. Une connexion seulement créée ne protégeait rien : journal effacé sous les
    pieds du worker et de l'API, jusqu'à « database disk image is malformed » sur la table meta (signe de vie)."""
    if path in _keepers:
        return
    with _keepers_lock:
        if path not in _keepers:
            keeper = sqlite3.connect(path, timeout=30, check_same_thread=False)
            # Lecture qui ouvre le fichier et le journal WAL pour de bon. Base neuve pas encore en WAL (avant init) :
            # la connexion ne tiendrait rien, on réessaiera à la prochaine connexion.
            if keeper.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                keeper.close()
                return
            _keepers[path] = keeper


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = str(db_path())
    if Path(path).parent.is_dir():
        _keep_open(path)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init() -> None:
    data_dir().mkdir(parents=True, exist_ok=True)
    with connect() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        for table, cols in MIGRATIONS.items():
            have = {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}
            for col, kind in cols.items():
                if col not in have:
                    try:
                        c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")
                    except sqlite3.OperationalError:   # ajoutée au même moment par l'autre process (API / worker)
                        pass


def _row(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    out = dict(row)
    for key in JSON_FIELDS & out.keys():
        if out[key]:
            out[key] = json.loads(out[key])
    return out


def _encode(values: dict[str, Any]) -> dict[str, Any]:
    return {k: json.dumps(v) if k in JSON_FIELDS and v is not None else v for k, v in values.items()}


def insert(table: str, **values: Any) -> None:
    values = _encode(values)
    cols = ", ".join(values)
    marks = ", ".join("?" * len(values))
    with connect() as c:
        c.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(values.values()))


def update(table: str, obj_id: str, **values: Any) -> None:
    values = _encode(values)
    sets = ", ".join(f"{k} = ?" for k in values)
    with connect() as c:
        c.execute(f"UPDATE {table} SET {sets} WHERE id = ?", [*values.values(), obj_id])


def get(table: str, obj_id: str) -> dict | None:
    with connect() as c:
        return _row(c.execute(f"SELECT * FROM {table} WHERE id = ?", (obj_id,)).fetchone())


def all_rows(table: str, limit: int = 50) -> list[dict]:
    with connect() as c:
        rows = c.execute(f"SELECT * FROM {table} ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [_row(r) for r in rows]


def jobs_using_video(video_id: str) -> int:
    with connect() as c:
        return c.execute("SELECT COUNT(*) AS n FROM jobs WHERE video_id = ?", (video_id,)).fetchone()["n"]


def delete(table: str, obj_id: str) -> None:
    with connect() as c:
        c.execute(f"DELETE FROM {table} WHERE id = ?", (obj_id,))


# Ordre de la file : priorité choisie (déplacements), sinon ordre d'arrivée.
QUEUE_ORDER = "COALESCE(priority, created_at), created_at"
ACTIVE = ("queued", "running", "cancelling", "pausing")


def claim_next_job(lane: str | None = None) -> dict | None:
    """Passe atomiquement le premier job `queued` (de cette voie) en `running`. File en pause : rien n'est pris."""
    if get_meta("queue_paused") == "1":
        return None
    where = "status = 'queued'" + (" AND COALESCE(lane, 'gpu') = ?" if lane else "")
    args: list = [time.time()] + ([lane] if lane else [])
    with connect() as c:
        row = c.execute(
            "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ("
            f" SELECT id FROM jobs WHERE {where} ORDER BY {QUEUE_ORDER} LIMIT 1"
            ") RETURNING *",
            args,
        ).fetchone()
        return _row(row)


def jobs_ahead(job: dict) -> int:
    """Rendus qui passeront avant celui-ci dans sa voie : celui en cours et ceux placés plus haut dans la file
    (ceux en pause ne comptent pas ; les autres voies tournent en parallèle)."""
    key = job.get("priority") if job.get("priority") is not None else job["created_at"]
    with connect() as c:
        row = c.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE COALESCE(lane, 'gpu') = ? AND id != ? AND ("
            " status IN ('running', 'cancelling', 'pausing')"
            " OR (status = 'queued' AND (COALESCE(priority, created_at) < ?"
            "     OR (COALESCE(priority, created_at) = ? AND created_at < ?))))",
            (job.get("lane") or "gpu", job["id"], key, key, job["created_at"]),
        ).fetchone()
    return row["n"]


def queue_rows() -> list[dict]:
    """Tout ce qui attend ou tourne, dans l'ordre de la file (en cours d'abord), plus les rendus en pause ou à vérifier."""
    with connect() as c:
        rows = c.execute(
            "SELECT * FROM jobs WHERE status IN ('queued', 'running', 'cancelling', 'pausing', 'paused', 'review') "
            f"ORDER BY CASE WHEN status IN ('running', 'cancelling', 'pausing') THEN 0 WHEN status = 'queued' THEN 1 "
            f"ELSE 2 END, {QUEUE_ORDER}"
        ).fetchall()
    return [_row(r) for r in rows]


def move_job(job_id: str, where: str) -> None:
    """Déplace un rendu en attente : top | up | down | bottom (parmi les rendus en attente)."""
    with connect() as c:
        rows = c.execute(f"SELECT id, COALESCE(priority, created_at) AS p FROM jobs WHERE status = 'queued' "
                         f"ORDER BY {QUEUE_ORDER}").fetchall()
        ids = [r["id"] for r in rows]
        if job_id not in ids:
            raise ValueError("Ce rendu n'est pas en attente.")
        i = ids.index(job_id)
        ids.pop(i)
        j = {"top": 0, "up": max(0, i - 1), "down": min(len(ids), i + 1), "bottom": len(ids)}[where]
        ids.insert(j, job_id)
        # Renumérotation : priorités espacées à partir de la plus petite actuelle (l'ordre des autres ne change pas).
        base = min((r["p"] for r in rows), default=time.time())
        for k, jid in enumerate(ids):
            c.execute("UPDATE jobs SET priority = ? WHERE id = ?", (base + k * 0.001, jid))


def job_status(job_id: str) -> str | None:
    with connect() as c:
        row = c.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return row["status"] if row else None


def last_sec_per_frame() -> float | None:
    with connect() as c:
        row = c.execute(
            "SELECT sec_per_frame FROM jobs WHERE status = 'done' AND sec_per_frame IS NOT NULL "
            "ORDER BY finished_at DESC LIMIT 1"
        ).fetchone()
    return row["sec_per_frame"] if row else None


def set_meta(key: str, value: str) -> None:
    with connect() as c:
        c.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                  (key, value))


def get_meta(key: str) -> str | None:
    with connect() as c:
        row = c.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None
