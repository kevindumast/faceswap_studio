"""File d'attente : tous les rendus (et montages) en attente ou en cours, tous projets confondus, pilotables.

Le worker tourne sur plusieurs voies (app/lanes.py) : un seul calcul sur la carte graphique de ce PC à la fois,
les rendus ZeroGPU et les assemblages en parallèle. L'ordre de la file se change ici, et la file entière peut être
mise en pause (les rendus en cours finissent, rien de nouveau ne démarre)."""
from __future__ import annotations

import time
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app import db
from app.lanes import LABELS, LANES

from . import routes_jobs, routes_montages
from .common import get_or_404

router = APIRouter(prefix="/api/queue", tags=["queue"])


class MoveIn(BaseModel):
    job_id: str
    where: Literal["top", "up", "down", "bottom"]


def _project_names() -> dict[str, str]:
    with db.connect() as c:
        return {r["id"]: r["name"] for r in c.execute("SELECT id, name FROM projects")}


def snapshot() -> dict:
    names = _project_names()
    items = []
    for row in db.queue_rows():
        job = routes_jobs.public(row)
        job["project_name"] = names.get(row.get("project_id") or "")
        items.append(job)
    lanes = []
    for lane in LANES:
        mine = [j for j in items if j["lane"] == lane]
        running = next((j["id"] for j in mine if j["status"] in ("running", "cancelling", "pausing")), None)
        queued = [j for j in mine if j["status"] == "queued"]
        lanes.append({"id": lane, "label": LABELS[lane], "running": running, "queued": len(queued)})
    montages = [routes_montages.public(m) for m in db.all_rows("montages", 50)
                if m["status"] in ("queued", "running", "cancelling")]
    return {
        "paused": db.get_meta("queue_paused") == "1",
        "lanes": lanes,
        "items": items,
        "montages": montages,
        "counts": {
            "running": sum(1 for j in items if j["status"] in ("running", "cancelling", "pausing")),
            "queued": sum(1 for j in items if j["status"] == "queued"),
            "paused": sum(1 for j in items if j["status"] == "paused"),
            "review": sum(1 for j in items if j["status"] == "review"),
            "montages": len(montages),
        },
        "now": time.time(),
    }


@router.get("")
def get_queue() -> dict:
    return snapshot()


@router.post("/pause")
def pause_queue() -> dict:
    """Plus rien ne démarre ; les rendus en cours vont jusqu'au bout (ou se mettent en pause un par un)."""
    db.set_meta("queue_paused", "1")
    return snapshot()


@router.post("/resume")
def resume_queue() -> dict:
    db.set_meta("queue_paused", "0")
    return snapshot()


@router.post("/move")
def move(body: MoveIn) -> dict:
    get_or_404("jobs", body.job_id, "Rendu")
    try:
        db.move_job(body.job_id, body.where)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return snapshot()


@router.post("/cancel-queued")
def cancel_queued() -> dict:
    """Vide la file : les rendus en attente sont annulés (ceux en cours et en pause ne bougent pas)."""
    with db.connect() as c:
        c.execute("UPDATE jobs SET status = 'cancelled', finished_at = ? WHERE status = 'queued' "
                  "AND json_extract(params, '$.review_step') IS NULL", (time.time(),))
    return snapshot()
