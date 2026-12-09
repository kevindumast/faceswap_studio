"""Projets : chaque création (vidéo, passage, personnes, niveau, rendus) est un projet qu'on peut laisser de côté et
reprendre. Plusieurs projets avancent en parallèle : pendant que l'un attend dans la file, on prépare le suivant."""
from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app import db

from .common import get_or_404

router = APIRouter(prefix="/api/projects", tags=["projects"])

# Session de travail d'un projet (miroir de l'état du frontend) : gardée telle quelle, le frontend la valide.
MAX_STATE_BYTES = 200_000


class ProjectIn(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    state: dict | None = None


class ProjectPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    state: dict | None = None
    archived: bool | None = None


class DuplicateIn(BaseModel):
    # same : même vidéo et même passage (une variante) ; new_video : mêmes personnes et niveau, autre vidéo.
    mode: str = Field(default="same", pattern="^(same|new_video)$")
    name: str | None = Field(default=None, max_length=120)


def _check_state(state: dict | None) -> dict:
    import json

    state = state or {}
    if len(json.dumps(state)) > MAX_STATE_BYTES:
        raise HTTPException(413, "État du projet trop volumineux.")
    return state


def _counts(project_ids: list[str]) -> dict[str, dict]:
    """Rendus de chaque projet par état, et le dernier rendu (vignette, statut)."""
    out: dict[str, dict] = {pid: {"counts": {}, "last_job": None, "renders": 0} for pid in project_ids}
    if not project_ids:
        return out
    marks = ",".join("?" * len(project_ids))
    with db.connect() as c:
        for r in c.execute(f"SELECT project_id, status, COUNT(*) AS n FROM jobs WHERE project_id IN ({marks}) "
                           "GROUP BY project_id, status", project_ids):
            out[r["project_id"]]["counts"][r["status"]] = r["n"]
            out[r["project_id"]]["renders"] += r["n"]
        for r in c.execute(f"SELECT id, project_id, status, created_at FROM jobs WHERE project_id IN ({marks}) "
                           "ORDER BY created_at DESC", project_ids):
            if out[r["project_id"]]["last_job"] is None:
                out[r["project_id"]]["last_job"] = {"id": r["id"], "status": r["status"]}
    return out


def public(row: dict, extra: dict | None = None) -> dict:
    state = row["state"] or {}
    video_id = state.get("videoId")
    video = db.get("videos", video_id) if isinstance(video_id, str) and video_id.isalnum() else None
    extra = extra if extra is not None else _counts([row["id"]])[row["id"]]
    last = extra["last_job"]
    return {
        "id": row["id"],
        "name": row["name"],
        "state": state,
        "archived": bool(row["archived"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "video_title": video["title"] if video else None,
        "poster_url": f"/api/videos/{video_id}/poster.jpg" if video and video["status"] == "ready" else None,
        "thumb_url": f"/api/jobs/{last['id']}/preview.jpg" if last and last["status"] == "done" else None,
        "counts": extra["counts"],
        "renders": extra["renders"],
    }


@router.get("")
def list_projects(archived: bool = False) -> list[dict]:
    with db.connect() as c:
        rows = [db._row(r) for r in c.execute(
            "SELECT * FROM projects WHERE archived = ? ORDER BY updated_at DESC LIMIT 300", (int(archived),))]
    counts = _counts([r["id"] for r in rows])
    return [public(r, counts[r["id"]]) for r in rows]


@router.post("")
def create_project(body: ProjectIn) -> dict:
    now = time.time()
    pid = db.new_id()
    name = (body.name or "").strip() or f"Projet du {time.strftime('%d/%m à %H:%M')}"
    db.insert("projects", id=pid, name=name, state=_check_state(body.state), archived=0, created_at=now, updated_at=now)
    return public(db.get("projects", pid))


@router.get("/{project_id}")
def get_project(project_id: str) -> dict:
    return public(get_or_404("projects", project_id, "Projet"))


@router.patch("/{project_id}")
def update_project(project_id: str, body: ProjectPatch) -> dict:
    get_or_404("projects", project_id, "Projet")
    values: dict = {"updated_at": time.time()}
    if body.name is not None:
        values["name"] = body.name.strip() or "Projet"
    if body.state is not None:
        values["state"] = _check_state(body.state)
    if body.archived is not None:
        values["archived"] = int(body.archived)
    db.update("projects", project_id, **values)
    return public(db.get("projects", project_id))


@router.post("/{project_id}/duplicate")
def duplicate_project(project_id: str, body: DuplicateIn) -> dict:
    src = get_or_404("projects", project_id, "Projet")
    state = dict(src["state"] or {})
    state["jobId"] = None
    if body.mode == "new_video":
        # Mêmes personnes et même niveau : il ne reste qu'à choisir la vidéo (les associations seront refaites).
        state.update(step=0, videoId=None, selection=None, mappings=[], keepPeople=True)   # accord gardé : mêmes personnes
    else:
        state["step"] = min(int(state.get("step") or 0), 2)
    now = time.time()
    pid = db.new_id()
    name = (body.name or "").strip() or f"{src['name']} ({'autre vidéo' if body.mode == 'new_video' else 'variante'})"
    db.insert("projects", id=pid, name=name[:120], state=state, archived=0, created_at=now, updated_at=now)
    return public(db.get("projects", pid))


@router.delete("/{project_id}")
def delete_project(project_id: str) -> dict:
    """Supprime le projet, pas ses rendus : ils restent dans l'historique (sans projet)."""
    get_or_404("projects", project_id, "Projet")
    with db.connect() as c:
        if c.execute("SELECT COUNT(*) AS n FROM jobs WHERE project_id = ? AND status IN "
                     "('running', 'cancelling', 'pausing')", (project_id,)).fetchone()["n"]:
            raise HTTPException(409, "Un rendu de ce projet est en cours : annule-le ou attends la fin.")
        c.execute("UPDATE jobs SET project_id = NULL WHERE project_id = ?", (project_id,))
    db.delete("projects", project_id)
    return {"ok": True}
