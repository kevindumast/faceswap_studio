"""Échanges avec le téléphone (iPhone, Android) sur le Wi-Fi de la maison.

AirDrop ne va que d'un appareil Apple à un autre : à la place, l'appli affiche un QR code que le téléphone ouvre dans
son navigateur.
- Envoi vers le PC : le téléphone choisit une vidéo ou des photos dans sa galerie et les envoie.
- Envoi vers le téléphone : la page d'un rendu fini, pour le regarder et l'enregistrer sur l'iPhone.

Sécurité : l'API complète reste sur 127.0.0.1. Seul ce petit serveur écoute sur le réseau local (port phone.port).
Il reçoit une vidéo ou des photos avec la clé secrète du QR code, et sert le résultat d'UN rendu avec une clé propre à
ce rendu (dérivée de la clé secrète) : un lien de rendu ne donne accès ni aux autres rendus ni à l'envoi. Il ne renvoie
jamais de liste. « Nouveau QR code » change la clé : tous les anciens liens cessent de marcher.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import socket
import threading
from pathlib import Path

import segno
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from app import db
from src.config import load_config

from . import routes_jobs, routes_people, routes_videos

log = logging.getLogger("phone")

PAGE = Path(__file__).with_name("phone_page.html")
RESULT_PAGE = Path(__file__).with_name("phone_result.html")
DEFAULT_PORT = 8001


def settings() -> dict:
    cfg = load_config().get("phone") or {}
    return {"enabled": bool(cfg.get("enabled", True)), "port": int(cfg.get("port", DEFAULT_PORT))}


def token() -> str:
    """Clé du QR code : tirée une fois, gardée dans la base (un QR imprimé ou en favori reste valable)."""
    t = db.get_meta("phone_token")
    if not t:
        t = secrets.token_urlsafe(16)
        db.set_meta("phone_token", t)
    return t


def lan_ip() -> str | None:
    """Adresse de ce PC sur le réseau local (celle de la carte qui sort vers Internet). Aucun paquet n'est envoyé."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 80))   # adresse de documentation : sert seulement à choisir la carte réseau
            ip = s.getsockname()[0]
        except OSError:
            return None
    return None if ip.startswith("127.") or ip == "0.0.0.0" else ip


def _check(t: str) -> None:
    if not secrets.compare_digest(t, token()):
        raise HTTPException(403, "Lien expiré : scanne à nouveau le QR code affiché sur le PC.")


def job_key(job_id: str) -> str:
    """Clé du lien d'un rendu : ne vaut que pour ce rendu."""
    return hmac.new(token().encode(), f"job:{job_id}".encode(), hashlib.sha256).hexdigest()[:24]


def _check_job(job_id: str, k: str) -> dict:
    if not job_id.isalnum() or not secrets.compare_digest(k, job_key(job_id)):
        raise HTTPException(403, "Lien expiré : scanne à nouveau le QR code affiché sur le PC.")
    job = db.get("jobs", job_id)
    if job is None or job["status"] != "done" or not (db.folder("jobs", job_id) / "result.mp4").is_file():
        raise HTTPException(404, "Ce rendu n'existe plus sur le PC.")
    return job


def _qr(url: str) -> str:
    return segno.make(url, error="m").png_data_uri(scale=10, border=4)


# --- Côté PC (API locale) : le lien et son QR code -------------------------------------------------------------------

router = APIRouter(prefix="/api/phone", tags=["phone"])


@router.get("")
def link() -> dict:
    s = settings()
    ip = lan_ip()
    url = f"http://{ip}:{s['port']}/?t={token()}" if ip and s["enabled"] else None
    return {"enabled": s["enabled"], "running": bool(_server and _server.started), "url": url,
            "qr": _qr(url) if url else None, "port": s["port"]}


@router.get("/job/{job_id}")
def job_link(job_id: str) -> dict:
    """Lien et QR code du résultat d'un rendu, à ouvrir sur le téléphone pour l'y enregistrer."""
    s = settings()
    ip = lan_ip()
    _check_job(job_id, job_key(job_id) if job_id.isalnum() else "")
    url = f"http://{ip}:{s['port']}/r/{job_id}?k={job_key(job_id)}" if ip and s["enabled"] else None
    return {"enabled": s["enabled"], "running": bool(_server and _server.started), "url": url,
            "qr": _qr(url) if url else None, "port": s["port"]}


@router.post("/reset")
def reset() -> dict:
    """Nouvelle clé : les anciens QR codes ne marchent plus."""
    db.set_meta("phone_token", secrets.token_urlsafe(16))
    return link()


# --- Côté téléphone (réseau local) : la page d'envoi et les deux envois -----------------------------------------------

phone_app = FastAPI(title="Faceswap Studio · envoi depuis le téléphone", docs_url=None, redoc_url=None, openapi_url=None)


@phone_app.get("/", response_class=HTMLResponse)
def page(t: str = Query("")) -> HTMLResponse:
    _check(t)
    cfg = load_config()
    html = (PAGE.read_text(encoding="utf-8")
            .replace("{{VIDEO_MAX_MB}}", str(cfg.upload.max_mb))
            .replace("{{PHOTO_MAX}}", str(cfg.photos.max)))
    return HTMLResponse(html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})


@phone_app.post("/video")
async def phone_video(t: str = Query(""), file: UploadFile = File(...)) -> dict:
    _check(t)
    v = await routes_videos.upload_video(file)
    return {"ok": True, "title": v["title"]}


@phone_app.post("/photos")
async def phone_photos(t: str = Query(""), files: list[UploadFile] = File(...), consent: bool = Form(False)) -> dict:
    _check(t)
    res = await routes_people.import_photos(files=files, consent=consent)
    imported = res["imported"]
    return {"ok": True, "faces": sum(1 for r in imported if r["ok"]), "without_face": sum(1 for r in imported if not r["ok"])}


@phone_app.get("/r/{job_id}", response_class=HTMLResponse)
def result_page(job_id: str, k: str = Query("")) -> HTMLResponse:
    job = _check_job(job_id, k)
    video = db.get("videos", job["video_id"]) or {}
    title = (video.get("title") or "Rendu").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = RESULT_PAGE.read_text(encoding="utf-8").replace("{{TITLE}}", title)
    return HTMLResponse(html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})


@phone_app.get("/r/{job_id}/video.mp4")
def result_video(job_id: str, k: str = Query(""), download: bool = False) -> FileResponse:
    _check_job(job_id, k)
    return routes_jobs.result(job_id, download=download)


# --- Démarrage, à côté de l'API ------------------------------------------------------------------------------------------

_server = None   # uvicorn.Server du téléphone, une fois lancé


def start_in_background() -> None:
    """Lance le serveur du téléphone dans un fil à part, sur toutes les cartes réseau. Un échec (port pris) n'empêche
    pas l'API de démarrer : le QR code l'indique alors."""
    s = settings()
    if not s["enabled"]:
        return
    import uvicorn

    def run() -> None:
        config = uvicorn.Config(phone_app, host="0.0.0.0", port=s["port"], log_level="warning")
        global _server
        _server = uvicorn.Server(config)
        try:
            _server.run()
        except BaseException as exc:   # uvicorn sort par SystemExit si le port est déjà pris
            log.warning("Envoi depuis le téléphone indisponible (port %s) : %s", s["port"], exc)

    threading.Thread(target=run, name="phone", daemon=True).start()
