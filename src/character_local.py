"""Niveau 4 sur ce PC : Wan2.2-Animate-14B dans ComfyUI (profil « Pleine puissance », section levels.character.local).

L'installation Wan (PyTorch XPU, ComfyUI, poids, prétraitement) vit hors du dépôt, dans `root` : l'appli n'en importe
rien, elle lance scripts/wan_local.py avec le Python de cette installation. ComfyUI est démarré pour le rendu puis
arrêté : à 720p il occupe jusqu'à ~70 Go (carte intégrée = mémoire partagée avec la RAM), rien ne doit rester chargé
entre deux rendus.

Fait pour tourner la nuit sans surveillance : si la carte décroche (DEVICE_LOST) ou que ComfyUI plante, ComfyUI est
relancé et le rendu reprend au bloc de 77 images où il s'était arrêté (blocs finis gardés dans le dossier de travail).
"""
from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable

from .config import load_config

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "scripts" / "wan_local.py"
RESOLUTIONS = ("480p", "720p")
# Secondes de calcul par seconde de vidéo, mesurées sur Core Ultra X7 358H + Arc B390 (4 étapes) ; recalées après
# chaque rendu (meta character_local_s_per_s:<résolution>).
DEFAULT_S_PER_S = {"480p": 245.0, "720p": 890.0, "head": 260.0}   # head : niveau 3, 6 étapes ramenées à 4
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class LocalCancelled(Exception):
    pass


def settings() -> dict | None:
    """Réglages du moteur local, ou None s'il n'est pas activé / pas installé sur ce PC."""
    cfg = load_config().get("levels", {}).get("character", {}).get("local") or {}
    if not cfg.get("enabled"):
        return None
    root = Path(cfg.get("root", ""))
    if not (root / ".venv" / "Scripts" / "python.exe").is_file() or not (root / "ComfyUI" / "main.py").is_file():
        return None
    return {"root": root, "port": int(cfg.get("port", 8188)), "retries": int(cfg.get("retries", 3))}


def available() -> bool:
    return settings() is not None


class Comfy:
    """ComfyUI de l'installation Wan : réutilisé s'il tourne déjà, sinon démarré ici (et arrêté par stop())."""

    def __init__(self, root: Path, port: int):
        self.root, self.port, self.proc = root, port, None
        self.url = f"http://127.0.0.1:{port}"

    def alive(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/system_stats", timeout=3):
                return True
        except Exception:
            return False

    def start(self, timeout: float = 300) -> None:
        if self.alive():
            return
        log = open(ROOT / "data" / "comfyui.log", "ab")   # noqa: SIM115 (fermé avec le processus)
        self.proc = subprocess.Popen(
            [str(self.root / ".venv" / "Scripts" / "python.exe"), "-u", "main.py", "--listen", "127.0.0.1",
             "--port", str(self.port), "--preview-method", "none", "--disable-auto-launch", "--disable-smart-memory",
             # Carte intégrée : sa mémoire est celle du PC. Décharger le modèle « vers le processeur » le recopiait
             # (18 Go de plus) et épuisait la mémoire à la fin de chaque bloc ; il reste chargé d'un bloc à l'autre.
             "--highvram"],
            cwd=self.root / "ComfyUI", stdout=log, stderr=subprocess.STDOUT, creationflags=_NO_WINDOW)
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError("ComfyUI s'est arrêté au démarrage (voir data/comfyui.log).")
            if self.alive():
                return
            time.sleep(2)
        raise RuntimeError("ComfyUI ne répond pas (voir data/comfyui.log).")

    def interrupt(self) -> None:
        try:
            req = urllib.request.Request(self.url + "/interrupt", b"{}", {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=5).close()
        except Exception:
            pass

    def stop(self) -> None:
        """Arrête le ComfyUI démarré ici : libère toute sa mémoire (et une carte qui a décroché)."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


class LocalWanClient:
    """Même usage que ZeroGPUClient.replace pour le niveau 4, mais sur ce PC."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def replace(self, clip: Path, reference: Path, payload: dict, generated: Path, mask: Path,
                should_cancel: Callable[[], bool], progress: Callable[[str, int, int], None]) -> dict:
        root = self.cfg["root"]
        comfy = Comfy(root, self.cfg["port"])
        work = generated.parent / f"wan_{generated.stem}"
        errors: list[str] = []
        try:
            for attempt in range(1 + self.cfg["retries"]):
                if attempt:
                    progress("retry", attempt, self.cfg["retries"])
                comfy.start()
                try:
                    result = self._run(root, comfy, clip, reference, payload, work, generated, mask, should_cancel, progress)
                    if errors:
                        result.setdefault("warnings", []).append(
                            f"Carte relancée {len(errors)} fois pendant le rendu (repris au bloc interrompu).")
                    return result
                except LocalCancelled:
                    raise
                except RuntimeError as exc:
                    errors.append(str(exc))
                    comfy.stop()          # carte qui a décroché : seul un nouveau processus la retrouve
                    if comfy.alive():     # ComfyUI lancé à la main : on ne peut pas le relancer d'ici
                        break
                    time.sleep(10)
            raise RuntimeError(f"Moteur local du niveau 4 : {errors[-1] if errors else 'échec'}")
        finally:
            comfy.stop()

    def _run(self, root, comfy, clip, reference, payload, work, generated, mask, should_cancel, progress) -> dict:
        cmd = [str(root / ".venv" / "Scripts" / "python.exe"), "-u", str(RUNNER), str(root), comfy.url, str(clip),
               str(reference), json.dumps(payload), str(work), str(generated), str(mask)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", creationflags=_NO_WINDOW)
        lines: queue.Queue[str | None] = queue.Queue()

        def pump() -> None:
            for line in proc.stdout:
                lines.put(line.rstrip())
            lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        result, error, tail = None, None, []
        while True:
            if should_cancel():
                comfy.interrupt()
                proc.kill()
                raise LocalCancelled()
            try:
                line = lines.get(timeout=1)
            except queue.Empty:
                continue
            if line is None:
                break
            if line.startswith("STAGE "):
                _, name, done, total = line.split()
                progress(name, int(done), int(total))
            elif line.startswith("RESULT "):
                result = json.loads(line[7:])
            elif line.startswith("ERROR "):
                error = line[6:]
            else:
                tail = (tail + [line])[-20:]
        proc.wait()
        if proc.returncode != 0 or result is None:
            raise RuntimeError(error or (tail[-1] if tail else f"code {proc.returncode}"))
        return result
