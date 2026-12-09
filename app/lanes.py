"""Voies du worker : ce qui peut tourner en même temps sans dépasser la mémoire de la carte graphique.

- gpu    : tout calcul sur ce PC (niveaux 1-3, Wan local, recalcul des corrections). Une seule tâche à la fois :
           la mémoire de la carte est partagée et Wan est déjà à la limite.
- remote : calcul sur un Space ZeroGPU (niveaux 1-2 avec l'option GPU, niveau 4 sur le Space). Ce PC ne fait que
           découper, envoyer et assembler : tourne en parallèle de la voie gpu.
- cpu    : assemblage final après vérification (ffmpeg seul) : court, en parallèle de tout.

Le niveau 4 sur le Space refait ensuite le visage sur ce PC : cette retouche attend que la carte soit libre
(verrou partagé du worker), le reste du rendu continue en parallèle.
"""
from __future__ import annotations

from src.levels import CHARACTER, HEAD

LANES = ("gpu", "remote", "cpu")
LABELS = {"gpu": "Ce PC (carte graphique)", "remote": "ZeroGPU (en ligne)", "cpu": "Assemblage"}


def lane_of(params: dict) -> str:
    step = params.get("review_step")
    if step == "assemble":
        return "cpu"
    if step == "fix":
        return "gpu"
    level = params.get("level")
    if params.get("engine") == "local" and level in (CHARACTER, HEAD):
        return "gpu"
    if level == CHARACTER or params.get("use_gpu"):
        return "remote"
    return "gpu"
