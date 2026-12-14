"""Chargement de config.yaml. Le même fichier sert en local (CPU) et en cloud (GPU)."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


class Config(dict):
    """dict avec accès par attribut (cfg.segment.max_s)."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) else value

    def path(self, key: str) -> Path:
        p = Path(self["paths"][key])
        return p if p.is_absolute() else ROOT / p


PROFILE_FILE = "profil_moteur.txt"   # dans data/ (propre à chaque PC, jamais versionné)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in (over or {}).items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _raw() -> dict:
    path = Path(os.environ.get("FACESWAP_CONFIG", ROOT / "config.yaml"))
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _profile_path(raw: dict) -> Path:
    data = Path(raw["paths"]["data"])
    return (data if data.is_absolute() else ROOT / data) / PROFILE_FILE


def profile_list() -> list[dict]:
    """Profils de matériel de config.yaml (section profiles), dans leur ordre."""
    return [{"id": pid, "label": p.get("label", pid), "description": p.get("description", "")}
            for pid, p in (_raw().get("profiles") or {}).items()]


def active_profile(raw: dict | None = None) -> str:
    """Profil choisi sur ce PC (panneau Moteur), sinon `profile` de config.yaml. Inconnu → réglages d'origine."""
    raw = raw if raw is not None else _raw()
    profiles = raw.get("profiles") or {}
    path = _profile_path(raw)
    chosen = path.read_text(encoding="utf-8").strip() if path.is_file() else str(raw.get("profile", ""))
    return chosen if chosen in profiles else next(iter(profiles), "")


def set_profile(pid: str) -> None:
    raw = _raw()
    if pid not in (raw.get("profiles") or {}):
        raise KeyError(pid)
    path = _profile_path(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pid, encoding="utf-8")
    load_config.cache_clear()


@lru_cache(maxsize=1)
def load_config() -> Config:
    """config.yaml, avec par-dessus les réglages du profil de matériel actif (section profiles)."""
    raw = _raw()
    pid = active_profile(raw)
    cfg = _merge(raw, ((raw.get("profiles") or {}).get(pid) or {}).get("settings") or {})
    cfg["active_profile"] = pid
    return Config(cfg)


_ACCELERATORS = {"cuda": "CUDAExecutionProvider", "dml": "DmlExecutionProvider", "openvino": "OpenVINOExecutionProvider"}
_PACKAGES = {"cuda": "onnxruntime-gpu[cuda,cudnn]", "dml": "onnxruntime-directml",
             "openvino": "onnxruntime-openvino openvino (scripts\\activer_gpu.ps1 -OpenVino)"}


class DeviceUnavailable(RuntimeError):
    pass


def accelerator(cfg: Config | None = None) -> str:
    """Moteur effectif : cuda, dml ou cpu.

    `device: auto` prend le meilleur disponible (CUDA, puis DirectML, puis OpenVINO, puis CPU). Un moteur demandé explicitement
    mais absent lève une erreur : jamais de bascule silencieuse vers un CPU dix fois plus lent.
    """
    import onnxruntime

    cfg = cfg or load_config()
    wanted = str(cfg.get("device", "cpu"))
    available = onnxruntime.get_available_providers()
    if wanted == "auto":
        return next((name for name, prov in _ACCELERATORS.items() if prov in available), "cpu")
    if wanted in _ACCELERATORS and _ACCELERATORS[wanted] not in available:
        raise DeviceUnavailable(
            f"config.yaml demande device: {wanted}, mais ce moteur n'est pas installé "
            f"(uv pip install {_PACKAGES[wanted]}). Mettez device: cpu ou device: auto."
        )
    return wanted if wanted in _ACCELERATORS else "cpu"


@lru_cache(maxsize=1)
def _preload_cuda() -> None:
    import onnxruntime

    if hasattr(onnxruntime, "preload_dlls"):  # DLL CUDA / cuDNN installées par pip
        onnxruntime.preload_dlls()


@lru_cache(maxsize=1)
def _preload_openvino() -> None:
    """Windows : les bibliothèques OpenVINO viennent du paquet « openvino », à ajouter au chemin des DLL."""
    if sys.platform != "win32":
        return
    try:
        from onnxruntime.tools import add_openvino_win_libs

        add_openvino_win_libs.add_openvino_libs_to_path()
    except Exception:  # noqa: BLE001 (paquet openvino absent : onnxruntime le signalera à la création de session)
        pass


def providers(cfg: Config | None = None, role: str = "swap") -> list:
    """Moteurs onnxruntime pour un modèle. role = "swap" (le plus lourd) ou "analysis" (détection, identité, segmentation).

    DirectML avec `dml_placement: split` (portable avec deux cartes) : le swap garde la carte la plus puissante et toute
    sa mémoire dédiée, l'analyse part sur la carte intégrée (mémoire partagée). Sur une carte dédiée de 2 Go, charger
    tous les modèles au même endroit la sature et divise la vitesse du swap par deux.
    """
    import onnxruntime

    onnxruntime.set_default_logger_severity(3)  # masque les warnings « initializer inutilisé » d'inswapper
    cfg = cfg or load_config()
    acc = accelerator(cfg)
    if acc == "cuda":
        _preload_cuda()
        return [("CUDAExecutionProvider", {"device_id": int(cfg.get("cuda_device_id", 0))}), "CPUExecutionProvider"]
    if acc == "dml":
        # Pas d'index de carte en dur : Windows classe les cartes par puissance.
        split = cfg.get("dml_placement", "single") == "split" and role == "analysis"
        preference = "minimum_power" if split else "high_performance"
        return [("DmlExecutionProvider", {"performance_preference": preference, "device_filter": "gpu"}),
                "CPUExecutionProvider"]
    if acc == "openvino":
        # Carte Intel (Arc) via OpenVINO : même réglage que FaceFusion (GPU, FP32). Les modèles compilés sont gardés
        # dans models/openvino_cache : la compilation (lente) n'a lieu qu'au premier rendu.
        _preload_openvino()
        options = {"device_type": str(cfg.get("openvino_device", "GPU")),
                   "precision": str(cfg.get("openvino_precision", "FP32"))}
        try:
            cache = cfg.path("models") / "openvino_cache"
            cache.mkdir(parents=True, exist_ok=True)
            options["cache_dir"] = str(cache)
        except Exception:  # noqa: BLE001 (config de test sans chemins)
            pass
        return [("OpenVINOExecutionProvider", options), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]
