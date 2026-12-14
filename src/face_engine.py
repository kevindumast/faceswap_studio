"""Moteur des niveaux 1 et 2 : quel modèle génère le visage, à quelle résolution, et ce qui l'entoure.

Réglages (section `face_engine` de config.yaml, remplacée par celle du profil matériel actif) :
- swapper : inswapper_128 (d'origine), hyperswap_1a/1b/1c_256 ou alphaface_256 (modèles FaceFusion, 256 px) ;
- pixel_boost : résolution de travail du visage. Au-delà de la taille du modèle, le visage aligné est découpé en
  sous-grilles entrelacées (1 pixel sur 2 en 512 pour un modèle 256), chacune passée au modèle, puis retissées :
  un vrai visage 512 px au lieu d'un 256 px agrandi au recollage ;
- occluder : XSeg (entraîné sur mains, verres, micros devant le visage) en plus de la segmentation BiSeNet ;
- restorer / restore_blend : modèle de l'option « netteté » (CodeFormer ou GPEN 512) et part du visage restauré ;
- landmarks : detector (5 points du détecteur, d'origine) ou hrffa (68 points, alignement plus stable) ;
- identity_weight : poids de l'identité source (repris du « face swapper weight » de FaceFusion). 0,5 = neutre
  (d'origine) ; au-dessus, l'identité envoyée au modèle est éloignée de celle de l'acteur (jusqu'à
  source × 1,35 − acteur × 0,35 à 1), ce qui accentue les traits de la personne ; au-dessous, l'acteur reste plus présent.

Valeurs par défaut = comportement d'origine (portable). Les modèles FaceFusion sont téléchargés depuis
huggingface.co/facefusion (licence non commerciale, comme inswapper).
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .config import load_config, providers
from .faces import ModelsMissing

DEFAULTS = {
    "swapper": "inswapper_128",
    "pixel_boost": 128,
    "occluder": "none",
    "restorer": "codeformer",
    "restore_blend": 1.0,
    "landmarks": "detector",
    # AlphaFace attend l'embedding ArcFace brut (non normalisé) ; la bibliothèque ne garde que l'embedding normalisé,
    # remis à l'échelle d'un embedding brut typique (w600k_r50 : norme ≈ 20-25 sur un visage net).
    "alphaface_embedding_scale": 22.0,
    "identity_weight": 0.5,
}
NEUTRAL_WEIGHT = 0.5

# Modèles de swap : taille native, famille (prétraitement), dépôt Hugging Face facefusion.
SWAPPERS = {
    "inswapper_128": {"size": 128, "kind": "inswapper"},
    "hyperswap_1a_256": {"size": 256, "kind": "hyperswap", "repo": "models-3.3.0"},
    "hyperswap_1b_256": {"size": 256, "kind": "hyperswap", "repo": "models-3.3.0"},
    "hyperswap_1c_256": {"size": 256, "kind": "hyperswap", "repo": "models-3.3.0"},
    "alphaface_256": {"size": 256, "kind": "alphaface", "repo": "models-3.9.0"},
}
OCCLUDERS = {"xseg_1": "models-3.1.0", "xseg_2": "models-3.1.0", "xseg_3": "models-3.2.0"}
RESTORERS = {"gpen_bfr_512": "models-3.0.0"}       # codeformer : fichier models.restore d'origine
LANDMARKERS = {"hrffa": "models-3.9.0"}
DEFAULT_URL = "https://huggingface.co/facefusion/{repo}/resolve/main/{file}"

# Gabarit d'alignement d'inswapper (ArcFace 112 recentré sur 128 px), en fraction du côté : même cadrage pour tous.
TEMPLATE_ARCFACE_128 = np.array([
    [0.36167656, 0.40387734],
    [0.63696719, 0.40235469],
    [0.50019687, 0.56044219],
    [0.38710391, 0.72160547],
    [0.61507734, 0.72034453],
], np.float32)

_lock = threading.Lock()


def settings(cfg=None) -> dict:
    cfg = cfg or load_config()
    out = dict(DEFAULTS)
    out.update(cfg.get("face_engine") or {})
    if out["swapper"] not in SWAPPERS:
        raise ValueError(f"face_engine.swapper inconnu : {out['swapper']} ({', '.join(SWAPPERS)})")
    size = SWAPPERS[out["swapper"]]["size"]
    boost = int(out.get("pixel_boost") or size)
    out["pixel_boost"] = max(size, boost // size * size)   # multiple de la taille du modèle
    if out["occluder"] not in ("none", *OCCLUDERS):
        raise ValueError(f"face_engine.occluder inconnu : {out['occluder']}")
    if out["restorer"] not in ("codeformer", *RESTORERS):
        raise ValueError(f"face_engine.restorer inconnu : {out['restorer']}")
    if out["landmarks"] not in ("detector", *LANDMARKERS):
        raise ValueError(f"face_engine.landmarks inconnu : {out['landmarks']}")
    out["identity_weight"] = float(out["identity_weight"])
    if not 0.0 <= out["identity_weight"] <= 1.0:
        raise ValueError(f"face_engine.identity_weight doit être entre 0 et 1 : {out['identity_weight']}")
    return out


def model_file(name: str) -> Path:
    """Chemin d'un modèle FaceFusion (models/<nom>.onnx)."""
    return load_config().path("models") / f"{name}.onnx"


def _repo(name: str) -> str:
    return {**{k: v.get("repo") for k, v in SWAPPERS.items()}, **OCCLUDERS, **RESTORERS, **LANDMARKERS}[name]


def extra_models(cfg=None) -> list[str]:
    """Modèles FaceFusion nécessaires aux réglages actifs (en plus de buffalo_l / inswapper / BiSeNet / CodeFormer)."""
    s = settings(cfg)
    names = [s["swapper"]] if s["swapper"] != "inswapper_128" else []
    names += [s["occluder"]] if s["occluder"] != "none" else []
    names += [s["landmarks"]] if s["landmarks"] != "detector" else []
    return names


def candidate_models() -> list[str]:
    """Tous les modèles comparés par le banc (scripts/bench_level.py --moteurs) : groupe de téléchargement « max »."""
    return [n for n in SWAPPERS if n != "inswapper_128"] + ["xseg_1", "hrffa", "gpen_bfr_512"]


def urls(name: str) -> list[str]:
    cfg = load_config()
    template = cfg.get("models", {}).get("facefusion_url", DEFAULT_URL)
    return [template.format(repo=_repo(name), file=f"{name}.onnx")]


@lru_cache(maxsize=8)
def _session(name: str, role: str = "swap"):
    import onnxruntime as ort

    path = model_file(name)
    if not path.is_file():
        raise ModelsMissing(f"{path.name} absent. Lancez : python scripts/download_models.py --level max")
    return ort.InferenceSession(str(path), providers=providers(load_config(), role=role))


def reset() -> None:
    _session.cache_clear()


# ---------------------------------------------------------------------------------------------------------------- swap

def align_matrix(kps: np.ndarray, size: int) -> np.ndarray:
    """Matrice image → visage aligné de côté `size` (gabarit ArcFace 128, comme inswapper)."""
    M, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), TEMPLATE_ARCFACE_128 * size,
                                       method=cv2.RANSAC, ransacReprojThreshold=100)
    return M


def implode(crop: np.ndarray, n: int) -> np.ndarray:
    """Visage aligné de côté size·n → n² sous-grilles entrelacées de côté size."""
    side = crop.shape[0] // n
    return crop.reshape(side, n, side, n, 3).transpose(1, 3, 0, 2, 4).reshape(n * n, side, side, 3)


def explode(tiles: np.ndarray, n: int) -> np.ndarray:
    """Inverse d'implode."""
    side = tiles.shape[1]
    return tiles.reshape(n, n, side, side, 3).transpose(2, 0, 3, 1, 4).reshape(side * n, side * n, 3)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32).reshape(1, -1)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def balance_identity(source: np.ndarray, target: np.ndarray | None, weight: float) -> np.ndarray:
    """Identité source pondérée par celle de l'acteur (comme le « face swapper weight » de FaceFusion).

    weight 0,5 → source seule ; 1 → source × 1,35 − acteur × 0,35 (traits de la personne accentués) ;
    0 → source × 0,65 + acteur × 0,35. Pas de renormalisation : c'est ce que reçoivent les modèles dans FaceFusion.
    """
    v = _unit(source)
    if target is None or weight == NEUTRAL_WEIGHT:
        return v
    w = float(np.interp(weight, [0.0, 1.0], [0.35, -0.35]))
    return (v * (1.0 - w) + _unit(target) * w).astype(np.float32)


def target_identity(frame: np.ndarray, target_face) -> np.ndarray:
    """Identité de l'acteur remplacé : celle du suivi (stable d'une image à l'autre, donc sans scintillement),
    sinon celle du visage de cette image (calculée au besoin)."""
    ref = getattr(target_face, "target_identity", None)
    if ref is not None:
        return np.asarray(ref, np.float32)
    if getattr(target_face, "normed_embedding", None) is None:
        from .faces import embed

        embed(frame, target_face)
    return np.asarray(target_face.normed_embedding, np.float32)


def source_vector(kind: str, normed: np.ndarray, s: dict, target: np.ndarray | None = None) -> np.ndarray:
    """Vecteur d'identité attendu par chaque famille de modèle (`target` : identité de l'acteur, pour identity_weight)."""
    v = balance_identity(normed, target, float(s.get("identity_weight", NEUTRAL_WEIGHT)))
    if kind == "inswapper":
        from .swap import swapper

        latent = v @ swapper().emap
        return (latent / np.linalg.norm(latent)).astype(np.float32)
    if kind == "alphaface":
        return (v * float(s["alphaface_embedding_scale"])).astype(np.float32)
    return v   # hyperswap : embedding normalisé


def to_blob(tiles: np.ndarray, kind: str) -> np.ndarray:
    """Sous-grilles BGR uint8 (N, s, s, 3) → entrée du modèle (N, 3, s, s), RGB."""
    x = tiles[..., ::-1].astype(np.float32) / 255.0
    if kind == "hyperswap":
        x = (x - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def from_blob(y: np.ndarray, kind: str) -> np.ndarray:
    """Sortie du modèle (N, 3, s, s), RGB → BGR uint8 (N, s, s, 3)."""
    y = y.transpose(0, 2, 3, 1)
    if kind == "hyperswap":
        y = y * 0.5 + 0.5
    return (np.clip(y, 0.0, 1.0)[..., ::-1] * 255.0).round().astype(np.uint8)


def _run_tiles(sess, kind: str, tiles: np.ndarray, source: np.ndarray) -> np.ndarray:
    inputs = sess.get_inputs()
    target_in = next((i for i in inputs if "target" in i.name), None) or next(i for i in inputs if len(i.shape) == 4)
    source_in = next(i for i in inputs if i is not target_in)
    blob = to_blob(tiles, kind)
    batch = not isinstance(target_in.shape[0], int) or len(blob) == 1
    if batch:
        out = sess.run(None, {target_in.name: blob, source_in.name: np.repeat(source, len(blob), axis=0)})[0]
    else:
        out = np.concatenate([sess.run(None, {target_in.name: blob[i:i + 1], source_in.name: source})[0]
                              for i in range(len(blob))])
    return from_blob(out, kind)


def generate(frame: np.ndarray, target_face, source_face) -> tuple[np.ndarray, np.ndarray]:
    """Visage généré aligné (BGR uint8, côté = pixel_boost) et matrice image → cet espace aligné."""
    s = settings()
    model = SWAPPERS[s["swapper"]]
    size, kind, boost = model["size"], model["kind"], s["pixel_boost"]
    weighted = s["identity_weight"] != NEUTRAL_WEIGHT
    if kind == "inswapper" and boost == size and not weighted:
        from .swap import swapper   # chemin d'origine, inchangé

        with _lock:
            return swapper().get(frame, target_face, source_face, paste_back=False)
    M = align_matrix(target_face.kps, boost)
    crop = cv2.warpAffine(frame, M, (boost, boost), borderMode=cv2.BORDER_REPLICATE)
    n = boost // size
    if kind == "inswapper":
        from .swap import swapper

        sess = swapper().session
    else:
        sess = _session(s["swapper"])
    target = target_identity(frame, target_face) if weighted else None
    source = source_vector(kind, source_face.normed_embedding, s, target)
    with _lock:
        tiles = _run_tiles(sess, kind, implode(crop, n), source)
    return explode(tiles, n), M


# ----------------------------------------------------------------------------------------------------------- occlusion

def occluder_visible(crop: np.ndarray) -> np.ndarray | None:
    """Où le visage est visible selon XSeg (0–1, même taille que `crop`, visage aligné), None sans occluder."""
    name = settings()["occluder"]
    if name == "none":
        return None
    sess = _session(name, role="analysis")
    inp = sess.get_inputs()[0]
    side = inp.shape[1] if isinstance(inp.shape[1], int) else 256
    x = cv2.resize(crop, (side, side)).astype(np.float32)[None] / 255.0     # NHWC, BGR
    with _lock:
        y = sess.run(None, {inp.name: x})[0]
    y = np.asarray(y, np.float32).reshape(side, side, -1)[..., 0].clip(0, 1)
    return cv2.resize(y, crop.shape[:2][::-1])


# ----------------------------------------------------------------------------------------------------------- landmarks

def landmarks_68(frame: np.ndarray, bbox) -> np.ndarray:
    """68 points du visage (hrffa) dans le repère de l'image."""
    sess = _session("hrffa", role="analysis")
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    scale = 256.0 / (max(x2 - x1, y2 - y1, 1.0) * 1.7)
    tx, ty = (256.0 - (x1 + x2) * scale) * 0.5, (256.0 - (y1 + y2) * scale) * 0.5
    A = np.array([[scale, 0, tx], [0, scale, ty]], np.float32)
    crop = cv2.warpAffine(frame, A, (256, 256))
    blob = ((crop[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
    with _lock:
        pts = sess.run(None, {sess.get_inputs()[0].name: blob})[0].reshape(-1, 2) * 256.0
    return cv2.transform(pts.reshape(1, -1, 2), cv2.invertAffineTransform(A)).reshape(-1, 2)


def five_from_68(pts: np.ndarray) -> np.ndarray:
    """Centres des yeux, bout du nez, coins de la bouche (même ordre que le détecteur)."""
    return np.array([pts[36:42].mean(axis=0), pts[42:48].mean(axis=0), pts[30], pts[48], pts[54]], np.float32)


def refine_kps(frame: np.ndarray, face) -> None:
    """Remplace les 5 points du détecteur par ceux du modèle de repères (réglage `landmarks`), si plausibles."""
    if settings()["landmarks"] == "detector" or getattr(face, "_refined", False):
        return
    kps = np.asarray(face.kps, np.float32)
    refined = five_from_68(landmarks_68(frame, face.bbox))
    size = max(float(face.bbox[2] - face.bbox[0]), float(face.bbox[3] - face.bbox[1]), 1.0)
    # Repères aberrants (visage coupé par le bord, flou extrême) : on garde ceux du détecteur.
    if float(np.mean(np.linalg.norm(refined - kps, axis=1))) < 0.15 * size:
        face.kps = refined
    face._refined = True
