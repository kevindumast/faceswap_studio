"""Suivi du visage cible et lissage des landmarks entre frames (anti-jitter)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .faces import area, iou


class TargetTracker:
    """Choisit, frame après frame, le visage qui correspond à l'identité cible.

    - Vérification d'identité (ArcFace) toutes les `verify_every` frames ou dès que le suivi est perdu.
    - Entre deux vérifications, on suit le visage par recouvrement de boîte (pas d'embedding : plus rapide).
    - En secours, un visage qui recouvre la position précédente est accepté avec un seuil d'identité plus bas
      (profil, flou de mouvement).
    """

    def __init__(self, reference: np.ndarray, threshold: float, smoothing: float,
                 hold_frames: int = 2, verify_every: int = 12):
        self.reference = reference
        self.threshold = threshold
        self.smoothing = smoothing
        self.hold_frames = hold_frames
        self.verify_every = verify_every
        self.prev_bbox = None
        self.prev_kps = None
        self.missed = 0
        self.since_verify = verify_every
        try:
            from .config import load_config
            rcfg = load_config().get("render", {}) or {}
        except Exception:   # noqa: BLE001 (tests sans configuration)
            rcfg = {}
        # « oneeuro » : filtre One Euro (repères quasi immobiles au repos, suivi sans retard quand la tête bouge vite) ;
        # sinon moyenne glissante adaptative (comportement d'origine).
        self.mode = str(rcfg.get("smoothing_mode", "ema"))
        self.min_cutoff = float(rcfg.get("smoothing_min_cutoff", 1.2))   # Hz : plus bas = plus stable au repos
        self.beta = float(rcfg.get("smoothing_beta", 4.0))               # plus haut = moins de retard en mouvement
        self.fps = float(rcfg.get("smoothing_fps", 30.0))
        self._dx: np.ndarray | None = None
        self.hold_swap = int(rcfg.get("track_hold_swap", 0))   # images où le dernier visage est gardé s'il est perdu
        self.last_face = None

    def _by_identity(self, faces: list):
        best, best_score = None, -1.0
        for face in faces:
            sim = float(np.dot(face.normed_embedding, self.reference))
            overlap = iou(face.bbox, self.prev_bbox) if self.prev_bbox is not None else 0.0
            ok = sim >= self.threshold or (overlap > 0.5 and sim >= self.threshold * 0.5)
            score = sim + 0.3 * overlap
            if ok and score > best_score:
                best, best_score = face, score
        return best

    def _by_position(self, faces: list):
        if self.prev_bbox is None or not faces:
            return None
        best = max(faces, key=lambda f: iou(f.bbox, self.prev_bbox))
        return best if iou(best.bbox, self.prev_bbox) > 0.5 else None

    def smooth(self, face) -> None:
        """EMA adaptative : forte au repos, quasi nulle quand la tête bouge vite (pas de retard).

        La boîte est lissée comme les points clés : le recadrage du teint, son ellipse et la bande du cou en dépendent.
        """
        kps = np.asarray(face.kps, dtype=np.float32)
        bbox = np.asarray(face.bbox[:4], dtype=np.float32)
        if self.mode == "oneeuro" and self.smoothing > 0:
            self._one_euro(face, kps, bbox)
            return
        if self.prev_kps is not None and self.smoothing > 0:
            size = max(np.sqrt(area(bbox)), 1.0)
            motion = float(np.mean(np.linalg.norm(kps - self.prev_kps, axis=1))) / size
            alpha = self.smoothing * max(0.0, 1.0 - motion / 0.05)
            kps = alpha * self.prev_kps + (1 - alpha) * kps
            bbox = alpha * np.asarray(self.prev_bbox[:4], np.float32) + (1 - alpha) * bbox
            face.kps = kps
            face.bbox = bbox
        self.prev_kps = kps
        self.prev_bbox = bbox

    def _one_euro(self, face, kps: np.ndarray, bbox: np.ndarray) -> None:
        """Filtre One Euro (Casiez et al. 2012) sur les 5 repères et la boîte, en unités de taille du visage :
        la coupure monte avec la vitesse, donc le tremblement disparaît au repos sans traîner derrière un mouvement."""
        x = np.concatenate([kps.reshape(-1), bbox])
        if self.prev_kps is None or self.prev_bbox is None:
            self._dx = np.zeros_like(x)
            self.prev_kps, self.prev_bbox = kps, bbox
            return
        prev = np.concatenate([self.prev_kps.reshape(-1), np.asarray(self.prev_bbox[:4], np.float32)])
        size = max(float(np.sqrt(area(bbox))), 1.0)
        te = 1.0 / self.fps

        def alpha(cutoff: np.ndarray | float) -> np.ndarray | float:
            tau = 1.0 / (2 * np.pi * cutoff)
            return 1.0 / (1.0 + tau / te)

        dx = (x - prev) / te / size                       # vitesse en tailles de visage par seconde
        a_d = alpha(1.0)
        self._dx = a_d * dx + (1 - a_d) * (self._dx if self._dx is not None else dx)
        speed = np.abs(self._dx)
        # Vitesse commune à tous les points (le visage bouge d'un bloc) : pas de déformation entre repères.
        cutoff = self.min_cutoff + self.beta * float(np.mean(speed))
        a = alpha(cutoff)
        out = (a * x + (1 - a) * prev).astype(np.float32)
        kps_s, bbox_s = out[:-4].reshape(kps.shape), out[-4:]
        face.kps, face.bbox = kps_s, bbox_s
        self.prev_kps, self.prev_bbox = kps_s, bbox_s

    def update(self, faces: list, embed: Callable[[object], None], refine: Callable[[object], None] | None = None):
        """Renvoie le visage à swapper pour cette frame (ou None). `embed(face)` calcule l'embedding à la demande ;
        `refine(face)` remplace ses points clés par des repères plus précis, avant le lissage."""
        face = None
        if self.since_verify < self.verify_every:
            face = self._by_position(faces)
            if face is not None:
                self.since_verify += 1
        if face is None:
            for f in faces:
                embed(f)
            face = self._by_identity(faces)
            self.since_verify = 0
        if face is not None:
            self.missed = 0
            if refine is not None:
                refine(face)
            self.smooth(face)
            self.last_face = face
            return face
        self.missed += 1
        if self.last_face is not None and self.missed <= self.hold_swap:
            # Visage perdu quelques images (main devant, flou de mouvement) : on continue de remplacer à sa dernière
            # position. Sans ça, le visage d'origine réapparaît une image ou deux au milieu du remplacement : il « saute ».
            import copy
            return copy.copy(self.last_face)
        if self.missed > max(self.hold_frames, self.hold_swap):
            self.last_face = None
            self.prev_kps = None
            self.prev_bbox = None
            self.since_verify = self.verify_every
        return None
