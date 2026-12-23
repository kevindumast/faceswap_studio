"""Niveau 1 en deux temps : l'image suivante est préparée (carte graphique) pendant que la précédente est recollée
(processeur, autre fil). Même résultat, dans le même ordre, qu'en traitant les images une à une."""
import threading

import cv2
import numpy as np
import pytest

from src import pipeline
from tests.test_gpu_reset import FakeOrtError, _embed, _face, _person


class Stateful:
    """Garde une mémoire d'une image à l'autre (comme le lissage de couleur) et marque l'image : un désordre entre
    images, ou une image recollée deux fois, change la sortie."""
    samples = 0
    overlap = True

    def __init__(self, fail_at=None):
        self.n = 0
        self.prepared = 0
        self.fail_at = fail_at
        self.threads = set()

    def prepare_frame(self, frame, face):
        self.prepared += 1
        return float(frame.mean())

    def finish_frame(self, frame, original, prepared):
        self.threads.add(threading.get_ident())
        if self.fail_at is not None and self.n == self.fail_at:
            self.fail_at = None
            raise FakeOrtError()
        self.n += 1
        out = frame.copy()
        out[:8, :8] = (self.n * 7) % 256
        out[8:16, :8] = int(prepared) % 256
        return out


def _render(monkeypatch, tmp_path, overlap, name, strategy):
    monkeypatch.setattr(pipeline, "detect_boxes", lambda frame: [_face()])
    monkeypatch.setattr(pipeline, "embed", _embed)
    monkeypatch.setattr(pipeline, "make_strategy", lambda level, person, restore=False: strategy)
    monkeypatch.setattr(pipeline, "reset_sessions", lambda: None)
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    orig = pipeline._Finisher
    monkeypatch.setattr(pipeline, "_Finisher", lambda threaded, depth=2: orig(threaded and overlap, depth))
    out = tmp_path / f"{name}.mp4"
    stats = pipeline.swap_segment(pipeline.Path(_render.video), [pipeline.FaceMapping(_person())], "face", out)
    monkeypatch.setattr(pipeline, "_Finisher", orig)
    cap, frames = cv2.VideoCapture(str(out)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f.astype(np.int16))
    return stats, frames


@pytest.fixture(autouse=True)
def _video(sample_video):
    _render.video = str(sample_video)


def test_overlap_gives_same_frames(monkeypatch, tmp_path):
    seq = Stateful()
    s1, a = _render(monkeypatch, tmp_path, False, "seq", seq)
    par = Stateful()
    s2, b = _render(monkeypatch, tmp_path, True, "par", par)
    assert len(a) == len(b) == s1.frames == s2.frames
    assert max(int(np.abs(x - y).max()) for x, y in zip(a, b)) <= 2   # pertes d'encodage seulement
    assert seq.n == par.n == s2.frames - s2.reused
    assert threading.get_ident() not in par.threads    # recollage bien fait dans l'autre fil
    assert threading.get_ident() in seq.threads


def test_gpu_failure_in_finish_is_redone_in_order(monkeypatch, tmp_path):
    ref = Stateful()
    _, a = _render(monkeypatch, tmp_path, True, "ref", ref)
    failing = Stateful(fail_at=3)
    stats, b = _render(monkeypatch, tmp_path, True, "fail", failing)
    assert failing.n == ref.n
    assert max(int(np.abs(x - y).max()) for x, y in zip(a, b)) <= 2
    assert any("réinitialisée 1 fois" in w for w in stats.warnings)
