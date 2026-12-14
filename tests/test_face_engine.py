"""Moteur des niveaux 1 et 2 (profil « max ») : pixel boost, prétraitements, masques, repères — avec de petits
modèles ONNX factices (aucun téléchargement)."""
from types import SimpleNamespace

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from src import face_engine, models, swap
from src.config import load_config


def _save(model_graph, path):
    model = helper.make_model(model_graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def identity_swapper(path, size=256):
    """« Swap » qui renvoie la cible telle quelle (l'identité source est ignorée)."""
    target = helper.make_tensor_value_info("target", TensorProto.FLOAT, ["n", 3, size, size])
    source = helper.make_tensor_value_info("source", TensorProto.FLOAT, ["n", 512])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["n", 3, size, size])
    _save(helper.make_graph([helper.make_node("Identity", ["target"], ["output"])], "swap", [target, source], [out]), path)


def half_occluder(path):
    """XSeg factice : visage visible en haut, caché en bas (main devant la bouche)."""
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 256, 256, 3])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 256, 256, 1])
    pattern = np.zeros((1, 256, 256, 1), np.float32)
    pattern[:, :128] = 1.0
    const = helper.make_tensor("pattern", TensorProto.FLOAT, pattern.shape, pattern.ravel())
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])
    nodes = [helper.make_node("ReduceMean", ["input"], ["m"], axes=[1, 2, 3], keepdims=1),
             helper.make_node("Mul", ["m", "zero"], ["z"]),
             helper.make_node("Add", ["z", "pattern"], ["output"])]
    _save(helper.make_graph(nodes, "xseg", [inp], [out], initializer=[const, zero]), path)


@pytest.fixture
def engine(monkeypatch, tmp_path):
    cfg = load_config()
    monkeypatch.setitem(cfg["paths"], "models", str(tmp_path))

    def configure(**values):
        monkeypatch.setitem(cfg, "face_engine", values)
        face_engine.reset()
    yield configure
    face_engine.reset()


def _face_frame():
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (480, 640, 3)).astype(np.uint8)
    frame = cv2.GaussianBlur(frame, (0, 0), 3)
    kps = np.array([[290, 220], [350, 220], [320, 255], [295, 290], [345, 290]], np.float32)
    face = SimpleNamespace(kps=kps, bbox=np.array([250, 160, 390, 330], np.float32))
    return frame, face


def test_implode_explode_round_trip():
    crop = np.random.default_rng(0).integers(0, 255, (512, 512, 3)).astype(np.uint8)
    tiles = face_engine.implode(crop, 2)
    assert tiles.shape == (4, 256, 256, 3)
    assert np.array_equal(tiles[0], crop[::2, ::2])          # une sous-grille = un pixel sur deux
    assert np.array_equal(face_engine.explode(tiles, 2), crop)


def test_defaults_keep_the_portable_behaviour(engine):
    engine()
    s = face_engine.settings()
    assert (s["swapper"], s["pixel_boost"], s["occluder"], s["restorer"], s["landmarks"]) == \
        ("inswapper_128", 128, "none", "codeformer", "detector")
    assert face_engine.extra_models() == []
    assert models.group_files("engine") == []                  # rien à télécharger sur le portable


def test_pixel_boost_is_a_multiple_of_the_model_size(engine):
    engine(swapper="alphaface_256", pixel_boost=600)
    assert face_engine.settings()["pixel_boost"] == 512
    engine(swapper="alphaface_256", pixel_boost=128)
    assert face_engine.settings()["pixel_boost"] == 256
    engine(swapper="hyperswap_1b_256", occluder="xseg_1", landmarks="hrffa")
    assert face_engine.extra_models() == ["hyperswap_1b_256", "xseg_1", "hrffa"]
    with pytest.raises(ValueError):
        engine(swapper="inconnu")
        face_engine.settings()


@pytest.mark.parametrize("kind", ["hyperswap", "alphaface"])
def test_blob_round_trip(kind):
    tiles = np.random.default_rng(2).integers(0, 255, (4, 256, 256, 3)).astype(np.uint8)
    blob = face_engine.to_blob(tiles, kind)
    assert blob.shape == (4, 3, 256, 256)
    if kind == "hyperswap":
        assert blob.min() < 0                                   # entrée en [-1, 1]
    assert np.abs(face_engine.from_blob(blob, kind).astype(int) - tiles).max() <= 1


@pytest.mark.parametrize("swapper", ["hyperswap_1a_256", "alphaface_256"])
@pytest.mark.parametrize("boost", [256, 512])
def test_generate_returns_the_aligned_face_at_the_boost_size(engine, tmp_path, swapper, boost):
    identity_swapper(tmp_path / f"{swapper}.onnx")
    engine(swapper=swapper, pixel_boost=boost)
    frame, face = _face_frame()
    fake, M = face_engine.generate(frame, face, SimpleNamespace(normed_embedding=np.ones(512, np.float32)))
    assert fake.shape == (boost, boost, 3)
    aligned = cv2.warpAffine(frame, M, (boost, boost), borderMode=cv2.BORDER_REPLICATE)
    assert np.abs(fake.astype(int) - aligned.astype(int)).max() <= 1   # modèle identité : le visage d'origine


def test_swap_face_with_a_boosted_identity_model_leaves_the_frame_intact(engine, tmp_path):
    identity_swapper(tmp_path / "hyperswap_1b_256.onnx")
    engine(swapper="hyperswap_1b_256", pixel_boost=512)
    frame, face = _face_frame()
    out = swap.swap_face(frame, face, SimpleNamespace(normed_embedding=np.ones(512, np.float32)), swap.SwapState())
    assert out.shape == frame.shape
    assert np.abs(out.astype(int) - frame.astype(int)).mean() < 1.0


def test_xseg_occluder_hides_what_is_in_front_of_the_face(engine, tmp_path):
    half_occluder(tmp_path / "xseg_1.onnx")
    engine(occluder="xseg_1")
    visible = face_engine.occluder_visible(np.zeros((256, 256, 3), np.uint8))
    assert visible.shape == (256, 256)
    assert visible[:100].min() > 0.9 and visible[160:].max() < 0.1
    frame, face = _face_frame()
    M = face_engine.align_matrix(face.kps, swap.SIZE)
    mask = swap.occlusion_mask(frame, M, 128)                  # sans BiSeNet installé : XSeg seul
    assert mask is not None and mask[20, 64] > 0.9 and mask[120, 64] < 0.1


def test_refined_landmarks_replace_the_detector_points_only_when_plausible(engine, monkeypatch):
    engine(landmarks="hrffa")
    frame, face = _face_frame()
    pts = np.zeros((68, 2), np.float32)
    pts[36:42], pts[42:48], pts[30], pts[48], pts[54] = (292, 221), (348, 219), (321, 256), (296, 289), (344, 291)
    monkeypatch.setattr(face_engine, "landmarks_68", lambda f, b: pts)
    face_engine.refine_kps(frame, face)
    assert np.allclose(face.kps[0], (292, 221))
    _, far = _face_frame()
    monkeypatch.setattr(face_engine, "landmarks_68", lambda f, b: pts + 200)   # repères aberrants
    before = far.kps.copy()
    face_engine.refine_kps(frame, far)
    assert np.array_equal(far.kps, before)


def test_restorer_choice_picks_the_model_file(engine, tmp_path):
    from src import restore

    engine()
    assert restore.restore_path().name == load_config().models.restore      # CodeFormer d'origine
    engine(restorer="gpen_bfr_512")
    assert restore.restore_path() == tmp_path / "gpen_bfr_512.onnx"
    assert models.group_files("restore") == [tmp_path / "gpen_bfr_512.onnx"]


def test_identity_weight_is_neutral_at_one_half_and_moves_away_from_the_actor():
    rng = np.random.default_rng(3)
    source, actor = rng.normal(size=512).astype(np.float32), rng.normal(size=512).astype(np.float32)
    unit = source / np.linalg.norm(source)
    assert np.allclose(face_engine.balance_identity(source, actor, 0.5), unit)
    assert np.allclose(face_engine.balance_identity(source, None, 1.0), unit)
    actor_unit = actor / np.linalg.norm(actor)
    strong = face_engine.balance_identity(source, actor, 1.0).ravel()
    assert np.allclose(strong, 1.35 * unit - 0.35 * actor_unit, atol=1e-6)   # comme FaceFusion
    weak = face_engine.balance_identity(source, actor, 0.0).ravel()
    cos = lambda a, b: float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))   # noqa: E731
    assert cos(strong, actor) < cos(unit, actor) < cos(weak, actor)


def test_identity_weight_is_validated(engine):
    engine(identity_weight=1.5)
    with pytest.raises(ValueError, match="identity_weight"):
        face_engine.settings()


def recording_swapper(path, size=256):
    """« Swap » qui écrit la moyenne du vecteur source dans tout le visage : on lit ce que le modèle a reçu."""
    target = helper.make_tensor_value_info("target", TensorProto.FLOAT, ["n", 3, size, size])
    source = helper.make_tensor_value_info("source", TensorProto.FLOAT, ["n", 512])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["n", 3, size, size])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])
    nodes = [helper.make_node("ReduceMean", ["source"], ["m"], axes=[1], keepdims=1),
             helper.make_node("Unsqueeze", ["m", "ax"], ["m4"]),
             helper.make_node("Mul", ["target", "zero"], ["z"]),
             helper.make_node("Add", ["z", "m4"], ["output"])]
    axes = helper.make_tensor("ax", TensorProto.INT64, [2], [2, 3])
    _save(helper.make_graph(nodes, "swap", [target, source], [out], initializer=[zero, axes]), path)


def test_generate_uses_the_tracked_actor_identity_for_the_weight(engine, tmp_path):
    recording_swapper(tmp_path / "hyperswap_1a_256.onnx")
    frame, face = _face_frame()
    source = np.zeros(512, np.float32)
    source[:256] = 1.0                     # moyenne du vecteur unitaire : 1/(2·16) = 0,03125
    actor = np.zeros(512, np.float32)
    actor[256:] = 1.0                      # orthogonal, moyenne 0,03125 aussi
    face.target_identity = -actor          # suivi : acteur de moyenne négative
    read = {}
    for weight in (0.5, 1.0):
        engine(swapper="hyperswap_1a_256", pixel_boost=256, identity_weight=weight)
        fake, _ = face_engine.generate(frame, face, SimpleNamespace(normed_embedding=source))
        read[weight] = (fake.astype(np.float32).mean() / 255.0 - 0.5) / 0.5   # sortie hyperswap : [-1, 1]
    unit_mean = 1.0 / 32
    assert abs(read[0.5] - unit_mean) < 0.01
    assert abs(read[1.0] - (1.35 * unit_mean + 0.35 * unit_mean)) < 0.01   # 1,35·source − 0,35·(−acteur)
