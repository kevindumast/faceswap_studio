"""Swap d'un visage sur une frame avec inswapper_128, recollé par nos soins.

Le recollage d'insightface est remplacé par le nôtre :
- masque doux construit dans l'espace aligné 128 (érosion et flou réglables), recollé sur la seule zone du visage ;
- couleur du visage généré ramenée sur celle du visage d'origine (joues + arête du nez, à la même place quel que soit
  le visage grâce à l'alignement), écart lissé d'une image à l'autre : inswapper grise ou teinte parfois le visage
  (profils), ce qui faisait « sauter » la couleur et marquait le bord du visage collé.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .config import load_config, providers
from .faces import ModelsMissing
from .parsing import GLASSES, HAT, L_BROW, L_EYE, L_LIP, MOUTH, NOSE, R_BROW, R_EYE, SKIN, U_LIP

# Ce qui compte comme visage d'origine visible. HAT : de profil, BiSeNet range souvent le bas du visage en « chapeau ».
FACE_CLASSES = (SKIN, L_BROW, R_BROW, L_EYE, R_EYE, GLASSES, NOSE, MOUTH, U_LIP, L_LIP, HAT)

SIZE = 128
MAX_SHIFT = np.array([20.0, 12.0, 12.0], np.float32)   # écart de couleur corrigé au plus (L, a, b en LAB 8 bits)


@lru_cache(maxsize=1)
def swapper():
    from insightface.model_zoo import get_model

    cfg = load_config()
    path = cfg.path("models") / cfg.models.inswapper
    if not path.is_file():
        raise ModelsMissing(f"{path.name} absent. Lancez : python scripts/download_models.py")
    return get_model(str(path), providers=providers(cfg))


@lru_cache(maxsize=8)
def paste_mask(erode: float, blur: float, size: int = SIZE) -> np.ndarray:
    """Masque doux dans l'espace aligné : carré érodé (fraction du côté) puis flouté (sigma en fraction du côté)."""
    m = np.zeros((size, size), np.float32)
    e = int(round(erode * size))
    m[e:size - e, e:size - e] = 1.0
    if blur > 0:
        m = cv2.GaussianBlur(m, (0, 0), blur * size)
    return m


@lru_cache(maxsize=1)
def color_zone() -> np.ndarray:
    """Joues et arête du nez dans l'espace aligné (gabarit ArcFace 128 : yeux y≈52, nez y≈72, bouche y≈92)."""
    m = np.zeros((SIZE, SIZE), np.uint8)
    for center, axes in (((44, 78), (8, 8)), ((84, 78), (8, 8)), ((64, 62), (5, 8))):
        cv2.ellipse(m, center, axes, 0, 0, 360, 1, -1)
    return m.astype(bool)


class SwapState:
    """Ce qu'un visage suivi garde d'une image à l'autre : l'écart de couleur lissé entre visage généré et d'origine."""

    def __init__(self):
        self.shift: np.ndarray | None = None
        self.prev_fake: np.ndarray | None = None   # visage généré de l'image précédente (espace aligné), anti-scintillement
        self.prev_occ: np.ndarray | None = None    # masque d'occultation précédent (espace aligné), lissé dans le temps


def color_shift(fake: np.ndarray, original: np.ndarray, max_shift: np.ndarray = MAX_SHIFT) -> np.ndarray | None:
    """Écart LAB (médianes) qui ramène le visage généré sur la couleur du visage d'origine, borné."""
    zone = color_zone()
    lab_f = cv2.cvtColor(fake, cv2.COLOR_BGR2LAB).astype(np.float32)[zone]
    lab_o = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)[zone]
    usable = (lab_o[:, 0] > 25) & (lab_o[:, 0] < 245)    # ni noir (hors cadre) ni reflet
    if usable.sum() < zone.sum() * 0.5:
        return None
    shift = np.median(lab_o[usable], axis=0) - np.median(lab_f[usable], axis=0)
    return np.clip(shift, -max_shift, max_shift)


@lru_cache(maxsize=4)
def stats_zone(size: int) -> np.ndarray:
    """Peau du visage aligné pour les statistiques de couleur : ovale sans les yeux (verres, reflets) ni la bouche."""
    m = np.zeros((SIZE, SIZE), np.uint8)
    cv2.ellipse(m, (64, 72), (34, 46), 0, 0, 360, 1, -1)
    cv2.rectangle(m, (28, 40), (100, 60), 0, -1)        # yeux et lunettes
    cv2.ellipse(m, (64, 94), (18, 9), 0, 0, 360, 0, -1)  # bouche (dents, langue)
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)


def _skin_lab(img: np.ndarray) -> np.ndarray | None:
    """Pixels LAB de la peau d'un visage aligné (BiSeNet : peau et nez), hors barbe et zones d'ombre : on garde la
    partie claire (30e au 97e centile de luminosité), présente aussi bien sur un visage barbu que glabre."""
    from . import parsing

    small = cv2.resize(img, (OCCLUSION_SIZE, OCCLUSION_SIZE), interpolation=cv2.INTER_AREA)
    try:
        skin = parsing.mask(parsing.parse(small), (parsing.SKIN, parsing.NOSE)).astype(bool)
    except ModelsMissing:
        skin = stats_zone(OCCLUSION_SIZE)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)[skin]
    lab = lab[(lab[:, 0] > 12) & (lab[:, 0] < 245)]
    if len(lab) < 600:
        return None
    lo, hi = np.percentile(lab[:, 0], [30, 97])
    return lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]


def color_transfer_params(fake: np.ndarray, original: np.ndarray) -> np.ndarray | None:
    """Transfert LAB complet (Reinhard) : moyennes ET contrastes de la peau d'origine, sans plafond.

    Le décalage de médianes plafonné (color_shift) suffit entre peaux proches ; entre une peau claire et une peau très
    foncée, il laisse un visage plus clair que le cou, et une barbe générée gris-bleu. Ici chaque canal L, a, b du
    visage généré prend la moyenne et l'écart-type de la peau d'origine (écart-type borné : ×0,5 à ×2), mesurés sur
    la peau seule (segmentation), pas sur la bouche ouverte, les lunettes ni la barbe.
    Renvoie [moyenne générée, moyenne d'origine, gain] (3×3), lissable d'une image à l'autre."""
    lab_f, lab_o = _skin_lab(fake), _skin_lab(original)
    if lab_f is None or lab_o is None:
        return None
    gain = np.clip(lab_o.std(0) / np.maximum(lab_f.std(0), 1.0), 0.5, 2.0)
    return np.stack([lab_f.mean(0), lab_o.mean(0), gain])


def temporal_blend(fake: np.ndarray, state: SwapState, strength: float, sigma: float) -> np.ndarray:
    """Anti-scintillement : le visage est généré image par image, sans mémoire ; sa texture (barbe, reflets, détails
    inventés par la netteté) et sa luminosité changent un peu d'une image à l'autre, ce qui « saute » à l'œil.
    Dans l'espace aligné, l'image précédente est d'abord recalée sur la nouvelle (flot optique : la bouche qui s'ouvre,
    les yeux qui bougent), puis chaque pixel est mélangé avec elle, d'autant moins que l'écart restant est grand :
    les variations de texture sont lissées, un vrai changement (clignement, dents qui apparaissent) passe tel quel."""
    prev = state.prev_fake
    if prev is None or prev.shape != fake.shape:
        state.prev_fake = fake
        return fake
    n = fake.shape[0]
    small = 128 if n > 128 else n          # flot calculé en petit : rapide, et assez précis pour un visage aligné
    g0 = cv2.cvtColor(cv2.resize(prev, (small, small), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(cv2.resize(fake, (small, small), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g1, g0, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    flow = cv2.resize(flow, (n, n), interpolation=cv2.INTER_LINEAR) * (n / small)
    gx, gy = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
    warped = cv2.remap(prev, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cur = fake.astype(np.float32)
    old = warped.astype(np.float32)
    d = cv2.GaussianBlur(np.abs(cur - old).mean(axis=2), (0, 0), 2.0)
    w = (strength * np.exp(-(d / sigma) ** 2))[..., None]
    out = (cur * (1 - w) + old * w).clip(0, 255).astype(np.uint8)
    state.prev_fake = out
    return out

def _transfer_lab(img: np.ndarray, params: np.ndarray, weight: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    target = (lab - params[0]) * params[2] + params[1]
    lab += weight * (target - lab)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


@lru_cache(maxsize=4)
def face_zone(size: int = SIZE) -> np.ndarray:
    """Forme douce du visage dans l'espace aligné : la correction de couleur s'y limite. Appliquée à tout le carré,
    elle éclaircissait aussi le bout de décor qu'il contient (rectangle visible sur un fond uni)."""
    m = np.zeros((SIZE, SIZE), np.float32)
    cv2.ellipse(m, (64, 70), (40, 54), 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), 8)
    if size != SIZE:
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_LINEAR)
    return m[..., None]


def _shift_lab(img: np.ndarray, shift: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab += shift if weight is None else weight * shift
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def paste(frame: np.ndarray, fake: np.ndarray, M: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Recolle l'image alignée `fake` (carrée, M : image → espace aligné) dans une copie de frame, selon `mask` (0–1),
    sur le seul rectangle qu'elle couvre."""
    IM = cv2.invertAffineTransform(M)
    n = fake.shape[0]
    corners = np.array([[0, 0, 1], [n, 0, 1], [0, n, 1], [n, n, 1]], np.float64) @ IM.T
    h, w = frame.shape[:2]
    x0, y0 = (int(max(0, np.floor(v))) for v in corners.min(axis=0))
    x1, y1 = int(min(w, np.ceil(corners[:, 0].max()))), int(min(h, np.ceil(corners[:, 1].max())))
    out = frame.copy()
    if x1 <= x0 or y1 <= y0:
        return out
    IMr = IM.copy()
    IMr[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    face = cv2.warpAffine(fake, IMr, size, borderValue=0.0).astype(np.float32)
    alpha = cv2.warpAffine(mask, IMr, size, borderValue=0.0)[..., None]
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = (face * alpha + roi * (1 - alpha)).astype(np.uint8)
    return out


def swap_face(frame: np.ndarray, target_face, source_face, state: SwapState | None = None,
              restore: bool = False) -> np.ndarray:
    """Remplace target_face (détecté dans frame) par l'identité source. Renvoie une nouvelle frame.

    `restore` : option « netteté » (CodeFormer) sur le visage généré, avant recollage — voir src/restore.py.
    """
    return finish_face(frame, frame, generate_face(frame, target_face, source_face, restore), state)


class Generated:
    """Moitié « carte graphique » d'un remplacement (generate_face) : ne dépend que de l'image et du visage, pas des
    images précédentes. Le rendu la calcule pour l'image suivante pendant que finish_face recolle la précédente."""
    __slots__ = ("fake", "M", "base_M", "occlusion", "restore", "restored", "transfer")

    def __init__(self, fake, M, base_M, occlusion, restore, restored, transfer=None):
        self.fake, self.M, self.base_M, self.occlusion = fake, M, base_M, occlusion
        self.restore, self.restored = restore, restored
        self.transfer = transfer    # (paramètres,) du transfert de couleur, mesurés ici (segmentation : carte)


def gpu_free_finish(restore: bool) -> bool:
    """finish_face n'appelle pas la carte graphique : il peut tourner dans un autre fil que generate_face.
    DirectML plante (segfault) si deux fils lancent des calculs en même temps ; seule la netteté en mode couleur
    « median » (faite après le décalage de couleur, donc dans finish_face) l'empêche."""
    rcfg = load_config().render
    return not restore or _color_transfer_mode() or float(rcfg.get("swap_color_match", 1.0)) <= 0


def _color_transfer_mode() -> bool:
    rcfg = load_config().render
    return float(rcfg.get("swap_color_match", 1.0)) > 0 and rcfg.get("swap_color_mode", "median") == "transfer"


def _restore(fake: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from . import face_engine
    from . import restore as _restore_mod

    rcfg = load_config().render
    n = fake.shape[0]
    restored = _restore_mod.restore(fake, float(rcfg.get("restore_fidelity", 0.5)))
    blend = float(face_engine.settings()["restore_blend"])
    if blend < 1.0:   # part du visage restauré : moins de scintillement, ressemblance mieux gardée
        up = cv2.resize(fake, restored.shape[:2][::-1], interpolation=cv2.INTER_CUBIC)
        restored = cv2.addWeighted(restored, blend, up, 1.0 - blend, 0.0)
    return restored, M * (restored.shape[0] / n)   # collage depuis un visage plus grand (même cadrage)


def generate_face(frame: np.ndarray, target_face, source_face, restore: bool = False) -> Generated:
    """Génération, netteté et segmentation du visage d'origine : tout ce qui passe par la carte graphique.

    En mode couleur « median », le décalage de couleur se fait avant la netteté et dépend de l'image précédente :
    la netteté reste alors dans finish_face."""
    from . import face_engine

    rcfg = load_config().render
    fake, M = face_engine.generate(frame, target_face, source_face)   # côté 128 (inswapper) à 512 (pixel boost)
    n = fake.shape[0]
    base_M = M * (SIZE / n)             # espace aligné 128 (avant un éventuel agrandissement par la netteté)
    restored = False
    if restore and (_color_transfer_mode() or float(rcfg.get("swap_color_match", 1.0)) <= 0):
        fake, M = _restore(fake, M)
        restored = True
    occlusion = None
    if rcfg.get("occlusion_mask", True):
        size = fake.shape[0] if restored or not restore else None
        occlusion = occlusion_mask(frame, base_M, size or OCCLUSION_SIZE)
    transfer = None
    if _color_transfer_mode() and (restored or not restore):
        n = fake.shape[0]
        transfer = (color_transfer_params(fake, cv2.warpAffine(frame, M, (n, n), borderValue=0.0)),)
    return Generated(fake, M, base_M, occlusion, restore, restored, transfer)


def finish_face(frame: np.ndarray, original: np.ndarray, gen: Generated, state: SwapState | None = None) -> np.ndarray:
    """Couleur, anti-scintillement, masque et recollage (processeur) du visage préparé par generate_face.

    frame : image sur laquelle recoller (d'autres visages déjà remplacés) ; original : image d'origine, où la couleur
    de la peau est mesurée."""
    rcfg = load_config().render
    fake, M = gen.fake, gen.M
    n = fake.shape[0]
    strength = float(rcfg.get("swap_color_match", 1.0))
    transfer = rcfg.get("swap_color_mode", "median") == "transfer"
    if strength > 0 and not transfer:
        # Couleur mesurée dans l'espace aligné 128 (zones des joues et du nez définies à cette taille).
        measured = cv2.warpAffine(original, M * (SIZE / n), (SIZE, SIZE), borderValue=0.0)
        small = fake if n == SIZE else cv2.resize(fake, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        shift = color_shift(small, measured)
        if state is not None:
            if shift is None:
                shift = state.shift
            elif state.shift is not None:
                s = float(rcfg.get("swap_color_smoothing", 0.8))
                shift = s * state.shift + (1 - s) * shift
            state.shift = shift
        if shift is not None:
            fake = _shift_lab(fake, strength * shift, face_zone(n))
    if gen.restore and not gen.restored:
        fake, M = _restore(fake, M)
    if strength > 0 and transfer:
        # Après la netteté : les restaurateurs (GPEN, CodeFormer) ramènent la peau vers un teint « moyen » plus clair.
        # Mesuré à la taille finale (peau sans yeux ni bouche), lissé d'une image à l'autre.
        if gen.transfer is not None:
            params = gen.transfer[0]
        else:
            n = fake.shape[0]
            params = color_transfer_params(fake, cv2.warpAffine(original, M, (n, n), borderValue=0.0))
        if state is not None:
            if params is None:
                params = state.shift
            elif state.shift is not None and state.shift.shape == params.shape:
                s = float(rcfg.get("swap_color_smoothing", 0.8))
                params = s * state.shift + (1 - s) * params
            state.shift = params
        if params is not None:
            fake = _transfer_lab(fake, params, strength * face_zone(n))
    temporal = float(rcfg.get("swap_temporal", 0.0))
    if temporal > 0 and state is not None:
        fake = temporal_blend(fake, state, temporal, float(rcfg.get("swap_temporal_sigma", 18.0)))
    mask = paste_mask(float(rcfg.get("swap_mask_erode", 0.1)), float(rcfg.get("swap_mask_blur", 0.02)), fake.shape[0])
    occlusion = gen.occlusion
    if occlusion is not None and occlusion.shape[0] != fake.shape[0]:
        occlusion = cv2.resize(occlusion, (fake.shape[0],) * 2, interpolation=cv2.INTER_LINEAR)
    keep = float(rcfg.get("occlusion_smoothing", 0.0))
    if keep > 0 and state is not None:
        # Main devant le visage : la segmentation hésite d'une image à l'autre (un œil, le nez apparaissent puis
        # disparaissent), et quand elle ne trouve presque rien elle renvoie None (collage sans masque) : le visage
        # « saute ». Le masque est donc lissé dans l'espace aligné (il suit le visage) et revient progressivement à 1.
        prev = state.prev_occ
        if prev is not None and (occlusion is None or prev.shape == occlusion.shape):
            if occlusion is None:   # segmentation sans résultat (main qui couvre presque tout) : on garde le masque
                occlusion = 0.92 * prev + 0.08   # précédent, qui ne s'efface que lentement
            elif rcfg.get("occlusion_hold", False):
                # Une zone visible à l'image précédente le reste encore un peu (s'efface en quelques images) :
                # un œil masqué une ou deux images par erreur ne laisse plus réapparaître l'œil d'origine.
                occlusion = np.maximum(occlusion, keep * prev)
            else:
                occlusion = keep * prev + (1 - keep) * occlusion
            if occlusion is not None and float(occlusion.min()) > 0.98:
                occlusion = None
        state.prev_occ = occlusion
    if occlusion is not None:
        mask = mask * occlusion
    return paste(frame, fake, M, mask)


OCCLUSION_SIZE = 256   # résolution d'analyse du visage d'origine (BiSeNet), dans l'espace aligné


def occlusion_mask(frame: np.ndarray, M: np.ndarray, size: int) -> np.ndarray | None:
    """Où le visage d'origine est réellement visible (0–1, espace aligné de côté `size`).

    Main, verre, micro, mèche de cheveux devant le visage : BiSeNet ne les classe pas en « visage », on n'y recolle
    donc pas le visage généré (sinon un nez ou une bouche apparaissait par-dessus l'objet). None si la segmentation
    n'est pas installée (niveau 2) ou si elle ne trouve presque rien (profil extrême : mieux vaut le collage simple).
    """
    from . import face_engine, parsing

    try:
        parsing._session()
        has_parser = True
    except ModelsMissing:
        has_parser = False
    n = OCCLUSION_SIZE
    Mo = M * (n / SIZE)
    original = cv2.warpAffine(frame, Mo, (n, n), borderMode=cv2.BORDER_REPLICATE)
    # XSeg (profil « max ») : entraîné sur ce qui passe devant un visage, il détoure mains et objets plus finement.
    visible = face_engine.occluder_visible(original)
    if not has_parser and visible is None:
        return None
    if has_parser:
        face = parsing.mask(parsing.parse(original), FACE_CLASSES).astype(np.uint8)
        if face.mean() < 0.15:
            return None
        if visible is not None:
            face &= (visible > 0.5).astype(np.uint8)
    else:
        face = (visible > 0.5).astype(np.uint8)
        if face.mean() < 0.15:
            return None
    # Petites erreurs de segmentation bouchées, puis bord adouci pour un raccord invisible.
    face = cv2.morphologyEx(face, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    soft = cv2.GaussianBlur(face.astype(np.float32), (0, 0), n * 0.012)
    return cv2.resize(soft, (size, size), interpolation=cv2.INTER_LINEAR)
