"""Niveau 4 en local : Wan2.2-Animate-14B dans ComfyUI sur ce PC (profil « Pleine puissance »), même contrat que le Space.

Lancé par le worker (src/character_local.py) avec le Python de l'installation Wan (levels.character.local.root), pas
celui de l'appli : PyTorch XPU, SAM2 et le prétraitement officiel n'y sont installés que là. Étapes, comme
space_character/app.py : squelette de LA personne choisie (targeting.py), visage, silhouette SAM2, fond sans elle,
puis génération par blocs de 77 images dans ComfyUI (déjà démarré), chaque bloc reprenant les 5 dernières images du
précédent. Écrit la vidéo générée + le masque de la zone régénérée (30 i/s), et affiche sa progression sur stdout :
« STAGE <étape> <fait> <total> », puis « RESULT <json> ».

Usage : python wan_local.py <root wan> <comfy url> <extrait> <photo> <payload json> <dossier de travail> <sortie> <masque>
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT, COMFY = Path(sys.argv[1]), sys.argv[2].rstrip("/")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "preprocess_xpu"))
sys.path.append(str(ROOT / "sam2"))
sys.path.insert(0, str(REPO / "space_character"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from human_visualization import draw_aapose_by_meta_new  # noqa: E402
from pose2d import Pose2d  # noqa: E402
from pose2d_utils import AAPoseMeta, load_pose_metas_from_kp2ds_seq  # noqa: E402
from process_pipepline import ProcessPipeline  # noqa: E402
from sam_utils import build_sam2_video_predictor  # noqa: E402
from targeting import pick_track  # noqa: E402
from utils import get_aug_mask, get_face_bboxes, get_frame_indices, get_mask_body_img, padding_resize, resize_by_area  # noqa: E402

FPS = 30
BLOCK = 77            # images par bloc de génération
OVERLAP = 5           # images reprises du bloc précédent (continue_motion)
RESOLUTIONS = {"480p": (832, 480), "720p": (1280, 720)}
STEP_S = {"480p": 90, "720p": 480, "head": 80}   # durée typique d'une étape de bloc sur Arc B390 (mesurée), pour la progression
CKPT = ROOT / "preprocess_ckpt" / "process_checkpoint"
FFMPEG = shutil.which("ffmpeg") or str(next((Path.home() / "AppData/Local/Microsoft/WinGet/Packages").glob("*FFmpeg*/**/bin/ffmpeg.exe")))
UNET = "Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors"
LORA = "wan2.1_i2v_lora_rank64_lightx2v_4step.safetensors"
POS = "视频中的人在做动作"
NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
       "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def stage(name: str, done: int, total: int) -> None:
    print(f"STAGE {name} {done} {total}", flush=True)


def read_frames(path: Path, resolution: str) -> list[np.ndarray]:
    cap, frames = cv2.VideoCapture(str(path)), []
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[..., ::-1].copy())
    w, h = RESOLUTIONS[resolution]
    idx = get_frame_indices(len(frames), fps, int(len(frames) / fps * FPS), FPS)
    return [resize_by_area(frames[i], w * h, divisor=16) for i in idx]


def write_rgb(path: Path, frames, crf: int = 14) -> None:
    h, w = frames[0].shape[:2]
    p = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                          "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("Encodage vidéo échoué")


def read_rgb(path: Path) -> list[np.ndarray]:
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f[..., ::-1].copy())


def read_rgb_range(path: Path, start: int, count: int) -> list[np.ndarray]:
    """Images [start, start + count) d'une vidéo, sans décoder le reste en mémoire."""
    cap, out = cv2.VideoCapture(str(path)), []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    while len(out) < count:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f[..., ::-1].copy())
    return out


def targeted_pose(frames, anchor: int, face_box):
    """Squelettes de LA personne choisie (même logique que le Space)."""
    pose2d = Pose2d(checkpoint=str(CKPT / "pose2d/vitpose_h_wholebody.onnx"),
                    detector_checkpoint=str(CKPT / "det/yolov10m.onnx"), device="xpu")
    images = pose2d.load_images(list(frames))
    h, w = images[0].shape[:2]
    candidates: list[np.ndarray] = []

    def record(bboxes, shape_raw):
        candidates[-1] = np.array([b[:5] for b in bboxes], dtype=float)
        return 0

    pose2d.detector.sorted_func = record
    n = len(images)
    for i, img in enumerate(images):
        candidates.append(np.zeros((0, 5)))
        x, shape = pose2d.detector.preprocess(img)
        pose2d.detector(x[None], shape[None])
        if i % 10 == 0:
            stage("pose", i // 2, n)
    track = pick_track(candidates, anchor, face_box)
    if all(b is None for b in track):
        raise RuntimeError("Aucune personne détectée dans ce passage.")
    kp2ds = []
    for i, (img, box) in enumerate(zip(images, track)):
        x, center, scale = pose2d.model.preprocess(img, box)
        kp2ds.append(pose2d.model(x[None], center[None], scale[None]))
        if i % 10 == 0:
            stage("pose", n // 2 + i // 2, n)
    seen = sum(1 for c in candidates if len(c))
    return load_pose_metas_from_kp2ds_seq(np.concatenate(kp2ds, 0), width=w, height=h), seen


# --- ComfyUI -------------------------------------------------------------------------------------------------------

def _get(path: str):
    with urllib.request.urlopen(COMFY + path, timeout=30) as r:
        return json.loads(r.read())


def _post(path: str, data: dict):
    req = urllib.request.Request(COMFY + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def block_graph(folder: str, w: int, h: int, steps: int, seed: int, offset: int, cont: str | None, prefix: str,
                b: int = 0) -> dict:
    def video(file):
        if file.startswith("src_"):   # vidéos d'entrée découpées par bloc (voir generate)
            file = file.replace(".mp4", f"_b{b}.mp4")
        return {"class_type": "LoadVideo", "inputs": {"file": f"{folder}/{file}"}}

    def frames(node):
        return {"class_type": "GetVideoComponents", "inputs": {"video": [node, 0]}}

    anim = {"positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0], "width": w, "height": h, "length": BLOCK,
            "batch_size": 1, "clip_vision_output": ["cve", 0], "reference_image": ["ref", 0], "face_video": ["face", 0],
            "pose_video": ["pose", 0], "background_video": ["bg", 0], "character_mask": ["mask", 0],
            "continue_motion_max_frames": OVERLAP, "video_frame_offset": offset}
    g = {
        "unet": ({"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": UNET}} if UNET.endswith(".gguf") else
                 {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}}),
        "lora": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["unet", 0], "lora_name": LORA, "strength_model": 1.0}},
        "shift": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["lora", 0], "shift": 5.0}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": POS}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": NEG}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "cvl": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "ref": {"class_type": "LoadImage", "inputs": {"image": f"{folder}/src_ref.png"}},
        "cve": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["cvl", 0], "image": ["ref", 0], "crop": "none"}},
        "vpose": video("src_pose.mp4"), "pose": frames("vpose"),
        "vface": video("src_face.mp4"), "face": frames("vface"),
        "vbg": video("src_bg.mp4"), "bg": frames("vbg"),
        "vmask": video("src_mask.mp4"), "maskimg": frames("vmask"),
        "mask": {"class_type": "ImageToMask", "inputs": {"image": ["maskimg", 0], "channel": "red"}},
        "anim": {"class_type": "WanAnimateToVideo", "inputs": anim},
        "ks": {"class_type": "KSampler", "inputs": {"model": ["shift", 0], "seed": seed, "steps": steps, "cfg": 1.0,
                                                   "sampler_name": "euler", "scheduler": "simple", "positive": ["anim", 0],
                                                   "negative": ["anim", 1], "latent_image": ["anim", 2], "denoise": 1.0}},
        "trim": {"class_type": "TrimVideoLatent", "inputs": {"samples": ["ks", 0], "trim_amount": ["anim", 3]}},
        "dec": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["trim", 0], "vae": ["vae", 0],
                                                       "tile_size": 512, "overlap": 64, "temporal_size": 32, "temporal_overlap": 8}},
        "mk": {"class_type": "CreateVideo", "inputs": {"images": ["dec", 0], "fps": float(FPS)}},
        "save": {"class_type": "SaveVideo", "inputs": {"video": ["mk", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"}},
    }
    if cont:
        g["vcont"], g["cont"] = video(cont), frames("vcont")
        anim["continue_motion"] = ["cont", 0]
    return g


def run_block(graph: dict, on_step, timeout: float) -> Path:
    """Un bloc dans ComfyUI. `timeout` : au-delà, ComfyUI est considéré comme bloqué (son thread de calcul peut mourir
    d'un manque de mémoire en laissant le bloc « en cours » pour toujours) ; la relance redémarre ComfyUI."""
    pid = _post("/prompt", {"prompt": graph})["prompt_id"]
    idle = 0
    deadline = time.time() + timeout
    while True:
        time.sleep(2)
        hist = _get(f"/history/{pid}").get(pid)
        if hist:
            status = hist.get("status", {})
            if status.get("status_str") == "error":
                err = next((m[1] for m in status.get("messages", []) if m[0] == "execution_error"), {})
                raise RuntimeError(f"ComfyUI : {err.get('exception_message', 'erreur inconnue').strip()}")
            if status.get("completed"):
                # Les vidéos chargées (LoadVideo) figurent aussi dans les sorties : seule celle écrite compte.
                files = [f for out in hist.get("outputs", {}).values() for f in out.get("images", []) + out.get("videos", [])
                         if f.get("type") == "output"]
                if not files:
                    raise RuntimeError("ComfyUI n'a pas écrit de vidéo")
                f = files[0]
                return ROOT / "ComfyUI" / "output" / f.get("subfolder", "") / f["filename"]
        queue = _get("/queue")
        running = queue.get("queue_running", []) or queue.get("queue_pending", [])
        # Thread de calcul de ComfyUI mort (mémoire épuisée) : plus rien en cours, et pas de résultat → on abandonne.
        idle = 0 if running else idle + 1
        if idle > 30 or time.time() > deadline:
            raise RuntimeError("ComfyUI ne calcule plus (mémoire épuisée ?)")
        on_step(bool(running))


def main() -> None:
    clip, ref, payload, work = Path(sys.argv[3]), Path(sys.argv[4]), json.loads(sys.argv[5]), Path(sys.argv[6])
    out_video, out_mask = Path(sys.argv[7]), Path(sys.argv[8])
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    resolution = payload.get("resolution", "480p")
    if resolution not in RESOLUTIONS:
        raise RuntimeError(f"Résolution inconnue : {resolution}")
    steps, seed = int(payload.get("steps", 4)), int(payload.get("seed", 42))
    global UNET
    UNET = payload.get("unet") or UNET   # GGUF Q8 : même qualité que fp8, mais tient dans la mémoire (pas de pagination)
    w_len, h_len = (int(v) for v in (payload.get("mask_grid") or [1, 1]))

    frames = read_frames(clip, resolution)
    h, w = frames[0].shape[:2]
    head = payload.get("mode") == "head"
    prep = work / "prep.json"
    if prep.is_file():      # reprise après un plantage : prétraitement déjà fait, on passe aux blocs
        info = json.loads(prep.read_text())
        mask_frames = read_rgb(work / "src_mask.mp4")
    else:
        info = preprocess_head(frames, payload, work, ref) if head else \
            {"seen": preprocess(frames, payload, work, ref, w_len, h_len)}
        prep.write_text(json.dumps(info))
        mask_frames = read_rgb(work / "src_mask.mp4")
    if head:   # génération dans le carré de la tête, puis recollée dans l'image entière (masque adouci)
        size = int(info["size"])
        generated = generate(len(frames), work, size, size, steps, seed, "head")
        full, full_masks = paste_square(frames, generated, mask_frames, info)
        write_rgb(out_video, full)
        write_rgb(out_mask, full_masks)
    else:
        generated = generate(len(frames), work, w, h, steps, seed, resolution)
        write_rgb(out_video, generated)
        write_rgb(out_mask, mask_frames[:len(generated)])
    n = len(frames)
    seen = info["seen"]
    warnings = []
    if seen < 0.8 * n:
        warnings.append(f"Personne non détectée sur {n - seen}/{n} images : sa dernière position connue a été gardée.")
    print("RESULT " + json.dumps({"frames": len(generated), "width": w, "height": h, "steps": steps, "mode": "head" if head
                                  else "character", "resolution": resolution, "warnings": warnings,
                                  "gpu_seconds": round(time.time() - t0, 1)}), flush=True)


def head_box(meta, w: int, h: int, up: float = 1.1, side: float = 0.8, down: float = 0.5) -> np.ndarray:
    """Rectangle de la tête : visage élargi (front et cheveux au-dessus, oreilles et dreads sur les côtés, cou)."""
    f = np.asarray(meta["keypoints_face"])[1:, :2] * (w, h)
    x0, y0 = f.min(0)
    x1, y1 = f.max(0)
    fw, fh = x1 - x0, y1 - y0
    return np.array([x0 - side * fw, y0 - up * fh, x1 + side * fw, y1 + down * fh])


def preprocess_head(frames, payload, work: Path, ref: Path) -> dict:
    """Niveau 3 « tête par Wan » : carré fixe autour de la tête choisie sur tout l'extrait (pas de recadrage qui bouge),
    ramené à `size` px ; dedans, squelette, visage, fond sans la tête et masque de la tête, image par image.
    La photo de la personne est donnée en entier (en pied si possible) : Wan y prend mieux la ressemblance."""
    h, w = frames[0].shape[:2]
    size = int(payload.get("size", 512))
    anchor = min(len(frames) - 1, round(float(payload["t"]) * FPS))
    x1, y1, x2, y2 = payload["box"]
    metas, seen = targeted_pose(frames, anchor, (x1 * w, y1 * h, x2 * w, y2 * h))
    boxes = np.array([head_box(m, w, h) for m in metas])
    bx0, by0 = np.percentile(boxes[:, :2], 2, axis=0)      # quelques images aberrantes n'agrandissent pas le carré
    bx1, by1 = np.percentile(boxes[:, 2:], 98, axis=0)
    side = int(min(max(bx1 - bx0, by1 - by0) * 1.25, w, h))
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2 + 0.1 * side
    x = int(np.clip(cx - side / 2, 0, w - side))
    y = int(np.clip(cy - side / 2, 0, h - side))
    k = size / side
    crops = [cv2.resize(f[y:y + side, x:x + side], (size, size), interpolation=cv2.INTER_AREA) for f in frames]

    stage("pose", 0, 1)
    pose2d = Pose2d(checkpoint=str(CKPT / "pose2d/vitpose_h_wholebody.onnx"),
                    detector_checkpoint=str(CKPT / "det/yolov10m.onnx"), device="xpu")
    cmetas = pose2d(crops)
    del pose2d
    faces, last = [], None
    for c, m in zip(crops, cmetas):
        fx1, fx2, fy1, fy2 = get_face_bboxes(np.asarray(m["keypoints_face"])[:, :2], scale=1.3, image_shape=(size, size))
        crop = c[fy1:fy2, fx1:fx2]
        last = cv2.resize(crop, (512, 512)) if crop.size else (last if last is not None else np.zeros((512, 512, 3), np.uint8))
        faces.append(last)
    refer = cv2.imread(str(ref))
    if refer is None:
        raise RuntimeError("Photo de la personne illisible.")
    cv2.imwrite(str(work / "src_ref.png"), padding_resize(refer, size, size))
    blank = np.zeros((size, size, 3), np.uint8)
    poses = [draw_aapose_by_meta_new(blank.copy(), AAPoseMeta.from_humanapi_meta(m)) for m in cmetas]
    masks, bgs = [], []
    for c, b in zip(crops, boxes):
        m = np.zeros((size, size), np.uint8)
        mx0, my0, mx1, my1 = ((b - [x, y, x, y]) * k).astype(int)
        m[max(0, my0):max(0, my1), max(0, mx0):max(0, mx1)] = 1
        masks.append(np.repeat((m * 255)[:, :, None], 3, axis=2))
        bgs.append(c * (1 - m[:, :, None]))
    for name, seq in (("src_face", faces), ("src_pose", poses), ("src_bg", bgs), ("src_mask", masks)):
        write_rgb(work / f"{name}.mp4", seq)
    stage("pose", 1, 1)
    return {"seen": seen, "x": x, "y": y, "side": side, "size": size}


def paste_square(frames, generated, masks, info):
    """Carré généré recollé dans l'image entière ; renvoie les images et le masque de la zone refaite (image entière)."""
    x, y, s = info["x"], info["y"], info["side"]
    h, w = frames[0].shape[:2]
    out, out_masks = [], []
    for f, g, m in zip(frames, generated, masks):
        g = cv2.resize(g, (s, s), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        m = cv2.resize(m[:, :, 0], (s, s)).astype(np.float32) / 255
        m = cv2.GaussianBlur(cv2.dilate(m, np.ones((9, 9), np.uint8)), (0, 0), s / 60)[:, :, None]
        f = f.astype(np.float32)
        f[y:y + s, x:x + s] = g * m + f[y:y + s, x:x + s] * (1 - m)
        out.append(f.clip(0, 255).astype(np.uint8))
        full = np.zeros((h, w), np.uint8)
        full[y:y + s, x:x + s] = (m[:, :, 0] > 0.05).astype(np.uint8) * 255
        out_masks.append(np.repeat(full[:, :, None], 3, axis=2))
    return out, out_masks


def preprocess(frames, payload, work: Path, ref: Path, w_len: int, h_len: int):
    h, w = frames[0].shape[:2]
    anchor = min(len(frames) - 1, round(float(payload["t"]) * FPS))
    x1, y1, x2, y2 = payload["box"]
    metas, seen = targeted_pose(frames, anchor, (x1 * w, y1 * h, x2 * w, y2 * h))
    faces, last = [], None
    for idx, meta in enumerate(metas):
        fx1, fx2, fy1, fy2 = get_face_bboxes(meta["keypoints_face"][:, :2], scale=1.3, image_shape=(h, w))
        crop = frames[idx][fy1:fy2, fx1:fx2]
        last = cv2.resize(crop, (512, 512)) if crop.size else (last if last is not None else np.zeros((512, 512, 3), np.uint8))
        faces.append(last)
    refer = cv2.imread(str(ref))
    if refer is None:
        raise RuntimeError("Photo de la personne illisible.")
    cv2.imwrite(str(work / "src_ref.png"), padding_resize(refer, h, w))
    blank = np.zeros((h, w, 3), np.uint8)
    poses = [draw_aapose_by_meta_new(blank.copy(), AAPoseMeta.from_humanapi_meta(m)) for m in metas]

    stage("mask", 0, 1)
    masker = ProcessPipeline.__new__(ProcessPipeline)
    masker.predictor = build_sam2_video_predictor("sam2_hiera_l.yaml", str(CKPT / "sam2/sam2_hiera_large.pt"), device="xpu")
    masker.predictor.fill_hole_area = 0
    masks = masker.get_mask(frames, 400, metas)
    del masker
    torch.xpu.empty_cache()
    bgs, augs = [], []
    aug = np.zeros((h, w), np.uint8)
    for frame, mask in zip(frames, masks):
        _, body = get_mask_body_img(frame, mask, iterations=3, k=7)
        if body.any():
            try:
                aug = get_aug_mask(body.copy(), w_len=w_len, h_len=h_len)
            except ValueError:
                aug = get_aug_mask(body, w_len=1, h_len=1)
        bgs.append(frame * (1 - aug[:, :, None]))
        augs.append(aug)
    mask_frames = [np.repeat((m * 255)[:, :, None], 3, axis=2) for m in augs]
    for name, seq in (("src_face", faces), ("src_pose", poses), ("src_bg", bgs), ("src_mask", mask_frames)):
        write_rgb(work / f"{name}.mp4", seq)
    stage("mask", 1, 1)
    return seen


def generate(n: int, work: Path, w, h, steps, seed, kind: str) -> list[np.ndarray]:
    """Génération par blocs (dossier d'entrée de ComfyUI : il ne lit que là). Chaque bloc fini est gardé dans le
    dossier de travail : après un plantage de la carte, la relance reprend au bloc suivant."""
    folder = f"faceswap_{work.name}"
    inp = ROOT / "ComfyUI" / "input" / folder
    shutil.rmtree(inp, ignore_errors=True)
    inp.mkdir(parents=True)
    shutil.copy(work / "src_ref.png", inp / "src_ref.png")
    step_s = STEP_S[kind]
    blocks = 1 + max(0, math.ceil((n - BLOCK) / (BLOCK - OVERLAP)))
    total = blocks * steps
    generated: list[np.ndarray] = []
    for b in range(blocks):
        done_block = work / f"block_{b}.mp4"
        if done_block.is_file():
            new = read_rgb(done_block)
            generated += new[OVERLAP:] if b else new
            continue
        cont = None
        if generated:
            # Raccord avec le bloc précédent : ses dernières images, mais hors de la zone refaite on remet l'image
            # d'origine. Sinon les petits défauts du décor généré (points de couleur) sont repris et amplifiés à chaque
            # bloc, jusqu'à couvrir le fond au bout d'une dizaine de blocs.
            first = len(generated) - OVERLAP
            bgs = read_rgb_range(work / "src_bg.mp4", first, OVERLAP)
            ms = read_rgb_range(work / "src_mask.mp4", first, OVERLAP)
            cont_frames = [np.where(m > 127, g, bg) for g, bg, m in zip(generated[-OVERLAP:], bgs, ms)]
            write_rgb(inp / f"cont_{b}.mp4", cont_frames, crf=10)
            cont = f"cont_{b}.mp4"
        started = time.time()

        def on_step(running: bool, b=b, started=started) -> None:   # ComfyUI ne donne pas l'étape : estimée au temps passé
            done = int((time.time() - started) / step_s)
            stage("generate", min(total - 1, b * steps + min(steps - 1, done)), total)

        # ComfyUI charge les vidéos d'entrée en entier, en mémoire, avant de n'en garder que le bloc : sur 30 s, cela
        # épuisait la mémoire. Chaque bloc reçoit donc seulement ses images (le décalage dans la vidéo devient 0).
        start = max(0, len(generated) - (OVERLAP if cont else 0))
        for name in ("src_face", "src_pose", "src_bg", "src_mask"):
            write_rgb(inp / f"{name}_b{b}.mp4", read_rgb_range(work / f"{name}.mp4", start, BLOCK), crf=10)
        stage("generate", b * steps, total)
        path = run_block(block_graph(folder, w, h, steps, seed, OVERLAP if cont else 0, cont, f"faceswap/{work.name}_b{b}", b),
                         on_step,
                         timeout=steps * step_s * 3 + 900)
        shutil.move(str(path), done_block)
        new = read_rgb(done_block)
        generated += new[OVERLAP:] if cont else new
        cv2.imwrite(str(work.parent / "preview.jpg"), generated[-1][..., ::-1])   # aperçu : dernière image générée
    stage("generate", total, total)
    shutil.rmtree(inp, ignore_errors=True)
    return generated[:n]


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # message lisible pour l'appli
        print(f"ERROR {exc}", flush=True)
        raise
