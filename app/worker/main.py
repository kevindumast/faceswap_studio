"""Worker de rendu : process séparé qui dépile les jobs SQLite et appelle src.pipeline.

Lancement : python -m app.worker.main
Pour un GPU distant, il suffit de lancer ce même worker sur la machine GPU avec data/ partagé.

Plusieurs voies en parallèle (app/lanes.py) : un seul calcul sur la carte graphique de ce PC à la fois (la mémoire
est partagée, Wan est déjà à la limite), pendant que les rendus ZeroGPU et les assemblages avancent à côté.
"""
from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

from app import db
from app.lanes import LANES
from app.api.routes_faces import load_person_assets
from app.worker.zerogpu_client import RemoteCancelled, ZeroGPUClient, wait_until_ready
from src import character_local, media, review
from src.character_local import LocalCancelled, LocalWanClient
from src.character import Reference, choose_reference, face_ratio, measured_block_step, recompose
from src.config import accelerator, active_profile, load_config
from src.levels import CHARACTER, FACE, HEAD, make_strategy
from src.pipeline import (Cancelled, Checkpoint, FaceMapping, Paused, RenderError, RenderOptions, RenderStats, assemble, cut,
                          finish,
                          relative_targets, render_frames, reset_sessions)


def remote_payload(params: dict, mappings: list[FaceMapping], start: float, length: float) -> dict:
    """Ce qui part au Space : empreintes et teint des personnes (pas leurs photos), cibles en temps relatif à l'extrait."""
    people = {}
    local = relative_targets(mappings, start, length)
    items = []
    for m, fm in zip(params["mappings"], local):
        pid = m["person"]
        if pid not in people:
            people[pid] = {"embedding": fm.person.source.normed_embedding.astype(float).tolist(),
                           "tone": fm.person.tone.to_dict() if fm.person.tone is not None else None}
        items.append({"t": fm.target["t"], "box": fm.target["box"], "person": pid, "label": fm.label})
    return {"level": params.get("level") or FACE, "stabilize": bool(params["stabilize"]), "mappings": items, "people": people}


# Calcul sur la carte graphique de ce PC : une seule tâche à la fois, quelle que soit la voie qui la demande
# (la voie gpu le prend pour tout le rendu ; un rendu niveau 4 du Space le prend pour la retouche du visage).
GPU_LOCK = threading.RLock()


# Étapes annoncées par le Space du niveau 4 (desc de sa progression) → étapes affichées dans l'appli.
CHARACTER_STEPS = {"squelette": "pose", "silhouette": "mask", "génération": "generate"}


def remote_stages(progress, steps: dict[str, str] | None = None):
    """Relaie les étapes d'un appel au Space : file d'attente, attente d'un GPU, et (niveau 4) ses propres étapes."""

    def on_stage(stage: str, done: int, total: int, desc: str | None) -> None:
        if stage == "progress":
            if steps and desc in steps:
                progress(steps[desc], done, total)
        else:
            progress(stage, done, total)

    return on_stage


def wake_space(kind: str, job_id: str, progress) -> None:
    """Réveille le Space s'il dort et attend qu'il soit prêt ; étape « wake » : secondes écoulées / durée typique."""
    wait_until_ready(kind, on_wait=lambda elapsed, expected: progress("wake", int(elapsed), int(expected)),
                     should_cancel=lambda: db.job_status(job_id) == "cancelling")


def run_remote(job: dict, source: Path, opts: RenderOptions, mappings: list[FaceMapping], out: Path, progress) -> RenderStats:
    """Découpe et assemblage sur le PC, remplacement des visages sur le Space ZeroGPU."""
    stats = RenderStats()
    t0 = time.perf_counter()
    progress("cut", 0, 1)
    segment = cut(source, opts, out)
    silent = out / "cut_silent.mp4"          # le son ne part pas : il est remis à l'assemblage
    media.ffmpeg("-i", str(segment.path), "-an", "-c:v", "copy", str(silent))
    progress("cut", 1, 1)

    payload = remote_payload(job["params"], mappings, opts.start, opts.end - opts.start)
    try:
        wake_space("faces", job["id"], progress)
        client = ZeroGPUClient.from_settings()
        remote = client.swap(silent, payload, out / "swapped.mp4",
                             on_progress=lambda done, total: progress("swap", done, total),
                             should_cancel=lambda: db.job_status(job["id"]) == "cancelling",
                             on_stage=remote_stages(progress))
    except RemoteCancelled as exc:
        raise Cancelled() from exc
    silent.unlink(missing_ok=True)
    stats.frames, stats.swapped, stats.reused = remote.get("frames", 0), remote.get("swapped", 0), remote.get("reused", 0)
    stats.warnings = list(remote.get("warnings", []))
    gpu_seconds = float(remote.get("gpu_seconds", 0))
    today = time.strftime("%Y-%m-%d")
    db.set_meta(f"zerogpu_used:{today}", str(float(db.get_meta(f"zerogpu_used:{today}") or 0) + gpu_seconds))

    progress("assemble", 0, 1)
    assemble(source, segment, out / "swapped.mp4", opts, out / "result.mp4", out)
    progress("assemble", 1, 1)
    stats.seconds = time.perf_counter() - t0
    stats.sec_per_frame = stats.seconds / max(1, stats.frames)
    stats.sec_per_computed = gpu_seconds / max(1, stats.frames - stats.reused)   # temps GPU = ce qui coûte du quota
    return stats


def _reference_warning(name: str, framing: str) -> str | None:
    if framing == "portrait":
        return (f"{name} : pas de photo en pied, le corps et les habits ont été inventés. "
                "Ajoute une photo en pied dans la bibliothèque pour un meilleur résultat.")
    if framing == "half":
        return (f"{name} : photo à mi-corps seulement, le bas du corps (pantalon, chaussures) a été inventé. "
                "Une photo en pied, de la tête aux pieds, donne un meilleur résultat.")
    return None


def run_character(job: dict, source: Path, opts: RenderOptions, mappings: list[FaceMapping], out: Path,
                  progress) -> RenderStats:
    """Niveau 4 : découpe et assemblage sur le PC, personnes entières générées sur le Space « niveau 4 ».

    Wan-Animate remplace une personne par passage : avec deux personnes, le 2e passage part de la vidéo où la 1re est
    déjà remplacée (recollée en pleine résolution entre les deux). Chaque passage consomme son propre temps de GPU.
    Plusieurs personnes : masque qui suit la silhouette (grille) plutôt qu'un rectangle, pour ne pas abîmer la voisine.
    """
    params = job["params"]
    ccfg = load_config().levels.character
    rcfg = load_config().render
    stats = RenderStats()
    t0 = time.perf_counter()
    progress("cut", 0, 1)
    segment = cut(source, opts, out)
    current = out / "cut_silent.mp4"          # le son ne part pas : il est remis à l'assemblage
    media.ffmpeg("-i", str(segment.path), "-an", "-c:v", "copy", str(current))
    # Photo choisie à la main dans la bibliothèque, sinon la plus en pied.
    references = [Reference(m.person.reference, face_ratio(m.person.reference)) if m.person.reference
                  else choose_reference(m.person.photos) for m in mappings]
    for i, ref in enumerate(references):
        warning = _reference_warning(f"Personne {i + 1}" if len(mappings) > 1 else "Cette personne", ref.framing)
        if warning:
            stats.warnings.append(warning)
    progress("cut", 1, 1)

    count = len(mappings)
    grid = [1, 1] if count == 1 else list(ccfg.get("mask_grid_multi", [4, 8]))
    local = relative_targets(mappings, opts.start, opts.end - opts.start)
    head = params.get("level") == HEAD    # niveau 3 « tête par Wan » : seule la tête est générée, dans un carré
    lcfg = ccfg.get("local") or {}
    resolution = "720p" if head else params.get("resolution", "480p")
    steps = int(params.get("steps") or (lcfg.get("head_steps", 6) if head else ccfg.get("steps", 4)))
    # Moteur local (ComfyUI sur ce PC, profil « Pleine puissance ») si le rendu l'a demandé, sinon le Space.
    local_engine = character_local.settings() if params.get("engine") == "local" else None
    if params.get("engine") == "local" and not local_engine:
        raise RenderError("Le moteur local du niveau 4 n'est pas disponible sur ce PC (profil « Pleine puissance »).")
    gpu_seconds = 0.0
    for k, (mapping, reference) in enumerate(zip(local, references), start=1):
        # Étapes d'un passage : « generate@2/2 » = 2e personne sur 2 (rien d'ajouté s'il n'y en a qu'une).
        step = progress if count == 1 else (lambda stage, done, total, k=k: progress(f"{stage}@{k}/{count}", done, total))
        payload = {"t": mapping.target["t"], "box": mapping.target["box"], "resolution": resolution, "steps": steps,
                   "relight": bool(params.get("relight", False)), "seed": 42, "mask_grid": grid}
        if head:
            payload |= {"mode": "head", "size": int(lcfg.get("head_size", 512)), "unet": lcfg.get("head_unet")}
        elif lcfg.get("unet"):
            payload["unet"] = lcfg["unet"]
        generated, mask = out / f"generated_{k}.mp4", out / f"generated_mask_{k}.mp4"
        if local_engine:
            try:
                remote = LocalWanClient(local_engine).replace(
                    current, reference.path, payload, generated, mask,
                    should_cancel=lambda: db.job_status(job["id"]) == "cancelling", progress=step)
            except LocalCancelled as exc:
                raise Cancelled() from exc
        else:
            try:
                wake_space("character", job["id"], step)
                client = ZeroGPUClient.from_settings("character")
                remote = client.replace(current, reference.path, payload, generated, mask,
                                        should_cancel=lambda: db.job_status(job["id"]) == "cancelling",
                                        on_stage=remote_stages(step, CHARACTER_STEPS))
            except RemoteCancelled as exc:
                raise Cancelled() from exc
            today = time.strftime("%Y-%m-%d")
            used = float(remote.get("gpu_seconds", 0))
            db.set_meta(f"zerogpu_used:{today}", str(float(db.get_meta(f"zerogpu_used:{today}") or 0) + used))
        gpu_seconds += float(remote.get("gpu_seconds", 0))
        prefix = f"Personne {k} : " if count > 1 else ""
        stats.warnings += [prefix + w for w in remote.get("warnings", [])]

        # Recollage en pleine résolution : sortie finale, ou point de départ du passage suivant (qualité élevée).
        last = k == count
        target = out / "swapped.mp4" if last else out / f"pass_{k}.mp4"
        stats.frames = recompose(generated, mask, current, target, segment.fps_str,
                                 int(rcfg.crf) if last else 12, str(rcfg.preset), float(ccfg.get("feather", 0.015)))
        for f in (generated, mask, current):
            f.unlink(missing_ok=True)
        current = target

    if params.get("face_pass", not head):
        progress("face", 0, max(1, stats.frames))   # affiché pendant l'attente de la carte (autre rendu en cours)
        with GPU_LOCK:
            stats.warnings += face_pass(out / "swapped.mp4", local, out, progress, restore=True)
    progress("assemble", 0, 1)
    stats.swapped = stats.frames
    assemble(source, segment, out / "swapped.mp4", opts, out / "result.mp4", out)
    progress("assemble", 1, 1)
    stats.seconds = time.perf_counter() - t0
    stats.sec_per_frame = stats.seconds / max(1, stats.frames)
    stats.sec_per_computed = gpu_seconds / max(1, stats.frames)
    # Temps GPU réel d'une étape de bloc (par passage, préparation déduite) : recale l'estimation avant rendu.
    per_pass = gpu_seconds / count
    if local_engine:   # sur ce PC : secondes de calcul par seconde de vidéo (préparation comprise), pour 4 étapes
        db.set_meta(f"character_local_s_per_s:{'head' if head else resolution}",
                    str(per_pass / max(0.1, opts.end - opts.start) * 4 / max(1, steps)))
    else:
        db.set_meta(f"character_block_step_s:{resolution}",
                    str(measured_block_step(per_pass, max(0.1, opts.end - opts.start), steps)))
    return stats


def face_pass(video: Path, mappings: list[FaceMapping], out: Path, progress, restore: bool) -> list[str]:
    """Niveau 4, après la génération : le visage de chaque personne est remplacé par son vrai visage, sur ce PC et en
    pleine résolution (même technique qu'au niveau 1, « netteté » si le modèle est installé).

    Wan génère la personne entière à 360p ou 480p : la gestuelle et les habits suivent, mais le visage y fait quelques
    dizaines de pixels et ne ressemble pas assez. Ici, il est refait net, là où il se trouve dans la vidéo générée.
    Visage introuvable : la vidéo générée est gardée telle quelle (avec un avertissement), le rendu ne s'arrête pas.
    """
    from src import models
    from src.pipeline import RenderError, swap_segment

    if not models.is_ready("base"):
        return ["Visage non retouché : les modèles du niveau 1 ne sont pas installés (bouton « Installer »)."]
    restore = restore and models.is_ready("restore")
    faced = out / "swapped_face.mp4"
    try:
        stats = swap_segment(video, mappings, FACE, faced, stabilize=True, restore=restore,
                             progress=lambda stage, done, total: progress("face", done, total))
    except RenderError as exc:
        return [f"Visage non retouché ({exc})"]
    faced.replace(video)
    return [f"Retouche du visage : {w}" for w in stats.warnings]


def job_options(params: dict) -> RenderOptions:
    return RenderOptions(start=params["start"], end=params["end"], output=params["output"],
                         stabilize=params["stabilize"], ai_label=params["ai_label"], level=params.get("level") or FACE,
                         limit_fps=bool(params.get("limit_fps", False)), restore=bool(params.get("restore", False)))


def back_to_review(job_id: str, params: dict, **extra) -> None:
    """Fin d'une étape de la vérification (ou étape annulée) : le rendu attend de nouveau les choix de l'utilisateur."""
    params = {k: v for k, v in params.items() if k != "review_step"}
    db.update("jobs", job_id, status="review", stage="review", params=params, **extra)


def run_review_step(job: dict, step: str, source: Path, out: Path, progress) -> None:
    """Rendu arrêté avant l'assemblage : recalcul des images corrigées (fix), ou assemblage final (assemble)."""
    params = job["params"]
    opts = job_options(params)
    plan = review.FramePlan.load(out)
    if plan is None:
        raise RuntimeError("Journal du rendu introuvable : relance le rendu.")
    if step == "fix":
        people: dict = {}

        def make(m: int):
            pid = plan.mappings[m]["person"]
            if pid not in people:
                people[pid] = load_person_assets(job["face_set_id"], pid, opts.level)
            return make_strategy(opts.level, people[pid], opts.restore)

        t0 = time.perf_counter()
        try:
            review.recompute(out / "cut.mp4", out / "swapped.mp4", plan, make, progress)
        except Cancelled:
            back_to_review(job["id"], params)
            return
        stats = review.load_stats(out)
        stats.seconds += time.perf_counter() - t0
        review.save_stats(out, stats)
        back_to_review(job["id"], params, error=None)
        return

    t0 = time.perf_counter()
    try:
        segment = cut(source, opts, out, reuse=True)
        finish(source, segment, opts, out, out / "result.mp4", progress)
    except Cancelled:
        back_to_review(job["id"], params)
        return
    stats = review.load_stats(out)
    stats.seconds += time.perf_counter() - t0
    review.save_stats(out, stats)
    now = time.time()
    params = {k: v for k, v in params.items() if k != "review_step"}
    # « Temps total » affiché = calcul du rendu + corrections + assemblage (pas le temps passé à vérifier).
    _retry(db.update, "jobs", job["id"], status="done", params=params, started_at=now - stats.seconds, finished_at=now,
              sec_per_frame=stats.sec_per_frame, warnings=stats.warnings + review.warnings_of(plan),
              done=stats.frames, total=stats.frames)


def run_job(job: dict) -> None:
    job_id = job["id"]
    out = db.folder("jobs", job_id)
    out.mkdir(parents=True, exist_ok=True)
    video = db.get("videos", job["video_id"])
    if video is None:
        raise RuntimeError("La vidéo source a été supprimée.")
    params = job["params"]
    level = params.get("level") or FACE
    opts = job_options(params)
    last = [0.0]

    def progress(stage: str, done: int, total: int) -> None:
        now = time.time()
        if stage in ("swap", "fix", "face") and done not in (1, total) and now - last[0] < 0.5:
            return
        last[0] = now
        status = db.job_status(job_id)
        if status == "cancelling":
            raise Cancelled()
        if status == "pausing":
            raise Paused()
        db.update("jobs", job_id, stage=stage, done=done, total=total)
        db.set_meta("worker_heartbeat", str(now))

    if params.get("review_step"):
        run_review_step(job, params["review_step"], Path(video["source"]), out, progress)
        return

    set_id = job["face_set_id"]
    if params.get("mappings"):
        # Données préparées une seule fois par personne, même si elle remplace plusieurs visages.
        people = {p: load_person_assets(set_id, p, level) for p in {m["person"] for m in params["mappings"]}}
        mappings = [
            FaceMapping(people[m["person"]], target={"t": m["t"], "box": m["box"]},
                        label=f"Visage {i + 1} (personne {m['person']})", person_id=m["person"])
            for i, m in enumerate(params["mappings"])
        ]
    else:  # ancien format : toutes les photos → un seul visage
        mappings = [FaceMapping(load_person_assets(set_id, None, level), target=params.get("target"))]

    if level == CHARACTER or (level == HEAD and params.get("engine") == "local"):
        # Niveau 4 : uniquement sur le Space « niveau 4 » (la case GPU est obligatoire, vérifiée à la création).
        stats, engine = run_character(job, Path(video["source"]), opts, mappings, out, progress), "zerogpu"
    elif params.get("use_gpu"):
        # Case « Utiliser le GPU » cochée pour CE rendu : calcul sur le Space ZeroGPU, jamais de repli sur le CPU.
        stats, engine = run_remote(job, Path(video["source"]), opts, mappings, out, progress), "zerogpu"
    else:
        source = Path(video["source"])
        segment, stats = render_frames(source, mappings, opts, out, progress, preview=out / "preview.jpg")
        engine = accelerator()
        remember_speed(level, engine, stats, len(mappings))
        plan = review.FramePlan.load(out)
        if params.get("review") and plan is not None and review.needs_review(out):
            # Visages mal suivis : arrêt avant l'assemblage, l'utilisateur choisit quoi corriger.
            Checkpoint.load(out).clear()
            back_to_review(job_id, params, sec_per_frame=stats.sec_per_frame, warnings=stats.warnings,
                           done=stats.frames, total=stats.frames)
            return
        finish(source, segment, opts, out, out / "result.mp4", progress)
        if plan is None:
            (out / "swapped.mp4").unlink(missing_ok=True)   # sans journal, rien à revoir : inutile de le garder
        # swapped.mp4 et le journal restent (jusqu'au ménage automatique) : « Revoir les images » après coup.
        warnings = stats.warnings + (review.warnings_of(plan) if plan is not None else [])
        _retry(db.update, "jobs", job_id, status="done", finished_at=time.time(), sec_per_frame=stats.sec_per_frame,
                  warnings=warnings, done=stats.frames, total=stats.frames)
        return
    (out / "swapped.mp4").unlink(missing_ok=True)
    remember_speed(level, engine, stats, len(mappings))
    _retry(db.update, "jobs", job_id, status="done", finished_at=time.time(), sec_per_frame=stats.sec_per_frame,
              warnings=stats.warnings, done=stats.frames, total=stats.frames)


def remember_speed(level: str, engine: str, stats: RenderStats, faces: int) -> None:
    """Vitesse ramenée à un seul visage et mémorisée par (niveau, moteur), pour que les estimations restent justes
    (même formule que le frontend : chaque visage en plus ≈ +75 %)."""
    factor = 1 + 0.75 * max(0, faces - 1)
    # Par image réellement calculée : les copies sautées ne doivent pas rendre les estimations trop optimistes.
    db.set_meta(f"spf:{level}:{engine}", str(stats.sec_per_computed / factor))


def follow_profile() -> None:
    """Profil de matériel changé dans l'appli depuis le dernier rendu : config relue, modèles rechargés au bon endroit."""
    if active_profile() != load_config().get("active_profile"):
        load_config.cache_clear()
        reset_sessions()
        print(f"Profil de matériel : {load_config().get('active_profile')}", flush=True)


def main() -> None:
    db.init()
    print(f"Profil de matériel : {load_config().get('active_profile') or '(aucun)'}", flush=True)
    for j in db.all_rows("jobs", 500):
        if j["status"] in ("running", "cancelling", "pausing") and j["params"].get("review_step"):
            # Recalcul des corrections ou assemblage interrompu : les corrections restent marquées, à relancer.
            back_to_review(j["id"], j["params"], error="Interrompu (worker ou PC redémarré) : relance le recalcul "
                           "ou l'assemblage.")
        elif j["status"] in ("running", "cancelling", "pausing"):
            if j["params"].get("engine") == "local" and j["status"] == "running":
                # Niveau 4 sur ce PC (rendus de nuit) : remis dans la file, il reprend au dernier bloc de 77 images fini.
                db.update("jobs", j["id"], status="queued")
            elif j["params"].get("use_gpu") or j["status"] == "cancelling":
                db.update("jobs", j["id"], status="error", error="Interrompu (worker redémarré).", finished_at=time.time())
            else:  # rendu local : le point de reprise permet de continuer où il s'était arrêté
                db.update("jobs", j["id"], status="paused", error="Interrompu (worker ou PC redémarré) : clique sur Reprendre. "
                          "Le calcul repart du dernier point enregistré (au plus ~2 min perdues).")
    parallel = bool((load_config().get("queue") or {}).get("parallel", True))
    print(f"Worker prêt ({'voies ' + ', '.join(LANES) if parallel else 'une tâche à la fois'}), en attente de jobs…",
          flush=True)

    def beat() -> None:   # signe de vie même pendant les étapes longues et muettes (démarrage de ComfyUI, modèles)
        while True:
            try:
                db.set_meta("worker_heartbeat", str(time.time()))
            except Exception as exc:   # base occupée un instant : on réessaie, le signe de vie ne doit jamais s'arrêter
                print(f"Signe de vie non enregistré ({exc}), nouvel essai…", flush=True)
            time.sleep(3)

    threading.Thread(target=beat, daemon=True).start()
    if not parallel:
        lane_loop(None)
        return
    for lane in LANES[1:]:
        threading.Thread(target=lane_loop, args=(lane,), name=f"lane-{lane}", daemon=True).start()
    lane_loop(LANES[0])


def lane_loop(lane: str | None, stop: threading.Event | None = None) -> None:
    """Dépile les jobs d'une voie (None : toutes les voies, un job à la fois). Une erreur n'arrête jamais la boucle."""
    while not (stop and stop.is_set()):
        try:
            job = db.claim_next_job(lane)
        except Exception:   # base verrouillée un instant, etc. : on réessaie
            traceback.print_exc()
            job = None
        if job is None:
            time.sleep(1)
            continue
        tag = f"[{lane}] " if lane else ""
        print(f"{tag}→ job {job['id']} ({job['params']['start']:.1f}–{job['params']['end']:.1f} s)", flush=True)
        if lane in (None, "gpu"):
            with GPU_LOCK:
                follow_profile()
                process(job, tag)
        else:
            process(job, tag)


def _retry(fn, *args, **kwargs) -> None:
    """Écriture de fin de rendu : réessayée si la base est occupée un instant (un rendu fini ne doit pas rester « en cours »)."""
    for attempt in range(10):
        try:
            return fn(*args, **kwargs)
        except Exception:
            if attempt == 9:
                raise
            time.sleep(1 + attempt)


def process(job: dict, tag: str = "") -> None:
    try:
        run_job(job)
        print(f"{tag}✓ job {job['id']}", flush=True)
    except Cancelled:
        _retry(db.update, "jobs", job["id"], status="cancelled", finished_at=time.time())
        print(f"{tag}× job {job['id']} annulé", flush=True)
    except Paused:
        _retry(db.update, "jobs", job["id"], status="paused")
        print(f"{tag}‖ job {job['id']} en pause", flush=True)
    except Exception as exc:
        traceback.print_exc()
        if job["params"].get("review_step"):   # la vérification reste possible : seule cette étape a échoué
            _retry(back_to_review, job["id"], job["params"], error=str(exc)[:500])
        else:
            _retry(db.update, "jobs", job["id"], status="error", error=str(exc)[:500], finished_at=time.time())

if __name__ == "__main__":
    main()
