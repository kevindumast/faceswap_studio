import { useQuery } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import { BookUser, Clapperboard, Keyboard, Loader2, PanelLeft, X } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { api, type Job, type Level, type Mapping, type ProjectState, type Status, type Video } from "./lib/api";
import { EMPTY_STATE, useProjects } from "./lib/projects";
import { Stepper } from "./components/Stepper";
import { QueueDrawer, QueuePill } from "./components/QueueDrawer";
import { ProjectRail } from "./components/ProjectRail";
import { RenderWatcher } from "./components/RenderWatcher";
import { ShortcutsHelp, useShortcuts } from "./components/Shortcuts";
import { LibraryDrawer } from "./components/LibraryDrawer";
import { EngineSettings } from "./components/EngineSettings";
import { chrono, useElapsed, useSpaceState } from "./components/SpaceStatus";
import { Button, cx } from "./components/ui";
import { VideoStep } from "./steps/VideoStep";

// Étapes suivantes chargées à la demande : la première page s'affiche sans attendre leur code.
const SegmentStep = lazy(() => import("./steps/SegmentStep").then((m) => ({ default: m.SegmentStep })));
const FacesStep = lazy(() => import("./steps/FacesStep").then((m) => ({ default: m.FacesStep })));
const MontageStudio = lazy(() => import("./components/MontageStudio").then((m) => ({ default: m.MontageStudio })));
const RenderStep = lazy(() => import("./steps/RenderStep").then((m) => ({ default: m.RenderStep })));

// Nom donné d'office à un projet : remplacé par le titre de la vidéo dès qu'elle est prête.
const DEFAULT_NAME = /^(Projet du |Ma création$|Nouveau projet$)|\(autre vidéo\)$/;

export default function App() {
  const pr = useProjects();
  const s = pr.state;
  const patch = pr.patch;
  const [queueOpen, setQueueOpen] = useState(false);
  const [railOpen, setRailOpen] = useState(false);
  const [montageOpen, setMontageOpen] = useState(false);
  // Chargé à la première ouverture, puis gardé : la sélection en cours survit à la fermeture du panneau.
  const [montageLoaded, setMontageLoaded] = useState(false);
  useEffect(() => {
    if (montageOpen) setMontageLoaded(true);
  }, [montageOpen]);
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [engineOpen, setEngineOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  useEffect(() => {
    const open = () => setEngineOpen(true);
    window.addEventListener("open-engine-settings", open);
    return () => window.removeEventListener("open-engine-settings", open);
  }, []);

  const status = useQuery({ queryKey: ["status"], queryFn: api.status, refetchInterval: 5000 });
  const video = useQuery({
    queryKey: ["video", s.videoId],
    queryFn: () => api.video(s.videoId!),
    enabled: !!s.videoId,
    retry: false,
  });

  // Vidéo supprimée depuis l'accueil : le projet revient à l'étape 1.
  useEffect(() => {
    if (video.error) patch(EMPTY_STATE);
  }, [video.error, patch]);

  const min = status.data?.segment.min_s ?? 0.5;
  // Niveau mémorisé mais plus proposé (ex. session d'une autre version) : retour au niveau 1.
  const level: Level = status.data && !status.data.levels[s.level]?.available ? "face" : s.level;
  const ready = video.data?.status === "ready" ? video.data : null;
  const active = pr.active;

  // Nouvelle vidéo = nouvelle création : aucune personne reprise de la précédente (la bibliothèque, elle, reste),
  // sauf projet créé « mêmes personnes, autre vidéo ».
  const onVideoReady = useCallback(
    (v: Video) => {
      const d = v.info?.duration ?? 0;
      const keep = !!s.keepPeople && !!s.faceSetId;
      patch({
        videoId: v.id,
        selection: { start: 0, end: Math.min(10, Math.max(min, d)) },
        faceSetId: keep ? s.faceSetId : null,
        consent: keep ? s.consent : false,
        mappings: [],
        jobId: null,
        keepPeople: false,
        step: 1,
      });
      if (active && DEFAULT_NAME.test(active.name) && v.title) api.updateProject(active.id, { name: v.title.slice(0, 120) }).catch(() => undefined);
    },
    [patch, min, s.keepPeople, s.faceSetId, s.consent, active],
  );

  // Référence stable : FacesStep réconcilie les associations dans un effet qui dépend de ce callback.
  const onMappings = useCallback((m: Mapping[]) => patch({ mappings: m }), [patch]);

  /** Rendu ouvert depuis la file ou l'historique : dans son projet (ou un nouveau projet pour les anciens rendus). */
  const openJob = (j: Job) => {
    const st: Partial<ProjectState> = {
      videoId: j.video_id,
      faceSetId: j.face_set_id,
      selection: { start: j.params.start, end: j.params.end },
      mappings: j.params.mappings ?? [],
      level: j.params.level ?? "face",
      jobId: j.id,
      consent: true,
      step: 3,
    };
    if (j.project_id && pr.projects.some((p) => p.id === j.project_id)) pr.open(j.project_id, st);
    else pr.create({ name: j.video_title ?? undefined, state: { ...EMPTY_STATE, ...st } });
    setQueueOpen(false);
  };

  const reachable = (i: number) => i === 0 || (!!ready && (i < 3 || (!!s.faceSetId && s.consent && s.mappings.some((m) => m.person))));
  const step = reachable(s.step) ? s.step : 0;
  const overlay = queueOpen || railOpen || montageOpen || libraryOpen || engineOpen || helpOpen;
  const shortcuts = useMemo(
    () => ({
      queue: () => setQueueOpen(true),
      newProject: () => void pr.create(),
      nextVideo: () => pr.activeId && void pr.duplicate(pr.activeId, "new_video"),
      people: () => setLibraryOpen(true),
      montage: () => setMontageOpen(true),
      prevProject: () => cycle(-1),
      nextProject: () => cycle(1),
      step: (i: number) => reachable(i) && patch({ step: i }),
      help: () => setHelpOpen(true),
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [pr.projects, pr.activeId, ready, s.faceSetId, s.consent, s.mappings],
  );
  function cycle(dir: number) {
    const list = pr.projects;
    const i = list.findIndex((p) => p.id === pr.activeId);
    if (list.length > 1) pr.open(list[(i + dir + list.length) % list.length].id);
  }
  useShortcuts(shortcuts, !overlay && !!pr.activeId);

  const rail = (
    <ProjectRail
      projects={pr.projects}
      activeId={pr.activeId}
      onOpen={(id) => {
        pr.open(id);
        setRailOpen(false);
      }}
      onCreate={() => {
        pr.create();
        setRailOpen(false);
      }}
      onDuplicate={(id, mode) => {
        pr.duplicate(id, mode);
        setRailOpen(false);
      }}
      className="h-full"
    />
  );

  return (
    <div className="bg-studio min-h-dvh">
      <header className="sticky top-0 z-30 border-b border-line/70 bg-bg/80 backdrop-blur-xl">
        <div className="flex h-16 items-center gap-2 px-3 sm:gap-3 sm:px-5">
          <Button variant="ghost" size="sm" className="w-8 px-0 lg:hidden" onClick={() => setRailOpen(true)} aria-label="Projets">
            <PanelLeft className="size-4" />
          </Button>
          <div className="flex shrink-0 items-center gap-2.5 lg:w-56">
            <span className="flex size-8 items-center justify-center rounded-[9px] bg-accent text-accent-ink">
              <svg viewBox="0 0 20 20" className="size-4" aria-hidden>
                <path d="M4 6h12M4 10h7M4 14h12" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />
              </svg>
            </span>
            <span className="hidden font-semibold tracking-tight md:inline">
              Faceswap <span className="text-muted">Studio</span>
            </span>
          </div>
          <div className="flex min-w-0 flex-1 items-center justify-center gap-3">
            {active && (
              <span className="hidden max-w-56 truncate text-[13px] font-medium text-muted xl:inline" title={active.name}>
                {active.name}
              </span>
            )}
            <Stepper current={step} reachable={reachable} onGo={(i) => patch({ step: i })} />
          </div>
          <QueuePill onOpen={() => setQueueOpen(true)} />
          <EngineStatus data={status.data} error={!!status.error} onOpen={() => setEngineOpen(true)} />
          <Button variant="ghost" size="sm" onClick={() => setMontageOpen(true)} icon={<Clapperboard className="size-4" />} aria-label="Montage">
            <span className="hidden 2xl:inline">Montage</span>
          </Button>
          <Button variant="ghost" size="sm" onClick={() => setLibraryOpen(true)} icon={<BookUser className="size-4" />} aria-label="Personnes">
            <span className="hidden 2xl:inline">Personnes</span>
          </Button>
          <Button variant="ghost" size="sm" className="hidden w-8 px-0 md:inline-flex" onClick={() => setHelpOpen(true)} aria-label="Raccourcis clavier" title="Raccourcis clavier (?)">
            <Keyboard className="size-4" />
          </Button>
        </div>
      </header>

      <div className="flex">
        <aside className="sticky top-16 hidden h-[calc(100dvh-4rem)] w-64 shrink-0 border-r border-line/70 bg-bg/40 lg:block" aria-label="Projets">
          {rail}
        </aside>
        <main className="min-w-0 flex-1 px-4 pt-8 pb-20 sm:px-6 sm:pt-10">
          <div className="mx-auto max-w-6xl">
            {!pr.activeId ? (
              <div className="flex justify-center py-24">
                {pr.error ? (
                  <p className="text-sm text-danger">API injoignable : lance scripts\dev.ps1 puis recharge la page.</p>
                ) : (
                  <Loader2 className="size-6 animate-spin text-muted" />
                )}
              </div>
            ) : (
              <AnimatePresence mode="wait">
                <motion.div
                  key={`${pr.activeId}-${step}`}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.18, ease: "easeOut" }}
                >
                  <Suspense fallback={<div className="h-64 animate-pulse rounded-2xl bg-raised/40" aria-busy="true" />}>
                    {step === 0 && <VideoStep status={status.data} onReady={onVideoReady} keepPeople={!!s.keepPeople && !!s.faceSetId} />}
                    {step === 1 && ready && s.selection && (
                      <SegmentStep
                        video={ready}
                        status={status.data}
                        selection={s.selection}
                        onChange={(sel) => patch({ selection: sel, jobId: null })}
                        onNext={() => patch({ step: 2 })}
                      />
                    )}
                    {step === 2 && ready && s.selection && (
                      <FacesStep
                        video={ready}
                        status={status.data}
                        selection={s.selection}
                        faceSetId={s.faceSetId}
                        onFaceSet={(id) => patch({ faceSetId: id })}
                        consent={s.consent}
                        onConsent={(v) => patch({ consent: v })}
                        mappings={s.mappings}
                        onMappings={onMappings}
                        level={level}
                        onLevel={(l) => patch({ level: l, jobId: null })}
                        onNext={() => patch({ step: 3, jobId: null })}
                      />
                    )}
                    {step === 3 && ready && s.selection && s.faceSetId && (
                      <RenderStep
                        video={ready}
                        status={status.data}
                        selection={s.selection}
                        faceSetId={s.faceSetId}
                        mappings={s.mappings}
                        level={level}
                        consent={s.consent}
                        jobId={s.jobId}
                        projectId={pr.activeId}
                        onJob={(id) => patch({ jobId: id })}
                        onEditSegment={() => patch({ step: 1, jobId: null })}
                        onNewVideo={() => pr.create()}
                        onNextVideo={() => pr.duplicate(pr.activeId!, "new_video")}
                        onOpenQueue={() => setQueueOpen(true)}
                      />
                    )}
                  </Suspense>
                </motion.div>
              </AnimatePresence>
            )}
          </div>
        </main>
      </div>

      <AnimatePresence>
        {railOpen && (
          <>
            <motion.div className="fixed inset-0 z-40 bg-black/50 lg:hidden" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setRailOpen(false)} />
            <motion.aside
              className="fixed inset-y-0 left-0 z-50 w-72 bg-surface shadow-2xl ring-1 ring-line lg:hidden"
              initial={{ x: "-100%" }}
              animate={{ x: 0 }}
              exit={{ x: "-100%" }}
              transition={{ type: "spring", stiffness: 380, damping: 38 }}
              aria-label="Projets"
            >
              <button onClick={() => setRailOpen(false)} className="absolute top-3.5 right-2 z-10 flex size-7 items-center justify-center rounded-md text-muted hover:bg-raised" aria-label="Fermer">
                <X className="size-4" />
              </button>
              {rail}
            </motion.aside>
          </>
        )}
      </AnimatePresence>
      <QueueDrawer open={queueOpen} onClose={() => setQueueOpen(false)} onOpenJob={openJob} />
      <RenderWatcher onOpenJob={openJob} />
      <ShortcutsHelp open={helpOpen} onClose={() => setHelpOpen(false)} />
      {montageLoaded && (
        <Suspense fallback={null}>
          <MontageStudio open={montageOpen} onClose={() => setMontageOpen(false)} />
        </Suspense>
      )}
      <LibraryDrawer open={libraryOpen} onClose={() => setLibraryOpen(false)} />
      <EngineSettings open={engineOpen} onClose={() => setEngineOpen(false)} status={status.data} />
    </div>
  );
}

/** Résumé des Spaces branchés pour la pastille : un réveil en cours (avec chrono) passe avant tout le reste. */
function useZeroGpuSummary(data?: Status): { label: string; title: string; tone: "ok" | "warn" } | null {
  const faces = useSpaceState("faces", !!data?.gpu.configured);
  const character = useSpaceState("character", !!data?.gpu.character?.configured);
  const states = [
    { name: "Space niveaux 1-2", s: data?.gpu.configured ? faces.data : undefined },
    { name: "Space niveau 4", s: data?.gpu.character?.configured ? character.data : undefined },
  ].filter((x) => x.s);
  const waking = states.find((x) => x.s!.phase === "starting");
  const elapsed = useElapsed(waking?.s?.waking_since);
  if (!states.length) return data?.gpu.configured ? { label: "+ ZeroGPU", title: "", tone: "ok" } : null;
  const title = states.map((x) => `${x.name} : ${phaseText(x.s!.phase)}`).join(" · ") + ".";
  if (waking) return { label: `ZeroGPU se réveille${elapsed != null ? ` ${chrono(elapsed)}` : ""}`, title, tone: "warn" };
  if (states.some((x) => x.s!.phase === "error")) return { label: "ZeroGPU en erreur", title, tone: "warn" };
  if (states.some((x) => x.s!.phase === "ready")) return { label: "ZeroGPU prêt", title, tone: "ok" };
  return { label: "ZeroGPU endormi", title, tone: "ok" };
}

function phaseText(phase: string): string {
  return { ready: "prêt", starting: "réveil en cours", asleep: "endormi", error: "en erreur" }[phase] ?? "état inconnu";
}

function EngineStatus({ data, error, onOpen }: { data?: Status; error: boolean; onOpen: () => void }) {
  let tone: "ok" | "warn" | "down" = "ok";
  const engine = data?.engine;
  const gpus = engine?.gpus.length ? ` · ${engine.gpus.join(" + ")}` : "";
  const gpu = useZeroGpuSummary(data);
  const gpuNotable = gpu && gpu.label !== "ZeroGPU prêt" && gpu.label !== "ZeroGPU endormi";
  let label = `Moteur prêt${gpuNotable ? ` · ${gpu!.label}` : ""}`;
  let title = `API, worker, modèles et ffmpeg opérationnels · ${engine?.label ?? "CPU"}${gpus}.${gpu ? ` ${gpu.title}` : ""}`;
  if (gpu?.tone === "warn") tone = "warn";
  if (engine?.error) {
    tone = "warn";
    label = "Moteur mal configuré · CPU";
    title = engine.error;
  }
  if (error) {
    tone = "down";
    label = "API hors ligne";
    title = "Lance l'API : python -m app.api.main";
  } else if (data && (!data.models || !data.ffmpeg)) {
    tone = "down";
    label = !data.models ? "Modèles manquants" : "ffmpeg manquant";
    title = !data.models ? "python scripts/download_models.py" : "winget install Gyan.FFmpeg";
  } else if (data && !data.worker) {
    tone = "warn";
    label = "Worker arrêté";
    title = "Lance le worker : python -m app.worker.main (ou scripts\\dev.ps1)";
  }
  if (!data && !error) return null;
  return (
    <button
      onClick={onOpen}
      title={`${title} · Cliquer pour les réglages du moteur`}
      aria-label={`${label} : réglages du moteur`}
      className={cx(
        "flex shrink-0 items-center gap-2 rounded-full p-2 text-[12px] font-medium ring-1 transition-colors hover:bg-raised sm:px-3 sm:py-1",
        tone === "ok" && "text-muted ring-line",
        tone === "warn" && "bg-warn-soft text-warn ring-warn/30",
        tone === "down" && "bg-danger-soft text-danger ring-danger/30",
      )}
    >
      <span className={cx("size-1.5 rounded-full", tone === "ok" ? "bg-accent shadow-[0_0_6px_var(--color-accent)]" : tone === "warn" ? "bg-warn" : "bg-danger")} />
      <span className="hidden sm:inline">{label}</span>
    </button>
  );
}
