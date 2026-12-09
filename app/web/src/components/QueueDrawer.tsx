import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpToLine,
  Clapperboard,
  Cloud,
  Cpu,
  Download,
  Film,
  ListOrdered,
  Loader2,
  Pause,
  Play,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api, type Job, type Lane, type QueueSnapshot } from "../lib/api";
import { levelInfo } from "../lib/levels";
import { STAGE_LABEL, jobProgress, parseStage } from "../lib/stages";
import { clockAt, duration, seconds } from "../lib/time";
import { Button, ProgressBar, SegmentedControl, cx } from "./ui";

export const STATUS_LABEL: Record<Job["status"], string> = {
  queued: "En attente",
  running: "En cours",
  cancelling: "Annulation",
  pausing: "Pause…",
  paused: "En pause",
  review: "À vérifier",
  cancelled: "Annulé",
  done: "Terminé",
  error: "Erreur",
};

const LANE_ICON: Record<Lane, typeof Cpu> = { gpu: Cpu, remote: Cloud, cpu: Film };
const LANE_SHORT: Record<Lane, string> = { gpu: "Ce PC", remote: "ZeroGPU", cpu: "Assemblage" };
const ACTIVE = ["running", "cancelling", "pausing"];

/** File d'attente commune à tous les projets : suivi en direct, ordre, pause, annulation ; et l'historique. */
export function useQueue(enabled = true) {
  return useQuery({ queryKey: ["queue"], queryFn: api.queue, refetchInterval: enabled ? 2000 : 4000 });
}

type Props = { open: boolean; onClose: () => void; onOpenJob: (j: Job) => void };

export function QueueDrawer({ open, onClose, onOpenJob }: Props) {
  const [tab, setTab] = useState<"queue" | "history">("queue");
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div className="fixed inset-0 z-40 bg-black/50 backdrop-blur-[2px]" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose} />
          <motion.aside
            role="dialog"
            aria-label="File d'attente des rendus"
            className="fixed inset-y-0 right-0 z-50 flex w-full max-w-xl flex-col bg-surface shadow-2xl ring-1 ring-line"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 380, damping: 38 }}
          >
            <header className="flex items-center justify-between gap-3 border-b border-line px-5 py-3.5">
              <h2 className="flex items-center gap-2 font-medium">
                <ListOrdered className="size-4.5 text-accent" /> Rendus
              </h2>
              <SegmentedControl
                className="[&>button]:px-3 [&>button]:py-1.5 [&>button]:text-[13px] [&>button]:whitespace-nowrap"
                value={tab}
                onChange={setTab}
                options={[
                  { value: "queue", label: "File d'attente" },
                  { value: "history", label: "Historique" },
                ]}
              />
              <Button variant="ghost" size="sm" onClick={onClose} aria-label="Fermer" className="w-8 px-0">
                <X className="size-4" />
              </Button>
            </header>
            {tab === "queue" ? <QueueTab onOpenJob={onOpenJob} /> : <HistoryTab onOpenJob={onOpenJob} />}
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}

function QueueTab({ onOpenJob }: { onOpenJob: (j: Job) => void }) {
  const qc = useQueryClient();
  const q = useQueue(true);
  const set = (d: QueueSnapshot) => {
    qc.setQueryData(["queue"], d);
    qc.invalidateQueries({ queryKey: ["projects"] });
  };
  const toggle = useMutation({ mutationFn: () => (q.data?.paused ? api.resumeQueue() : api.pauseQueue()), onSuccess: set });
  const clear = useMutation({ mutationFn: api.cancelQueued, onSuccess: set });
  const d = q.data;
  if (!d) return <Loader2 className="mx-auto mt-10 size-5 animate-spin text-muted" />;
  const running = d.items.filter((j) => ACTIVE.includes(j.status));
  const queued = d.items.filter((j) => j.status === "queued");
  const waiting = d.items.filter((j) => j.status === "paused" || j.status === "review");
  const byId = new Map(d.items.map((j) => [j.id, j]));

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex flex-wrap items-center gap-2 border-b border-line px-5 py-3">
        <span className={cx("flex items-center gap-2 text-[13px]", d.paused ? "text-warn" : "text-muted")}>
          <span className={cx("size-1.5 rounded-full", d.paused ? "bg-warn" : "bg-accent shadow-[0_0_6px_var(--color-accent)]")} />
          {d.paused ? "File en pause : rien de nouveau ne démarre" : "File active"}
        </span>
        <div className="ml-auto flex gap-2">
          <Button
            variant={d.paused ? "primary" : "secondary"}
            size="sm"
            icon={d.paused ? <Play className="size-3.5" /> : <Pause className="size-3.5" />}
            loading={toggle.isPending}
            onClick={() => toggle.mutate()}
            title={d.paused ? "Les rendus en attente repartent" : "Les rendus en cours vont au bout ; les suivants attendent"}
          >
            {d.paused ? "Reprendre la file" : "Mettre la file en pause"}
          </Button>
          {queued.length > 0 && (
            <Button
              variant="ghost"
              size="sm"
              icon={<Trash2 className="size-3.5" />}
              loading={clear.isPending}
              onClick={() => window.confirm(`Annuler les ${queued.length} rendu${queued.length > 1 ? "s" : ""} en attente ? Ceux en cours continuent.`) && clear.mutate()}
            >
              Vider
            </Button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-2 px-5 pt-3" aria-label="Voies de calcul">
        {d.lanes.map((l) => {
          const job = l.running ? byId.get(l.running) : undefined;
          const Icon = LANE_ICON[l.id];
          return (
            <div key={l.id} className={cx("rounded-xl p-2.5 ring-1", job ? "bg-accent-soft/40 ring-accent/30" : "bg-raised ring-line")} title={l.label}>
              <div className="flex items-center gap-1.5 text-[11px] text-muted">
                <Icon className="size-3.5" /> {LANE_SHORT[l.id]}
              </div>
              <div className="mt-1 truncate text-[12px] font-medium">
                {job ? (job.project_name ?? job.video_title ?? "Rendu") : <span className="text-faint">Libre</span>}
              </div>
              <div className="mt-0.5 font-mono text-[10px] text-faint tabular">
                {job ? `${Math.round(jobProgress(job) * 100)} %` : ""}
                {l.queued ? `${job ? " · " : ""}${l.queued} en attente` : ""}
              </div>
            </div>
          );
        })}
      </div>
      <p className="px-5 pt-2 text-[11px] text-faint">
        Un seul calcul à la fois sur la carte graphique (sa mémoire est partagée) ; ZeroGPU et assemblages tournent en même temps.
      </p>

      <div className="min-h-0 flex-1 overflow-y-auto px-3 pt-3 pb-6">
        {!d.items.length && !d.montages.length && (
          <div className="mt-12 flex flex-col items-center gap-2 text-center text-sm text-muted">
            <ListOrdered className="size-6 text-faint" />
            File vide. Lance des rendus depuis tes projets : ils s'enchaînent ici, même onglet fermé.
          </div>
        )}
        <Group title="En cours" items={running} onOpenJob={onOpenJob} />
        <Group title="En attente" items={queued} onOpenJob={onOpenJob} ordered />
        <Group title="En pause ou à vérifier" items={waiting} onOpenJob={onOpenJob} />
        {d.montages.length > 0 && (
          <section className="mt-4">
            <h3 className="px-2 pb-1.5 font-mono text-[10px] tracking-[0.16em] text-faint uppercase">Montages</h3>
            <ul className="space-y-1.5">
              {d.montages.map((m) => (
                <li key={m.id} className="flex items-center gap-3 rounded-xl bg-raised p-2.5 ring-1 ring-line">
                  <Clapperboard className="size-4 text-muted" />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[13px] font-medium">{m.title || "Montage"}</div>
                    <ProgressBar value={m.progress} className="mt-1.5" />
                  </div>
                  <span className="font-mono text-[11px] text-muted tabular">{Math.round(m.progress * 100)} %</span>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>
    </div>
  );
}

function Group({ title, items, onOpenJob, ordered }: { title: string; items: Job[]; onOpenJob: (j: Job) => void; ordered?: boolean }) {
  if (!items.length) return null;
  return (
    <section className="mt-3 first:mt-0">
      <h3 className="px-2 pb-1.5 font-mono text-[10px] tracking-[0.16em] text-faint uppercase">
        {title} · {items.length}
      </h3>
      <ul className="space-y-1.5">
        {items.map((j, i) => (
          <QueueItem key={j.id} job={j} position={ordered ? i + 1 : undefined} first={i === 0} last={i === items.length - 1} onOpen={() => onOpenJob(j)} />
        ))}
      </ul>
    </section>
  );
}

function QueueItem({ job: j, position, first, last, onOpen }: { job: Job; position?: number; first: boolean; last: boolean; onOpen: () => void }) {
  const qc = useQueryClient();
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["queue"] });
    qc.invalidateQueries({ queryKey: ["job", j.id] });
    qc.invalidateQueries({ queryKey: ["projects"] });
  };
  const act = useMutation({
    mutationFn: (a: "pause" | "resume" | "cancel") => (a === "pause" ? api.pauseJob(j.id) : a === "resume" ? api.resumeJob(j.id) : api.cancelJob(j.id)),
    onSuccess: refresh,
  });
  const move = useMutation({
    mutationFn: (where: "top" | "up" | "down" | "bottom") => api.moveJob(j.id, where),
    onSuccess: (d) => {
      qc.setQueryData(["queue"], d);
      refresh();
    },
  });
  const active = ACTIVE.includes(j.status);
  const frac = jobProgress(j);
  const stage = parseStage(j.stage).key;
  const level = levelInfo(j.params.level);
  const Icon = LANE_ICON[j.lane];
  const len = j.params.end - j.params.start;
  const busy = act.isPending || move.isPending;

  return (
    <li className={cx("group rounded-xl bg-raised p-2.5 ring-1 transition-colors", active ? "ring-accent/30" : "ring-line hover:ring-line-strong")}>
      <div className="flex items-center gap-3">
        {position != null && <span className="w-4 shrink-0 text-center font-mono text-[11px] text-faint tabular">{position}</span>}
        <button onClick={onOpen} disabled={j.video_missing} className="flex min-w-0 flex-1 items-center gap-3 text-left disabled:cursor-default" title="Ouvrir ce rendu dans son projet">
          <div className="relative aspect-video w-20 shrink-0 overflow-hidden rounded-lg bg-black">
            <img
              src={active && stage === "swap" ? `${j.preview_url}?v=${j.done}` : `/api/videos/${j.video_id}/poster.jpg`}
              alt=""
              className="size-full object-cover"
              onError={(e) => {
                // Pas encore d'aperçu calculé : l'affiche de la vidéo à la place.
                const poster = `/api/videos/${j.video_id}/poster.jpg`;
                if (!e.currentTarget.src.endsWith(poster)) e.currentTarget.src = poster;
                else e.currentTarget.style.visibility = "hidden";
              }}
            />
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-[13px] font-medium">{j.project_name ?? j.video_title ?? "Vidéo sans titre"}</div>
            <div className="mt-0.5 flex items-center gap-1.5 truncate font-mono text-[11px] text-muted">
              <Icon className="size-3 shrink-0" />
              Niv. {level.step} · {seconds(len)}
              {j.params.output === "full" ? " · complète" : ""}
              {j.project_name && j.video_title ? ` · ${j.video_title}` : ""}
            </div>
            <div className="mt-1 flex items-center gap-2 text-[11px]">
              <span
                className={cx(
                  "rounded-md px-1.5 py-0.5 font-semibold uppercase",
                  active ? "bg-accent-soft text-accent" : j.status === "review" ? "bg-warn-soft text-warn" : "bg-overlay text-muted",
                )}
              >
                {STATUS_LABEL[j.status]}
              </span>
              {active && stage && <span className="truncate text-muted">{STAGE_LABEL[stage]}</span>}
              {active && j.eta != null && <span className="ml-auto shrink-0 font-mono text-faint tabular">reste ≈ {duration(j.eta)}</span>}
              {j.status === "queued" && j.queue_ahead > 0 && <span className="text-faint">{j.queue_ahead} avant</span>}
            </div>
          </div>
        </button>
        <div className="flex shrink-0 items-center gap-0.5">
          {j.status === "queued" && (
            <>
              <IconBtn label="Passer en tête" disabled={first || busy} onClick={() => move.mutate("top")}>
                <ArrowUpToLine className="size-3.5" />
              </IconBtn>
              <IconBtn label="Monter" disabled={first || busy} onClick={() => move.mutate("up")}>
                <ArrowUp className="size-3.5" />
              </IconBtn>
              <IconBtn label="Descendre" disabled={last || busy} onClick={() => move.mutate("down")}>
                <ArrowDown className="size-3.5" />
              </IconBtn>
            </>
          )}
          {j.pausable && (j.status === "running" || j.status === "queued") && (
            <IconBtn label={j.status === "queued" ? "Mettre de côté (ne démarre pas)" : "Pause (reprise à la même image)"} disabled={busy} onClick={() => act.mutate("pause")}>
              <Pause className="size-3.5" />
            </IconBtn>
          )}
          {j.status === "paused" && (
            <IconBtn label="Reprendre : retour dans la file" disabled={busy} onClick={() => act.mutate("resume")}>
              <Play className="size-3.5" />
            </IconBtn>
          )}
          {["queued", "running", "paused", "pausing"].includes(j.status) && (
            <IconBtn
              label="Annuler ce rendu"
              danger
              disabled={busy || j.status === "cancelling"}
              onClick={() => window.confirm(`Annuler le rendu de « ${j.project_name ?? j.video_title ?? "cette vidéo"} » ?`) && act.mutate("cancel")}
            >
              <X className="size-3.5" />
            </IconBtn>
          )}
        </div>
      </div>
      {active && <ProgressBar value={frac} className="mt-2" />}
    </li>
  );
}

function IconBtn({ label, onClick, disabled, danger, children }: { label: string; onClick: () => void; disabled?: boolean; danger?: boolean; children: React.ReactNode }) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      title={label}
      aria-label={label}
      className={cx(
        "flex size-7 items-center justify-center rounded-lg text-muted transition-colors disabled:opacity-30",
        danger ? "hover:bg-danger-soft hover:text-danger" : "hover:bg-overlay hover:text-fg",
      )}
    >
      {children}
    </button>
  );
}

const FINISHED = ["done", "error", "cancelled"];

function HistoryTab({ onOpenJob }: { onOpenJob: (j: Job) => void }) {
  const qc = useQueryClient();
  const [filter, setFilter] = useState<"all" | "done" | "error">("all");
  const [search, setSearch] = useState("");
  const { data, isLoading } = useQuery({ queryKey: ["jobs", "history"], queryFn: () => api.jobs(undefined, 200), refetchInterval: 5000 });
  const del = useMutation({
    mutationFn: api.deleteJob,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["jobs"] });
      qc.invalidateQueries({ queryKey: ["projects"] });
    },
  });
  const items = useMemo(() => {
    const s = search.trim().toLowerCase();
    return (data ?? [])
      .filter((j) => FINISHED.includes(j.status))
      .filter((j) => filter === "all" || (filter === "done" ? j.status === "done" : j.status !== "done"))
      .filter((j) => !s || `${j.video_title ?? ""} ${j.project_name ?? ""}`.toLowerCase().includes(s));
  }, [data, filter, search]);

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-center gap-2 border-b border-line px-5 py-3">
        <label className="flex min-w-0 flex-1 items-center gap-2 rounded-lg bg-raised px-2.5 py-1.5 ring-1 ring-line focus-within:ring-accent">
          <Search className="size-3.5 text-faint" />
          <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Chercher une vidéo" className="w-full bg-transparent text-[13px] outline-none placeholder:text-faint" />
        </label>
        <SegmentedControl
          value={filter}
          onChange={setFilter}
          options={[
            { value: "all", label: "Tous" },
            { value: "done", label: "Prêts" },
            { value: "error", label: "Échecs" },
          ]}
        />
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto p-3">
        {isLoading && <Loader2 className="mx-auto mt-10 size-5 animate-spin text-muted" />}
        {data && !items.length && <p className="mt-10 text-center text-sm text-muted">Aucun rendu ici pour l'instant.</p>}
        <ul className="space-y-2">
          {items.map((j) => (
            <li key={j.id} className="group flex items-center gap-3 rounded-xl bg-raised p-2.5 ring-1 ring-line transition-colors hover:ring-line-strong">
              <button
                onClick={() => onOpenJob(j)}
                disabled={j.video_missing}
                title={j.video_missing ? "Vidéo source supprimée : ce rendu reste téléchargeable mais ne peut plus être rouvert." : "Ouvrir ce rendu"}
                className="flex min-w-0 flex-1 items-center gap-3 text-left disabled:cursor-default"
              >
                <div className="relative aspect-video w-24 shrink-0 overflow-hidden rounded-lg bg-black">
                  <img
                    src={j.status === "done" || j.video_missing ? j.preview_url : `/api/videos/${j.video_id}/poster.jpg`}
                    alt=""
                    className="size-full object-cover"
                    onError={(e) => (e.currentTarget.style.visibility = "hidden")}
                  />
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[13px] font-medium">{j.video_title ?? "Vidéo sans titre"}</div>
                  <div className="mt-0.5 font-mono text-[11px] text-muted">
                    Niv. {levelInfo(j.params.level).step} · {seconds(j.params.end - j.params.start)} · {j.params.output === "full" ? "complète" : "extrait"}
                    {j.elapsed ? ` · ${duration(j.elapsed)}` : ""}
                    {j.video_missing && " · source supprimée"}
                  </div>
                  <div className="mt-1 flex items-center gap-2">
                    <span
                      className={cx(
                        "inline-block rounded-md px-1.5 py-0.5 text-[10px] font-semibold uppercase",
                        j.status === "done" && "bg-accent-soft text-accent",
                        j.status === "error" && "bg-danger-soft text-danger",
                        j.status === "cancelled" && "bg-overlay text-muted",
                      )}
                    >
                      {STATUS_LABEL[j.status]}
                    </span>
                    <span className="text-[11px] text-faint">{clockAt(j.created_at)}</span>
                  </div>
                </div>
              </button>
              <div className="flex flex-col gap-1">
                {j.result_url && (
                  <a href={`${j.result_url}?download=1`} download aria-label="Télécharger" title="Télécharger le MP4" className="flex size-7 items-center justify-center rounded-lg text-muted hover:bg-overlay hover:text-fg">
                    <Download className="size-3.5" />
                  </a>
                )}
                <button
                  onClick={() => window.confirm(`Supprimer ce rendu${j.video_title ? ` de « ${j.video_title} »` : ""} ? La vidéo finale sera effacée.`) && del.mutate(j.id)}
                  aria-label="Supprimer"
                  title="Supprimer"
                  className="flex size-7 items-center justify-center rounded-lg text-muted hover:bg-danger-soft hover:text-danger"
                >
                  <Trash2 className="size-3.5" />
                </button>
              </div>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

/** Pastille de l'en-tête : ce qui tourne et ce qui attend, un clic ouvre la file. */
export function QueuePill({ onOpen }: { onOpen: () => void }) {
  const q = useQueue(false);
  const c = q.data?.counts;
  const busy = (c?.running ?? 0) + (c?.montages ?? 0);
  const label = !c
    ? "Rendus"
    : busy || c.queued
      ? [busy ? `${busy} en cours` : null, c.queued ? `${c.queued} en attente` : null].filter(Boolean).join(" · ")
      : c.review
        ? `${c.review} à vérifier`
        : "File vide";
  return (
    <button
      onClick={onOpen}
      title="File d'attente et historique des rendus"
      className={cx(
        "flex shrink-0 items-center gap-2 rounded-full px-2.5 py-1 text-[12px] font-medium ring-1 transition-colors hover:bg-raised",
        q.data?.paused ? "bg-warn-soft text-warn ring-warn/30" : busy ? "text-fg ring-accent/40" : "text-muted ring-line",
      )}
    >
      {busy ? <Loader2 className="size-3.5 animate-spin text-accent" /> : q.data?.paused ? <Pause className="size-3.5" /> : <ListOrdered className="size-3.5" />}
      <span className="hidden sm:inline">{q.data?.paused ? `File en pause${c?.queued ? ` · ${c.queued} en attente` : ""}` : label}</span>
      {!!c?.queued && <span className="rounded-full bg-overlay px-1.5 font-mono text-[10px] tabular sm:hidden">{c.queued}</span>}
    </button>
  );
}
