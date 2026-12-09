import { useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import { AlertTriangle, CheckCircle2, ScanSearch, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, type Job } from "../lib/api";
import { useQueue } from "./QueueDrawer";
import { cx } from "./ui";

type Toast = { id: string; job: Job; kind: "done" | "error" | "review"; at: number };

/** Demande la permission des notifications du système (à appeler sur un clic : lancement d'un rendu). */
export function askNotifications(): void {
  if ("Notification" in window && Notification.permission === "default") Notification.requestPermission().catch(() => undefined);
}

/**
 * Suit la file en arrière-plan : quand un rendu se termine (prêt, échec, à vérifier), une carte apparaît en bas à
 * droite avec « Ouvrir », une notification du système si l'onglet est caché, et le titre de l'onglet compte ce qui tourne.
 */
export function RenderWatcher({ onOpenJob }: { onOpenJob: (j: Job) => void }) {
  const qc = useQueryClient();
  const q = useQueue(false);
  const seen = useRef<Map<string, Job> | null>(null);
  const [toasts, setToasts] = useState<Toast[]>([]);

  useEffect(() => {
    const d = q.data;
    if (!d) return;
    const now = new Map(d.items.filter((j) => j.status !== "paused" && j.status !== "review").map((j) => [j.id, j]));
    const before = seen.current;
    seen.current = now;
    if (!before) return;
    for (const [id, old] of before) {
      if (now.has(id)) continue;
      // Sorti de la file : terminé, en échec, à vérifier, annulé ou mis en pause. On regarde ce qu'il est devenu.
      api
        .job(id)
        .then((j) => {
          const kind: Toast["kind"] | null = j.status === "done" ? "done" : j.status === "error" ? "error" : j.status === "review" ? "review" : null;
          if (!kind) return;
          qc.invalidateQueries({ queryKey: ["projects"] });
          qc.invalidateQueries({ queryKey: ["jobs"] });
          const named = { ...j, project_name: old.project_name };
          setToasts((t) => [...t.filter((x) => x.id !== id), { id, job: named, kind, at: Date.now() }].slice(-4));
          if ("Notification" in window && Notification.permission === "granted" && document.hidden) {
            const title = kind === "done" ? "Rendu prêt" : kind === "error" ? "Rendu en échec" : "Rendu à vérifier";
            const n = new Notification(title, { body: named.project_name ?? named.video_title ?? "Faceswap Studio", tag: id });
            n.onclick = () => {
              window.focus();
              onOpenJob(named);
            };
          }
        })
        .catch(() => undefined);
    }
  }, [q.data, qc, onOpenJob]);

  // Titre de l'onglet : ce qui tourne et ce qui attend, lisible depuis la barre des onglets.
  useEffect(() => {
    const c = q.data?.counts;
    const busy = (c?.running ?? 0) + (c?.montages ?? 0);
    const prefix = busy || c?.queued ? `(${busy}${c?.queued ? `+${c.queued}` : ""}) ` : "";
    document.title = `${prefix}Faceswap Studio`;
  }, [q.data]);

  const close = (id: string) => setToasts((t) => t.filter((x) => x.id !== id));
  // Rendus prêts : la carte s'efface après 20 s ; échecs et vérifications restent jusqu'à ce qu'on les ferme.
  useEffect(() => {
    const done = toasts.filter((x) => x.kind === "done");
    if (!done.length) return;
    const next = Math.min(...done.map((x) => x.at + 20000)) - Date.now();
    const t = window.setTimeout(() => setToasts((all) => all.filter((x) => x.kind !== "done" || Date.now() - x.at < 19500)), Math.max(0, next));
    return () => window.clearTimeout(t);
  }, [toasts]);

  return (
    <div className="pointer-events-none fixed right-4 bottom-4 z-[60] flex w-80 flex-col gap-2" aria-live="polite">
      <AnimatePresence>
        {toasts.map((t) => {
          const Icon = t.kind === "done" ? CheckCircle2 : t.kind === "error" ? AlertTriangle : ScanSearch;
          return (
            <motion.div
              key={t.id}
              layout
              initial={{ opacity: 0, y: 16, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, x: 40 }}
              className="pointer-events-auto flex items-start gap-3 rounded-xl bg-overlay p-3 shadow-[var(--shadow-float)] ring-1 ring-line-strong"
            >
              <Icon className={cx("mt-0.5 size-4.5 shrink-0", t.kind === "done" ? "text-accent" : t.kind === "error" ? "text-danger" : "text-warn")} />
              <div className="min-w-0 flex-1">
                <div className="text-[13px] font-medium">{t.kind === "done" ? "Rendu prêt" : t.kind === "error" ? "Rendu en échec" : "Rendu à vérifier"}</div>
                <div className="truncate text-[12px] text-muted">{t.job.project_name ?? t.job.video_title ?? "Vidéo"}</div>
                <div className="mt-2 flex gap-3 text-[12px] font-medium">
                  <button className="text-accent hover:underline" onClick={() => (onOpenJob(t.job), close(t.id))}>
                    Ouvrir
                  </button>
                  {t.kind === "done" && t.job.result_url && (
                    <a className="text-muted hover:text-fg" href={`${t.job.result_url}?download=1`} download onClick={() => close(t.id)}>
                      Télécharger
                    </a>
                  )}
                </div>
              </div>
              <button onClick={() => close(t.id)} aria-label="Fermer" className="text-faint hover:text-fg">
                <X className="size-3.5" />
              </button>
            </motion.div>
          );
        })}
      </AnimatePresence>
    </div>
  );
}
