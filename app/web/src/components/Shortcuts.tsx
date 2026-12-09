import { AnimatePresence, motion } from "motion/react";
import { Keyboard, X } from "lucide-react";
import { useEffect } from "react";
import { Kbd } from "./ui";

export type ShortcutActions = {
  queue: () => void;
  newProject: () => void;
  nextVideo: () => void;
  people: () => void;
  montage: () => void;
  prevProject: () => void;
  nextProject: () => void;
  step: (i: number) => void;
  help: () => void;
};

export const SHORTCUTS: [string[], string][] = [
  [["F"], "File d'attente et historique"],
  [["N"], "Nouveau projet"],
  [["D"], "Mêmes personnes, autre vidéo (projet suivant)"],
  [["Alt", "↑"], "Projet précédent"],
  [["Alt", "↓"], "Projet suivant"],
  [["1", "–", "4"], "Aller à l'étape Vidéo, Passage, Visages, Rendu"],
  [["P"], "Bibliothèque de personnes"],
  [["M"], "Montage"],
  [["?"], "Cette aide"],
];

/** Raccourcis clavier de l'appli (ignorés pendant la saisie dans un champ ou quand une fenêtre est ouverte). */
export function useShortcuts(a: ShortcutActions, enabled: boolean) {
  useEffect(() => {
    if (!enabled) return;
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName))) return;
      if (e.ctrlKey || e.metaKey) return;
      if (e.altKey && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
        e.preventDefault();
        (e.key === "ArrowUp" ? a.prevProject : a.nextProject)();
        return;
      }
      if (e.altKey) return;
      const k = e.key.toLowerCase();
      const map: Record<string, () => void> = { f: a.queue, n: a.newProject, d: a.nextVideo, p: a.people, m: a.montage, "?": a.help };
      if (map[k]) {
        e.preventDefault();
        map[k]();
      } else if (["1", "2", "3", "4"].includes(k)) {
        a.step(Number(k) - 1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [a, enabled]);
}

export function ShortcutsHelp({ open, onClose }: { open: boolean; onClose: () => void }) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-[70] flex items-center justify-center bg-black/60 p-4" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
          <motion.div
            role="dialog"
            aria-label="Raccourcis clavier"
            className="w-full max-w-md rounded-2xl bg-surface p-5 shadow-2xl ring-1 ring-line"
            initial={{ scale: 0.97, y: 8 }}
            animate={{ scale: 1, y: 0 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between">
              <h2 className="flex items-center gap-2 font-medium">
                <Keyboard className="size-4.5 text-accent" /> Raccourcis clavier
              </h2>
              <button onClick={onClose} aria-label="Fermer" className="text-muted hover:text-fg">
                <X className="size-4" />
              </button>
            </div>
            <dl className="space-y-2.5 text-[13px]">
              {SHORTCUTS.map(([keys, label]) => (
                <div key={label} className="flex items-center justify-between gap-4">
                  <dt className="text-muted">{label}</dt>
                  <dd className="flex shrink-0 items-center gap-1">
                    {keys.map((k) => (k === "–" ? <span key={k} className="text-faint">–</span> : <Kbd key={k}>{k}</Kbd>))}
                  </dd>
                </div>
              ))}
            </dl>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
