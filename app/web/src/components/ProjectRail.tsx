import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Archive, ArchiveRestore, Copy, Film, FolderPlus, Loader2, MoreHorizontal, Pencil, Trash2, UserRoundPlus } from "lucide-react";
import { useState } from "react";
import { api, type Project } from "../lib/api";
import { levelInfo } from "../lib/levels";
import { stepLabel } from "../lib/projects";
import { Menu, MenuItem, cx } from "./ui";

type Props = {
  projects: Project[];
  activeId: string | null;
  onOpen: (id: string) => void;
  onCreate: () => void;
  onDuplicate: (id: string, mode: "same" | "new_video") => void;
  className?: string;
};

/**
 * Barre des projets : tout ce qui est en préparation ou en rendu, un clic pour passer de l'un à l'autre.
 * Chaque projet garde sa vidéo, son passage, ses personnes et ses rendus ; la file d'attente est commune.
 */
export function ProjectRail({ projects, activeId, onOpen, onCreate, onDuplicate, className }: Props) {
  const [showArchived, setShowArchived] = useState(false);
  const archived = useQuery({ queryKey: ["projects", "archived"], queryFn: () => api.projects(true), enabled: showArchived });
  const items = showArchived ? (archived.data ?? []) : projects;

  return (
    <div className={cx("flex min-h-0 flex-col", className)}>
      <div className="flex items-center justify-between px-3 pt-4 pb-2">
        <h2 className="font-mono text-[11px] tracking-[0.18em] text-faint uppercase">{showArchived ? "Archivés" : "Projets"}</h2>
        <button
          onClick={onCreate}
          className="flex items-center gap-1.5 rounded-lg px-2 py-1 text-[12px] font-medium text-accent transition-colors hover:bg-accent-soft"
          title="Nouveau projet : une autre vidéo, préparée pendant que les rendus tournent"
        >
          <FolderPlus className="size-3.5" /> Nouveau
        </button>
      </div>
      <ul className="min-h-0 flex-1 space-y-1 overflow-y-auto px-2 pb-3">
        {showArchived && archived.isLoading && <Loader2 className="mx-auto mt-6 size-4 animate-spin text-muted" />}
        {showArchived && archived.data && !archived.data.length && (
          <li className="px-3 py-6 text-center text-[12px] text-faint">Aucun projet archivé.</li>
        )}
        {items.map((p) => (
          <ProjectItem key={p.id} project={p} active={p.id === activeId} onOpen={() => onOpen(p.id)} onDuplicate={(m) => onDuplicate(p.id, m)} />
        ))}
      </ul>
      <button
        onClick={() => setShowArchived((v) => !v)}
        className="mx-2 mb-3 flex items-center gap-2 rounded-lg px-3 py-2 text-[12px] text-muted transition-colors hover:bg-raised hover:text-fg"
      >
        {showArchived ? <ArchiveRestore className="size-3.5" /> : <Archive className="size-3.5" />}
        {showArchived ? "Retour aux projets" : "Projets archivés"}
      </button>
    </div>
  );
}

function ProjectItem({ project: p, active, onOpen, onDuplicate }: { project: Project; active: boolean; onOpen: () => void; onDuplicate: (mode: "same" | "new_video") => void }) {
  const qc = useQueryClient();
  const [menu, setMenu] = useState(false);
  const [renaming, setRenaming] = useState(false);
  const [name, setName] = useState(p.name);
  const refresh = () => qc.invalidateQueries({ queryKey: ["projects"] });
  const update = useMutation({ mutationFn: (body: { name?: string; archived?: boolean }) => api.updateProject(p.id, body), onSuccess: refresh });
  const remove = useMutation({ mutationFn: () => api.deleteProject(p.id), onSuccess: refresh, onError: (e) => window.alert(e.message) });
  const c = p.counts;
  const running = (c.running ?? 0) + (c.cancelling ?? 0) + (c.pausing ?? 0);
  const thumb = p.thumb_url ?? p.poster_url;
  const level = p.state.level ? levelInfo(p.state.level) : null;

  const commit = () => {
    setRenaming(false);
    const n = name.trim();
    if (n && n !== p.name) update.mutate({ name: n });
    else setName(p.name);
  };

  return (
    <li className="group relative">
      <div
        className={cx(
          "flex w-full items-center gap-2.5 rounded-xl p-1.5 pr-8 text-left transition-colors",
          active ? "bg-raised ring-1 ring-line-strong" : "hover:bg-raised/60",
        )}
      >
        <button onClick={onOpen} className="flex min-w-0 flex-1 items-center gap-2.5 text-left" aria-current={active ? "page" : undefined}>
          <div className="relative aspect-video w-16 shrink-0 overflow-hidden rounded-md bg-overlay ring-1 ring-line">
            {thumb ? (
              <img src={thumb} alt="" className="size-full object-cover" onError={(e) => (e.currentTarget.style.visibility = "hidden")} />
            ) : (
              <Film className="absolute inset-0 m-auto size-4 text-faint" />
            )}
            {running > 0 && (
              <span className="absolute inset-x-0 bottom-0 flex items-center justify-center gap-1 bg-black/70 py-px text-[9px] font-semibold text-accent">
                <Loader2 className="size-2.5 animate-spin" /> rendu
              </span>
            )}
          </div>
          <div className="min-w-0 flex-1">
            {renaming ? (
              <input
                autoFocus
                value={name}
                onChange={(e) => setName(e.target.value)}
                onBlur={commit}
                onKeyDown={(e) => {
                  if (e.key === "Enter") commit();
                  if (e.key === "Escape") {
                    setName(p.name);
                    setRenaming(false);
                  }
                }}
                onClick={(e) => e.stopPropagation()}
                maxLength={120}
                className="w-full rounded-md bg-bg px-1.5 py-0.5 text-[13px] font-medium ring-1 ring-accent outline-none"
              />
            ) : (
              <div className={cx("truncate text-[13px] font-medium", active ? "text-fg" : "text-fg/90")} title={p.name}>
                {p.name}
              </div>
            )}
            <div className="mt-0.5 truncate text-[11px] text-faint">
              {level && p.state.videoId ? `Niv. ${level.step} · ` : ""}
              {stepLabel(p)}
            </div>
            <div className="mt-1 flex flex-wrap gap-1">
              {(c.queued ?? 0) > 0 && <Chip tone="muted">{c.queued} en file</Chip>}
              {(c.paused ?? 0) > 0 && <Chip tone="muted">{c.paused} en pause</Chip>}
              {(c.review ?? 0) > 0 && <Chip tone="warn">{c.review} à vérifier</Chip>}
              {(c.error ?? 0) > 0 && <Chip tone="danger">{c.error} échec{(c.error ?? 0) > 1 ? "s" : ""}</Chip>}
              {(c.done ?? 0) > 0 && <Chip tone="accent">{c.done} prêt{(c.done ?? 0) > 1 ? "s" : ""}</Chip>}
            </div>
          </div>
        </button>
      </div>
      <div className="absolute top-1.5 right-1.5">
        <button
          onClick={() => setMenu((v) => !v)}
          aria-label={`Actions du projet ${p.name}`}
          className={cx(
            "flex size-6 items-center justify-center rounded-md text-muted transition-opacity hover:bg-overlay hover:text-fg",
            menu || active ? "opacity-100" : "opacity-0 group-hover:opacity-100 focus:opacity-100",
          )}
        >
          <MoreHorizontal className="size-3.5" />
        </button>
        <Menu open={menu} onClose={() => setMenu(false)} align="right">
          <MenuItem onClick={() => (setMenu(false), setRenaming(true))}>
            <Pencil className="size-3.5 text-muted" /> Renommer
          </MenuItem>
          <MenuItem onClick={() => (setMenu(false), onDuplicate("new_video"))}>
            <UserRoundPlus className="size-3.5 text-muted" /> Mêmes personnes, autre vidéo
          </MenuItem>
          <MenuItem onClick={() => (setMenu(false), onDuplicate("same"))}>
            <Copy className="size-3.5 text-muted" /> Dupliquer (variante)
          </MenuItem>
          <MenuItem onClick={() => (setMenu(false), update.mutate({ archived: !p.archived }))}>
            {p.archived ? <ArchiveRestore className="size-3.5 text-muted" /> : <Archive className="size-3.5 text-muted" />}
            {p.archived ? "Désarchiver" : "Archiver"}
          </MenuItem>
          <MenuItem
            onClick={() => {
              setMenu(false);
              if (window.confirm(`Supprimer le projet « ${p.name} » ? Ses rendus restent dans l'historique.`)) remove.mutate();
            }}
          >
            <Trash2 className="size-3.5 text-danger" /> <span className="text-danger">Supprimer</span>
          </MenuItem>
        </Menu>
      </div>
    </li>
  );
}

function Chip({ tone, children }: { tone: "muted" | "warn" | "danger" | "accent"; children: React.ReactNode }) {
  return (
    <span
      className={cx(
        "rounded px-1 py-px text-[10px] font-medium",
        tone === "muted" && "bg-overlay text-muted",
        tone === "warn" && "bg-warn-soft text-warn",
        tone === "danger" && "bg-danger-soft text-danger",
        tone === "accent" && "bg-accent-soft text-accent",
      )}
    >
      {children}
    </span>
  );
}
