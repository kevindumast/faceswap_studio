import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Project, type ProjectState } from "./api";

// Projet ouvert dans cet onglet (chaque onglet peut en ouvrir un différent) ; l'état de chaque projet est sur le serveur.
const ACTIVE_KEY = "faceswap.project";
// Ancienne session unique (avant les projets) : reprise une fois dans un premier projet.
const LEGACY_KEY = "faceswap.session";

export const EMPTY_STATE: ProjectState = {
  step: 0,
  videoId: null,
  selection: null,
  faceSetId: null,
  consent: false,
  mappings: [],
  level: "face",
  jobId: null,
};

export function normalize(state: Partial<ProjectState> | undefined): ProjectState {
  const s = { ...EMPTY_STATE, ...(state ?? {}) };
  return { ...s, mappings: Array.isArray(s.mappings) ? s.mappings : [] };
}

function legacySession(): Partial<ProjectState> | null {
  try {
    const raw = localStorage.getItem(LEGACY_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function storedActive(): string | null {
  try {
    return localStorage.getItem(ACTIVE_KEY);
  } catch {
    return null;
  }
}

/** Libellé court de l'avancement d'un projet (barre latérale). */
export function stepLabel(p: Project): string {
  const s = p.state;
  if (!s.videoId) return s.keepPeople ? "Mêmes personnes, choisir la vidéo" : "Choisir la vidéo";
  return ["Vidéo", "Choix du passage", "Choix des visages", "Rendu"][s.step ?? 0] ?? "Vidéo";
}

/**
 * Projets et projet actif. L'état du projet actif vit ici (réactif) et part au serveur un instant après chaque
 * changement : on peut passer d'un projet à l'autre, fermer l'onglet, ouvrir un autre PC, rien n'est perdu.
 */
export function useProjects() {
  const qc = useQueryClient();
  const list = useQuery({ queryKey: ["projects"], queryFn: () => api.projects(), refetchInterval: 4000 });
  const [activeId, setActiveId] = useState<string | null>(storedActive);
  const [state, setState] = useState<ProjectState>(EMPTY_STATE);
  const [loadedId, setLoadedId] = useState<string | null>(null);
  const pending = useRef<{ id: string; state: ProjectState } | null>(null);
  const timer = useRef<number | null>(null);
  const creating = useRef(false);

  const flush = useCallback(() => {
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = null;
    const p = pending.current;
    pending.current = null;
    if (p) {
      api
        .updateProject(p.id, { state: p.state })
        .then((proj) => qc.setQueryData<Project[]>(["projects"], (old) => old?.map((x) => (x.id === proj.id ? proj : x))))
        .catch(() => undefined);
    }
  }, [qc]);

  // Enregistrement avant de quitter la page.
  useEffect(() => {
    window.addEventListener("beforeunload", flush);
    return () => window.removeEventListener("beforeunload", flush);
  }, [flush]);

  // Premier lancement : un projet (repris de l'ancienne session s'il y en avait une), sinon le projet mémorisé.
  useEffect(() => {
    if (!list.data || creating.current) return;
    if (activeId && list.data.some((p) => p.id === activeId)) return;
    if (list.data.length) {
      setActiveId(list.data[0].id);
      return;
    }
    creating.current = true;
    const legacy = legacySession();
    api
      .createProject(legacy?.videoId ? { name: "Ma création", state: { ...legacy } } : {})
      .then((p) => {
        qc.setQueryData<Project[]>(["projects"], [p]);
        setActiveId(p.id);
        try {
          localStorage.removeItem(LEGACY_KEY);
        } catch {
          /* rien */
        }
      })
      .finally(() => (creating.current = false));
  }, [list.data, activeId, qc]);

  // Projet actif changé : son état est chargé une fois (les rafraîchissements de la liste ne l'écrasent pas).
  useEffect(() => {
    if (!activeId || loadedId === activeId) return;
    const p = list.data?.find((x) => x.id === activeId);
    if (!p) return;
    setState(normalize(p.state));
    setLoadedId(activeId);
    try {
      localStorage.setItem(ACTIVE_KEY, activeId);
    } catch {
      /* rien */
    }
  }, [activeId, loadedId, list.data]);

  const patch = useCallback(
    (p: Partial<ProjectState>) => {
      setState((prev) => {
        const next = { ...prev, ...p };
        if (loadedId) {
          pending.current = { id: loadedId, state: next };
          if (timer.current) window.clearTimeout(timer.current);
          timer.current = window.setTimeout(flush, 400);
        }
        return next;
      });
    },
    [loadedId, flush],
  );

  const open = useCallback(
    (id: string, then?: Partial<ProjectState>) => {
      flush();
      const p = qc.getQueryData<Project[]>(["projects"])?.find((x) => x.id === id);
      if (p) {
        const next = { ...normalize(p.state), ...(then ?? {}) };
        setState(next);
        setLoadedId(id);
        if (then) api.updateProject(id, { state: next }).catch(() => undefined);
      } else {
        setLoadedId(null);
      }
      setActiveId(id);
      try {
        localStorage.setItem(ACTIVE_KEY, id);
      } catch {
        /* rien */
      }
    },
    [flush, qc],
  );

  /** Ajoute un projet à la liste (créé ou dupliqué côté serveur) et l'ouvre. */
  const adopt = useCallback(
    (p: Project) => {
      qc.setQueryData<Project[]>(["projects"], (old) => [p, ...(old ?? []).filter((x) => x.id !== p.id)]);
      open(p.id);
    },
    [open, qc],
  );

  const create = useCallback(
    async (body: { name?: string; state?: Partial<ProjectState> } = {}) => {
      flush();
      const p = await api.createProject(body);
      adopt(p);
      return p;
    },
    [adopt, flush],
  );

  const duplicate = useCallback(
    async (id: string, mode: "same" | "new_video") => {
      flush();
      const p = await api.duplicateProject(id, mode);
      adopt(p);
      return p;
    },
    [adopt, flush],
  );

  const active = list.data?.find((p) => p.id === activeId) ?? null;
  return {
    projects: list.data ?? [],
    loading: list.isLoading,
    error: list.error,
    active,
    activeId: loadedId,
    state,
    patch,
    open,
    create,
    duplicate,
    flush,
  };
}
