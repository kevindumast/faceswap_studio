import type { Box, Mapping, PassageScan, Person, Target } from "./api";

// Une couleur et une lettre par personne de la vidéo (A, B, C… dans l'ordre où elles ont été ajoutées),
// reprises partout : photos, cadres sur la vidéo, associations, récapitulatif.
const COLORS = ["#c8ff3d", "#4de1ff", "#ff7ad9", "#b69bff", "#ffd166", "#7dffb3"];
const NEUTRAL = "#9a9aa6";

export type PersonStyle = { color: string; letter: string; index: number };

export function styleAt(index: number): PersonStyle {
  if (index < 0) return { color: NEUTRAL, letter: "–", index };
  return { color: COLORS[index % COLORS.length], letter: String.fromCharCode(65 + (index % 26)), index };
}

/** Style d'une personne (par son id) selon sa place dans la vidéo. */
export function styleOf(persons: Person[], pid: string | null | undefined): PersonStyle {
  return styleAt(pid ? persons.findIndex((p) => p.id === pid) : -1);
}

export function sameBox(a: Box, b: Box): boolean {
  return a.every((v, i) => Math.abs(v - b[i]) < 1e-4);
}

function iou(a: Box, b: Box): number {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

/**
 * Index de la personne du passage correspondant à une association (ou -1).
 * Après « Plus d'images », la meilleure apparition d'une personne peut changer : on la retrouve alors par ses
 * autres apparitions (les images déjà analysées le restent).
 */
export function faceIndex(scan: PassageScan, m: Target): number {
  const exact = scan.faces.findIndex((f) => Math.abs(f.t - m.t) < 0.01 && sameBox(f.box, m.box));
  if (exact >= 0) return exact;
  return scan.faces.findIndex((f) => f.seen_at?.some((a) => Math.abs(a.t - m.t) < 0.01 && iou(a.box, m.box) > 0.5) ?? false);
}

/**
 * Réconcilie les associations avec les personnes trouvées dans le passage et celles choisies pour la vidéo :
 * - garde les choix encore valides (y compris « ne pas remplacer »), rattachés à la meilleure apparition du visage ;
 * - donne chaque personne pas encore utilisée au prochain visage libre, du plus grand au plus petit,
 *   en sautant les visages secondaires (minorFaces : public, arrière-plan, doublon probable).
 */
/** Visages secondaires du passage : petits par rapport au plus grand (public, arrière-plan, icônes d'une capture
 *  d'écran), vus une seule fois sans être grands, ou sans doute le profil d'un autre. Rangés à part dans la liste et
 *  jamais associés par « Auto ». Un visage ajouté à la main n'est jamais secondaire. */
export const MINOR_HEIGHT = 0.35; // moins de 35 % de la hauteur du plus grand visage
export const MINOR_HEIGHT_ONCE = 0.6; // vu sur une seule image : moins de 60 %

export function minorFaces(scan: PassageScan): Set<number> {
  const tallest = Math.max(0, ...scan.faces.map((f) => f.height_px));
  const minor = new Set<number>();
  scan.faces.forEach((f, i) => {
    if (f.manual || !tallest) return;
    const rel = f.height_px / tallest;
    if (f.maybe_same !== null || rel < MINOR_HEIGHT || (f.seen <= 1 && rel < MINOR_HEIGHT_ONCE)) minor.add(i);
  });
  return minor;
}

export function reconcile(mappings: Mapping[], scan: PassageScan, persons: Person[]): Mapping[] {
  const known = new Set(persons.map((p) => p.id));
  const kept: Mapping[] = [];
  const takenFaces = new Set<number>();
  for (const m of mappings) {
    const i = faceIndex(scan, m);
    if (i < 0 || takenFaces.has(i) || (m.person !== null && !known.has(m.person))) continue;
    kept.push({ t: scan.faces[i].t, box: scan.faces[i].box, person: m.person }); // suit la meilleure apparition
    takenFaces.add(i);
  }
  const used = new Set(kept.map((m) => m.person));
  const free = persons.filter((p) => !used.has(p.id));
  // Les plus grands visages d'abord : ce sont les protagonistes (un petit visage vu partout est le public).
  const minor = minorFaces(scan);
  scan.faces
    .map((f, i) => ({ f, i }))
    .filter(({ i }) => !minor.has(i))
    .sort((a, b) => b.f.height_px - a.f.height_px)
    .forEach(({ f, i }) => {
      if (takenFaces.has(i) || !free.length) return;
      kept.push({ t: f.t, box: f.box, person: free.shift()!.id });
    });
  return kept;
}

export function mappingsEqual(a: Mapping[], b: Mapping[]): boolean {
  return a.length === b.length && a.every((m, i) => m.person === b[i].person && Math.abs(m.t - b[i].t) < 1e-6 && sameBox(m.box, b[i].box));
}
