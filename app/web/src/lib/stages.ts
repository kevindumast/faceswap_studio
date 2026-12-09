import type { Job } from "./api";

export type StageKey = "cut" | "wake" | "queue" | "gpu" | "swap" | "pose" | "mask" | "generate" | "face" | "assemble" | "fix" | "review" | "retry";

/**
 * Étape d'un rendu. Au niveau 4, chaque personne est un passage sur le Space : « generate@2/2 » = génération de la
 * 2e personne sur 2 (sans suffixe : une seule personne).
 */
export function parseStage(stage: Job["stage"]): { key: StageKey | null; pass: number; passes: number } {
  if (!stage) return { key: null, pass: 1, passes: 1 };
  const [key, rest] = stage.split("@");
  const [pass, passes] = rest ? rest.split("/").map(Number) : [1, 1];
  return { key: key as StageKey, pass: pass || 1, passes: passes || 1 };
}

/** Avancement global d'un rendu (0 à 1), toutes étapes confondues. */
export function jobProgress(j: Job): number {
  if (j.status === "queued") return 0;
  const frac = j.total ? j.done / j.total : 0;
  const { key, pass, passes } = parseStage(j.stage);
  const before = (pass - 1) / passes; // part déjà faite par les passages précédents (niveau 4, une personne chacun)
  switch (key) {
    case "cut":
      return 0.03;
    case "wake":
      return pass > 1 ? 0.07 + gpuShare(j) * before : 0.04;
    case "queue":
      return pass > 1 ? 0.07 + gpuShare(j) * before : 0.05;
    case "gpu":
      return pass > 1 ? 0.07 + gpuShare(j) * before : 0.06;
    case "swap":
      return j.params.use_gpu ? 0.07 + 0.88 * frac : 0.05 + 0.9 * frac;
    case "fix":
      return 0.02 + 0.97 * frac;
    case "pose":
    case "mask":
    case "generate":
    case "retry":
      return 0.07 + gpuShare(j) * (before + frac / passes); // progression du Space niveau 4, en ‰
    case "face":
      return 0.07 + gpuShare(j) + (0.95 - 0.07 - gpuShare(j)) * frac;
    case "assemble":
      return 0.97;
    default:
      return 0;
  }
}

/** Part de la barre pour les passages sur le Space (niveau 4) : un peu moins s'il reste le visage à refaire sur ce PC. */
function gpuShare(j: Job): number {
  return j.params.level === "character" && j.params.face_pass !== false ? 0.7 : 0.88;
}


/** Libellé court de l'étape en cours (file d'attente). */
export const STAGE_LABEL: Record<StageKey, string> = {
  cut: "Découpe",
  wake: "Réveil du Space",
  queue: "File du Space",
  gpu: "Attente d'un GPU",
  swap: "Remplacement",
  pose: "Squelette",
  mask: "Silhouette",
  generate: "Génération",
  face: "Visage net",
  assemble: "Assemblage",
  fix: "Corrections",
  review: "Vérification",
  retry: "Relance",
};
