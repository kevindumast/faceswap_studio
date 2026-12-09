import { useQuery } from "@tanstack/react-query";
import { Activity, Cpu, Gauge, HardDrive, MemoryStick } from "lucide-react";
import type { ReactNode } from "react";
import { api, type Job, type MetricPoint, type WanProgress } from "../lib/api";
import { clockAt, duration } from "../lib/time";
import { Card, cx } from "./ui";

/** Cockpit de suivi d'un rendu : génération bloc par bloc (Wan sur ce PC) et état de la machine en temps réel. */
export function Cockpit({ job }: { job: Job }) {
  const onPc = job.params.engine === "local";
  const wan = useQuery({
    queryKey: ["wan", job.id],
    queryFn: () => api.wanProgress(job.id),
    enabled: onPc,
    refetchInterval: 2000,
  });
  const metrics = useQuery({
    queryKey: ["metrics"],
    queryFn: () => api.systemMetrics(Date.now() / 1000 - 300),
    refetchInterval: 2000,
  });
  const points = metrics.data?.points ?? [];
  return (
    <Card className="mt-5 p-5 sm:p-6">
      <div className="mb-4 flex items-center gap-2 text-[13px] font-medium tracking-wide text-muted uppercase">
        <Gauge className="size-4" /> Cockpit
      </div>
      {onPc && wan.data && <WanPanel w={wan.data} />}
      <div className={cx("grid gap-3 sm:grid-cols-2 lg:grid-cols-4", onPc && wan.data && "mt-6")}>
        <MetricTile icon={<Cpu className="size-4" />} label="Processeur" points={points} pick={(p) => p.cpu} max={100} unit="%" />
        <MetricTile icon={<Activity className="size-4" />} label="Carte graphique" points={points} pick={(p) => p.gpu} max={100} unit="%" />
        <MetricTile
          icon={<MemoryStick className="size-4" />}
          label="Mémoire de la carte"
          points={points}
          pick={(p) => p.gpu_mem}
          max={metrics.data?.ram_total ?? 64}
          unit="Go"
          hint="partagée avec le PC"
        />
        <MetricTile
          icon={<HardDrive className="size-4" />}
          label="Mémoire engagée"
          points={points}
          pick={(p) => p.commit}
          max={points.at(-1)?.commit_limit || 80}
          unit="Go"
          hint={points.length ? `RAM ${points.at(-1)!.ram.toFixed(0)}/${metrics.data!.ram_total.toFixed(0)} Go` : undefined}
          warnAt={0.9}
        />
      </div>
    </Card>
  );
}

function WanPanel({ w }: { w: WanProgress }) {
  const total = w.blocks_total;
  const done = new Set(w.blocks.map((b) => b.index));
  const current = total ? Array.from({ length: total }, (_, i) => i).find((i) => !done.has(i)) : undefined;
  const stepFrac = w.step && w.phase === "échantillonnage" ? w.step.done / w.step.total : w.phase.startsWith("décodage") ? 1 : 0;
  const left = total != null ? total - done.size : null;
  const perBlock = w.block_mean_s;
  const inBlock = w.step?.s_per_it && w.step.done < w.step.total ? (w.step.total - w.step.done) * w.step.s_per_it + 30 : 0;
  const finish = left != null && perBlock ? Date.now() / 1000 + Math.max(0, left - 1) * perBlock + (left ? inBlock || perBlock / 2 : 0) : null;
  const byIndex = new Map(w.blocks.map((b) => [b.index, b]));
  const tone = w.phase.startsWith("erreur") ? "text-danger" : w.phase === "échantillonnage" ? "text-accent" : "text-warn";
  return (
    <div>
      <div className="flex flex-wrap items-baseline gap-x-6 gap-y-2">
        <div className="text-lg font-medium">
          Bloc {current != null ? current + 1 : total ?? "—"}
          <span className="text-muted">/{total ?? "—"}</span>
          {w.step && current != null && (
            <span className="ml-3 font-mono text-sm text-muted tabular">
              étape {w.step.done}/{w.step.total}
            </span>
          )}
        </div>
        <span className={cx("flex items-center gap-1.5 text-[13px]", tone)}>
          <span className="size-1.5 animate-pulse rounded-full bg-current" /> {w.phase}
        </span>
        <div className="ml-auto flex gap-6 text-[13px]">
          <Mini label="Par étape" value={w.step?.s_per_it ? `${Math.round(w.step.s_per_it)} s` : "—"} />
          <Mini label="Par bloc" value={perBlock ? duration(perBlock) : "—"} />
          <Mini label="Fin estimée" value={finish ? clockAt(finish).replace("vers ", "") : "—"} />
        </div>
      </div>
      {total != null && (
        <div className="mt-4 grid gap-1.5" style={{ gridTemplateColumns: `repeat(${Math.min(total, 26)}, minmax(0, 1fr))` }}>
          {Array.from({ length: total }, (_, i) => {
            const b = byIndex.get(i);
            const active = i === current;
            return (
              <div
                key={i}
                title={b ? `Bloc ${i + 1} : ${b.seconds ? duration(b.seconds) : "fait"}` : active ? `Bloc ${i + 1} en cours` : `Bloc ${i + 1}`}
                className={cx(
                  "relative h-9 overflow-hidden rounded-md text-center font-mono text-[10px] leading-9 tabular",
                  b ? "bg-accent-soft text-accent" : active ? "bg-overlay text-fg ring-1 ring-accent/50" : "bg-overlay/60 text-faint",
                )}
              >
                {active && <div className="absolute inset-y-0 left-0 bg-accent/25 transition-all duration-700" style={{ width: `${stepFrac * 100}%` }} />}
                <span className="relative">{b?.seconds ? `${Math.round(b.seconds / 60)}′` : i + 1}</span>
              </div>
            );
          })}
        </div>
      )}
      <p className="mt-2 text-[12px] text-faint">
        Chaque bloc = 2,6 s de vidéo, {w.steps} étapes de calcul puis décodage. Durée de chaque bloc fini indiquée en minutes.
      </p>
    </div>
  );
}

function Mini({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-faint">{label}</div>
      <div className="font-mono tabular">{value}</div>
    </div>
  );
}

function MetricTile({
  icon,
  label,
  points,
  pick,
  max,
  unit,
  hint,
  warnAt = 0.95,
}: {
  icon: ReactNode;
  label: string;
  points: MetricPoint[];
  pick: (p: MetricPoint) => number;
  max: number;
  unit: string;
  hint?: string;
  warnAt?: number;
}) {
  const values = points.map(pick);
  const last = values.at(-1);
  const ratio = last != null && max ? last / max : 0;
  const warn = ratio >= warnAt;
  const color = warn ? "var(--color-warn)" : "var(--color-accent)";
  const W = 200;
  const H = 44;
  const path = values.length > 1
    ? values.map((v, i) => `${(i / (values.length - 1)) * W},${H - Math.min(1, v / max) * (H - 2) - 1}`).join(" ")
    : "";
  return (
    <div className="rounded-xl bg-raised p-3 ring-1 ring-line">
      <div className="flex items-center gap-1.5 text-[12px] text-muted">
        {icon} {label}
      </div>
      <div className="mt-1 flex items-baseline gap-1">
        <span className={cx("font-mono text-2xl tabular", warn && "text-warn")}>
          {last == null ? "—" : unit === "%" ? Math.round(last) : last.toFixed(1)}
        </span>
        <span className="text-[12px] text-muted">
          {unit}
          {unit !== "%" && ` / ${max.toFixed(0)}`}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="mt-1 h-11 w-full">
        {path && (
          <>
            <polygon points={`0,${H} ${path} ${W},${H}`} fill={color} opacity={0.12} />
            <polyline points={path} fill="none" stroke={color} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
          </>
        )}
      </svg>
      <div className="text-[11px] text-faint">{hint ?? "5 dernières minutes"}</div>
    </div>
  );
}
