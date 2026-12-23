import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "motion/react";
import { Copy, RefreshCw, Smartphone, Wifi, X } from "lucide-react";
import type { ReactNode } from "react";
import { useEffect, useRef, useState } from "react";
import { api, type Video } from "../lib/api";
import { Button, Notice } from "./ui";

type Props =
  | { kind: "video"; onVideo: (v: Video) => void; size?: "sm" | "md" }
  | { kind: "photos"; onVideo?: never; size?: "sm" | "md" };

/** « Depuis le téléphone » : QR code à scanner avec l'iPhone (AirDrop ne va pas vers un PC Windows). Le téléphone
 *  ouvre une page d'envoi sur le Wi-Fi ; ce qui arrive est repris ici tout seul. */
export function PhoneSendButton(props: Props) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button variant="secondary" size={props.size ?? "md"} onClick={() => setOpen(true)} icon={<Smartphone className="size-4" />}>
        Depuis le téléphone
      </Button>
      <PhoneSendDialog open={open} onClose={() => setOpen(false)} {...props} />
    </>
  );
}

function PhoneSendDialog({ open, onClose, kind, onVideo }: Props & { open: boolean; onClose: () => void }) {
  const qc = useQueryClient();
  const link = useQuery({ queryKey: ["phone-link"], queryFn: api.phoneLink, enabled: open, staleTime: 0 });
  const reset = useMutation({ mutationFn: api.resetPhoneLink, onSuccess: (d) => qc.setQueryData(["phone-link"], d) });
  const [copied, setCopied] = useState(false);

  // Vidéo : la première qui apparaît après l'ouverture est celle du téléphone, on la reprend à l'étape Vidéo.
  const known = useRef<Set<string> | null>(null);
  const videos = useQuery({ queryKey: ["videos"], queryFn: api.videos, enabled: open && kind === "video", refetchInterval: open ? 2000 : false });
  useEffect(() => {
    if (!open) {
      known.current = null;
      return;
    }
    if (kind !== "video" || !videos.data) return;
    if (!known.current) {
      known.current = new Set(videos.data.map((v) => v.id));
      return;
    }
    const fresh = videos.data.find((v) => !known.current!.has(v.id));
    if (fresh) {
      onVideo?.(fresh);
      onClose();
    }
  }, [open, kind, videos.data, onVideo, onClose]);

  // Photos : la bibliothèque se met à jour pendant que le téléphone envoie.
  useEffect(() => {
    if (!open || kind !== "photos") return;
    const id = setInterval(() => {
      qc.invalidateQueries({ queryKey: ["people"] });
      qc.invalidateQueries({ queryKey: ["people-pending"] });
    }, 2500);
    return () => clearInterval(id);
  }, [open, kind, qc]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const d = link.data;
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-[70] flex items-center justify-center bg-black/60 p-4" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
          <motion.div
            role="dialog"
            aria-label="Envoyer depuis le téléphone"
            className="w-full max-w-md rounded-2xl bg-surface p-5 shadow-2xl ring-1 ring-line"
            initial={{ scale: 0.97, y: 8 }}
            animate={{ scale: 1, y: 0 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between">
              <h2 className="flex items-center gap-2 font-medium">
                <Smartphone className="size-4.5 text-accent" /> {kind === "video" ? "Une vidéo du téléphone" : "Des photos du téléphone"}
              </h2>
              <button onClick={onClose} aria-label="Fermer" className="text-muted hover:text-fg">
                <X className="size-4" />
              </button>
            </div>

            {link.error && <Notice tone="danger">{link.error.message}</Notice>}
            {d && !d.enabled && <Notice tone="info">Envoi depuis le téléphone désactivé (config.yaml, section phone).</Notice>}
            {d && d.enabled && !d.url && <Notice tone="warn">Ce PC n'est connecté à aucun réseau : branche-le au Wi-Fi de la maison, puis rouvre cette fenêtre.</Notice>}
            {d && d.enabled && d.url && !d.running && (
              <Notice tone="warn" className="mb-4">
                Le serveur du téléphone n'a pas démarré (port {d.port} déjà pris, ou API lancée sans lui). Relance l'API.
              </Notice>
            )}

            {d?.url && d.qr && (
              <>
                <div className="flex flex-col items-center gap-4">
                  {/* Image entière, jamais recadrée : marge blanche comprise, indispensable à la lecture par l'iPhone. */}
                  <img src={d.qr} alt="QR code d'envoi depuis le téléphone" className="block size-64 max-w-full rounded-xl bg-white object-contain [image-rendering:pixelated]" />
                  <ol className="w-full list-decimal space-y-2 pl-5 text-[13px] text-muted">
                    <li>
                      Ouvre l'<span className="text-fg">appareil photo</span> de l'iPhone et vise le QR code.
                    </li>
                    <li>Touche le lien qui apparaît : une page s'ouvre dans Safari.</li>
                    <li>
                      {kind === "video" ? (
                        <>
                          <span className="text-fg">Choisir une vidéo</span> → Photothèque. Elle arrive ici toute seule.
                        </>
                      ) : (
                        <>
                          Coche l'accord, puis <span className="text-fg">Choisir des photos</span>. Elles se rangent dans la bibliothèque.
                        </>
                      )}
                    </li>
                  </ol>
                </div>
                <div className="mt-4 flex items-center gap-2 rounded-xl bg-bg px-3 py-2 ring-1 ring-line">
                  <Wifi className="size-3.5 shrink-0 text-faint" />
                  <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-muted">{d.url}</span>
                  <button
                    onClick={() => {
                      navigator.clipboard?.writeText(d.url!);
                      setCopied(true);
                      setTimeout(() => setCopied(false), 1500);
                    }}
                    className="text-[11px] text-muted hover:text-fg"
                    aria-label="Copier le lien"
                  >
                    {copied ? "Copié" : <Copy className="size-3.5" />}
                  </button>
                </div>
                <p className="mt-3 text-[12px] text-faint">
                  Le téléphone doit être sur le <span className="text-muted">même Wi-Fi</span> que ce PC. La page ne fait que recevoir : elle ne montre rien de ce qui est sur le PC.
                  {kind === "video" && " En attente de la vidéo…"}
                </p>
                <div className="mt-3 flex justify-end">
                  <Button variant="ghost" size="sm" loading={reset.isPending} onClick={() => reset.mutate()} icon={<RefreshCw className="size-3.5" />}>
                    Nouveau QR code
                  </Button>
                </div>
              </>
            )}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

/** « Sur l'iPhone » : le résultat d'un rendu à ouvrir sur le téléphone (QR code), pour l'y regarder et l'enregistrer
 *  dans Photos. Équivalent d'AirDrop, qui ne part pas d'un PC Windows. */
export function SendToPhoneButton({ jobId, size = "lg" }: { jobId: string; size?: "md" | "lg" }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button variant="secondary" size={size} onClick={() => setOpen(true)} icon={<Smartphone className="size-4" />}>
        Sur l'iPhone
      </Button>
      <SendToPhoneDialog jobId={jobId} open={open} onClose={() => setOpen(false)} />
    </>
  );
}

function SendToPhoneDialog({ jobId, open, onClose }: { jobId: string; open: boolean; onClose: () => void }) {
  const link = useQuery({ queryKey: ["phone-job-link", jobId], queryFn: () => api.phoneJobLink(jobId), enabled: open, staleTime: 0 });
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);
  const d = link.data;
  return (
    <Dialog open={open} onClose={onClose} title="Envoyer sur l'iPhone">
      {link.error && <Notice tone="danger">{link.error.message}</Notice>}
      {d && !d.enabled && <Notice tone="info">Échanges avec le téléphone désactivés (config.yaml, section phone).</Notice>}
      {d && d.enabled && !d.url && <Notice tone="warn">Ce PC n'est connecté à aucun réseau : branche-le au Wi-Fi de la maison, puis rouvre cette fenêtre.</Notice>}
      {d && d.enabled && d.url && !d.running && (
        <Notice tone="warn" className="mb-4">
          Le serveur du téléphone n'a pas démarré (port {d.port} déjà pris, ou API lancée sans lui). Relance l'API.
        </Notice>
      )}
      {d?.url && d.qr && (
        <div className="flex flex-col items-center gap-4">
          <img src={d.qr} alt="QR code du rendu" className="block size-64 max-w-full rounded-xl bg-white object-contain [image-rendering:pixelated]" />
          <ol className="w-full list-decimal space-y-2 pl-5 text-[13px] text-muted">
            <li>
              Vise le QR code avec l'<span className="text-fg">appareil photo</span> de l'iPhone, puis touche le lien.
            </li>
            <li>
              La vidéo s'ouvre dans Safari : <span className="text-fg">Télécharger sur l'iPhone</span>.
            </li>
            <li>
              Dans <span className="text-fg">Fichiers → Téléchargements</span> : Partager → <span className="text-fg">Enregistrer la vidéo</span> (ou AirDrop vers un autre appareil Apple).
            </li>
          </ol>
          <p className="text-[12px] text-faint">Même Wi-Fi que ce PC. Ce lien n'ouvre que cette vidéo ; « Nouveau QR code » (envoi depuis le téléphone) les coupe tous.</p>
        </div>
      )}
    </Dialog>
  );
}

function Dialog({ open, onClose, title, children }: { open: boolean; onClose: () => void; title: string; children: ReactNode }) {
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-[70] flex items-center justify-center bg-black/60 p-4" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
          <motion.div
            role="dialog"
            aria-label={title}
            className="w-full max-w-md rounded-2xl bg-surface p-5 shadow-2xl ring-1 ring-line"
            initial={{ scale: 0.97, y: 8 }}
            animate={{ scale: 1, y: 0 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between">
              <h2 className="flex items-center gap-2 font-medium">
                <Smartphone className="size-4.5 text-accent" /> {title}
              </h2>
              <button onClick={onClose} aria-label="Fermer" className="text-muted hover:text-fg">
                <X className="size-4" />
              </button>
            </div>
            {children}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
