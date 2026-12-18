import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { JobDetails, JobEvent } from "./api";
import { errorMessage, percent } from "./format";
import type { Notify } from "./format";
import { Icon } from "./Icon";

const stageLabels: Record<string, string> = {
  queued: "Na fila",
  running: "Em andamento",
  download: "Baixando vídeo",
  probe: "Analisando mídia",
  scenes: "Detectando cenas",
  frames: "Extraindo quadros",
  visual_embed: "Indexando visual",
  transcribe: "Transcrevendo fala",
  speech_index: "Indexando fala",
  detect_track: "Rastreando objetos",
  chapters: "Gerando capítulos",
  finalize: "Finalizando",
  succeeded: "Concluído",
  failed: "Falhou",
  cancelled: "Cancelado",
};

interface JobState {
  id: string;
  event: JobEvent;
  done: boolean;
  retry: boolean;
}

const jobPath = (id: string) => `/jobs/${encodeURIComponent(id)}`;

export function useJobProgress(
  notify: Notify,
  refreshLibrary: () => Promise<void>,
) {
  const [job, setJob] = useState<JobState>();
  const [pending, setPending] = useState<EventSource>();
  const active = useRef<EventSource | null>(null);

  useEffect(
    () => () => {
      active.current?.close();
      active.current = null;
    },
    [],
  );

  function track(id: string, onComplete?: () => void) {
    active.current?.close();
    const source = new EventSource(`${jobPath(id)}/events`);
    active.current = source;
    setJob({
      id,
      event: { status: "queued", progress: 0 },
      done: false,
      retry: false,
    });

    source.addEventListener("progress", (message: MessageEvent<string>) => {
      if (active.current !== source) return;
      const event: JobEvent = JSON.parse(message.data);
      setJob({ id, event, done: false, retry: false });
    });

    source.addEventListener("done", async (message: MessageEvent<string>) => {
      source.close();
      if (active.current !== source) return;
      const event: JobEvent = JSON.parse(message.data);
      const succeeded = event.status === "succeeded";
      const label = stageLabels[event.status] || event.status;
      const terminal = {
        ...event,
        stage: event.status,
        message: succeeded ? "Processamento concluído." : `Job ${label}.`,
      };
      setJob({ id, event: terminal, done: true, retry: false });

      if (succeeded) {
        notify("Indexação concluída com sucesso.", true);
      } else {
        const details = await api<JobDetails>(jobPath(id)).catch(() => null);
        if (active.current !== source) return;
        const error = details?.error;
        const description = error
          ? `${error.code}: ${error.message}`
          : terminal.message;
        const retry =
          event.status === "failed" &&
          (!details || details.kind === "index_video");
        setJob(
          (current) =>
            current && {
              id,
              event: { ...terminal, message: description },
              done: true,
              retry,
            },
        );
        notify(description);
      }
      void refreshLibrary();
      onComplete?.();
    });
  }

  async function control(action: "cancel" | "retry") {
    if (!job || !active.current || pending === active.current) return;
    const source = active.current;
    setPending(source);
    try {
      await api(`${jobPath(job.id)}:${action}`, { method: "POST" });
      if (active.current !== source) return;
      if (action === "retry") {
        track(job.id);
        notify("Reindexação iniciada.", true);
      } else {
        notify("Cancelamento solicitado.", true);
      }
    } catch (error) {
      if (active.current === source) notify(errorMessage(error));
    } finally {
      setPending((current) => (current === source ? undefined : current));
    }
  }

  const banner = job && (
    <section
      id="progress"
      className="job-banner"
      aria-label="Progresso da indexação"
    >
      <JobBanner
        job={job}
        pending={pending !== undefined && pending === active.current}
        control={control}
        dismiss={() => setJob(undefined)}
      />
    </section>
  );
  return { track, banner };
}

function JobBanner({
  job,
  pending,
  control,
  dismiss,
}: {
  job: JobState;
  pending: boolean;
  control: (action: "cancel" | "retry") => void;
  dismiss: () => void;
}) {
  const { event, done, retry } = job;
  const progress = Math.round(percent(event.progress));
  const stage = event.stage || event.status;
  const tone = done ? (event.status === "succeeded" ? "ok" : "bad") : "";
  return (
    <>
      <div className="job-banner-top">
        <div className="job-banner-info">
          <span id="progress-stage" className={`job-stage-tag ${tone}`}>
            {stageLabels[stage] || stage}
          </span>
          <p id="progress-text" role="status" aria-live="polite">
            {event.message ||
              (event.status === "queued"
                ? "Aguardando worker local…"
                : "Processando vídeo…")}
          </p>
        </div>
        <div className="job-banner-actions">
          <span id="progress-pct" className="mono-metric">
            {progress}%
          </span>
          {retry && (
            <button
              id="job-retry"
              className="btn btn-secondary btn-sm"
              type="button"
              disabled={pending}
              onClick={() => control("retry")}
            >
              Tentar novamente
            </button>
          )}
          {!done && (
            <button
              id="job-cancel"
              className="btn btn-ghost btn-sm"
              type="button"
              disabled={pending}
              onClick={() => control("cancel")}
            >
              Cancelar
            </button>
          )}
          {done && (
            <button
              id="job-dismiss"
              className="icon-btn btn-sm"
              type="button"
              aria-label="Ocultar barra de progresso"
              onClick={dismiss}
            >
              <Icon name="close" size={14} />
            </button>
          )}
        </div>
      </div>
      <div
        id="progress-bar"
        className="bar"
        role="progressbar"
        aria-label="Progresso da indexação"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progress}
      >
        <div id="bar-fill" className={tone} style={{ width: `${progress}%` }} />
      </div>
    </>
  );
}
