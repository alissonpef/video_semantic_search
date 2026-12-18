import { useEffect, useRef, useState } from "react";
import { api, videoPath } from "./api";
import type { Scene, SearchResponse, Video, VideoRef } from "./api";
import { errorMessage, formatTime } from "./format";
import { modeLabels } from "./Header";
import { Icon } from "./Icon";

export type OpenVideo = (video: VideoRef, time?: number) => void;

const statusLabels = {
  ready: "Pronto",
  indexing: "Indexando",
  pending: "Na fila",
  failed: "Falhou",
};
const statusFilters = {
  all: "Todos",
  ready: "Prontos",
  indexing: "Em andamento",
  failed: "Com falha",
};
const modalityLabels = {
  visual: { label: "Visual", className: "mod-visual" },
  speech_sem: { label: "Fala semântica", className: "mod-speech" },
  speech_bm25: { label: "Fala exata", className: "mod-speech" },
};

interface LibraryProps {
  videos: Video[];
  loaded: boolean;
  openVideo: OpenVideo;
  scopeTo: (id: string) => void;
  deleteVideo: (video: Video) => Promise<void>;
  addVideo: () => void;
}

export function Library({
  videos,
  loaded,
  openVideo,
  scopeTo,
  deleteVideo,
  addVideo,
}: LibraryProps) {
  const [filter, setFilter] = useState<keyof typeof statusFilters>("all");
  const filtered = videos.filter(
    ({ status }) =>
      filter === "all" ||
      status === filter ||
      (filter === "indexing" && status === "pending"),
  );

  return (
    <section
      id="library-section"
      className="content-section"
      aria-label="Biblioteca de vídeos"
    >
      <div className="section-head">
        <div className="section-title-row">
          <h2>Biblioteca</h2>
          <span id="library-count" className="count-pill">
            {videos.length}
          </span>
        </div>
        <div className="section-controls">
          <div
            className="filter-pills"
            role="group"
            aria-label="Filtrar biblioteca por status"
          >
            {(Object.keys(statusFilters) as (keyof typeof statusFilters)[]).map(
              (status) => (
                <button
                  key={status}
                  className={`pill-btn${status === filter ? " active" : ""}`}
                  type="button"
                  data-status={status}
                  aria-pressed={status === filter}
                  onClick={() => setFilter(status)}
                >
                  {statusFilters[status]}
                </button>
              ),
            )}
          </div>
        </div>
      </div>
      <ul id="library" className="cards library-grid">
        {filtered.map((video) => (
          <VideoCard
            key={video.id}
            video={video}
            openVideo={openVideo}
            scopeTo={scopeTo}
            deleteVideo={deleteVideo}
          />
        ))}
      </ul>
      {loaded && filtered.length === 0 && (
        <div id="library-empty" className="empty-state">
          <div className="empty-icon">
            <Icon name="film" size={28} />
          </div>
          <h3 id="library-empty-title">
            {videos.length
              ? "Nenhum vídeo neste filtro"
              : "Sua biblioteca está vazia"}
          </h3>
          {videos.length ? (
            <p id="library-empty-desc">
              Selecione outro filtro para ver mais vídeos.
            </p>
          ) : (
            <>
              <p id="library-empty-desc">
                Envie um arquivo <code>.mp4</code>, <code>.mov</code> ou{" "}
                <code>.mkv</code> para buscar cenas por imagem ou fala, gerar
                capítulos automáticos e identificar objetos por clique.
              </p>
              <button
                id="empty-add-video"
                className="btn btn-primary"
                type="button"
                onClick={addVideo}
              >
                Adicionar primeiro vídeo
              </button>
            </>
          )}
        </div>
      )}
    </section>
  );
}

function VideoCard({
  video,
  openVideo,
  scopeTo,
  deleteVideo,
}: Pick<LibraryProps, "openVideo" | "scopeTo" | "deleteVideo"> & {
  video: Video;
}) {
  const { id, status } = video;
  const title = video.title || id;
  const ready = status === "ready";
  const [thumbnail, setThumbnail] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);
  const metadata = [
    video.width && video.height ? `${video.height}p` : "",
    `${video.n_scenes} cenas`,
    `${video.n_segments} falas`,
  ];

  useEffect(() => {
    if (!ready) return;
    const request = new AbortController();
    api<Scene[]>(`${videoPath(id)}/scenes`, { signal: request.signal })
      .then((scenes) => setThumbnail(scenes[0]?.thumbnail_url ?? null))
      .catch(() => {});
    return () => request.abort();
  }, [id, ready]);

  async function remove() {
    if (deleting) return;
    setDeleting(true);
    setDeleteError("");
    try {
      await deleteVideo(video);
      dialog.current?.close();
    } catch (error) {
      setDeleteError(errorMessage(error));
    } finally {
      setDeleting(false);
    }
  }

  return (
    <li className="card">
      {ready ? (
        <CardMedia
          title={title}
          thumb={thumbnail}
          time={video.duration_s || undefined}
          open={() => openVideo(video)}
        />
      ) : (
        <div className="card-media non-clickable">
          <div className="thumb-fallback">
            <Icon name="film" size={24} />
            <span>{statusLabels[status]}</span>
          </div>
          {video.duration_s ? (
            <span className="duration-pill">
              {formatTime(video.duration_s)}
            </span>
          ) : null}
          <span className={`tag media-status ${status}`}>
            {statusLabels[status]}
          </span>
        </div>
      )}
      <div className="body">
        <span className="title" title={title}>
          {title}
        </span>
        <span className="meta">{metadata.filter(Boolean).join(" · ")}</span>
        <div className="actions">
          <div className="card-action-group">
            {ready ? (
              <>
                <button
                  className="btn btn-secondary btn-xs"
                  type="button"
                  onClick={() => openVideo(video)}
                >
                  Abrir
                </button>
                <button
                  className="btn btn-ghost btn-xs"
                  type="button"
                  title={`Buscar apenas em ${title}`}
                  onClick={() => scopeTo(id)}
                >
                  <Icon name="search" size={13} />
                  Buscar
                </button>
              </>
            ) : (
              <span className={`tag ${status}`}>{statusLabels[status]}</span>
            )}
          </div>
          <button
            className="btn btn-danger-ghost btn-xs"
            type="button"
            title={`Excluir ${title}`}
            disabled={deleting}
            onClick={() => dialog.current?.showModal()}
          >
            <Icon name="trash" size={13} />
            Excluir
          </button>
        </div>
      </div>
      <dialog
        ref={dialog}
        className="delete-dialog"
        aria-labelledby={`delete-title-${id}`}
        onClose={() => setDeleteError("")}
        aria-describedby={`delete-description-${id}`}
        onCancel={(event) => {
          if (deleting) event.preventDefault();
        }}
      >
        <div className="delete-dialog-content">
          <span className="delete-dialog-icon" aria-hidden="true">
            <Icon name="trash" size={21} />
          </span>
          <h2 id={`delete-title-${id}`}>Excluir vídeo?</h2>
          <p
            id={`delete-description-${id}`}
            className="delete-dialog-description"
          >
            O vídeo <strong>{title}</strong> e seus dados de indexação serão
            removidos da biblioteca. Esta ação não pode ser desfeita.
          </p>
          {deleteError && (
            <p className="delete-dialog-error" role="alert">
              {deleteError}
            </p>
          )}
          <div className="delete-dialog-actions">
            <button
              className="btn btn-secondary"
              type="button"
              autoFocus
              disabled={deleting}
              onClick={() => dialog.current?.close()}
            >
              Cancelar
            </button>
            <button
              className="btn delete-dialog-confirm"
              type="button"
              disabled={deleting}
              onClick={remove}
            >
              <Icon name="trash" size={15} />
              {deleting ? "Excluindo…" : "Excluir vídeo"}
            </button>
          </div>
        </div>
      </dialog>
    </li>
  );
}

function CardMedia({
  title,
  thumb,
  time,
  open,
  hit = false,
}: {
  title: string;
  thumb: string | null;
  time?: number;
  open: () => void;
  hit?: boolean;
}) {
  const label =
    hit && time !== undefined ? `${title} em ${formatTime(time)}` : title;
  return (
    <button
      className="card-media"
      type="button"
      aria-label={`Abrir ${label}`}
      onClick={open}
    >
      {thumb ? (
        <img className="thumb" src={thumb} alt={label} loading="lazy" />
      ) : (
        <span className="thumb-fallback">
          <Icon name="film" size={24} />
        </span>
      )}
      <span className="play-overlay">
        <span className="play-badge">
          <Icon name="play" size={18} />
        </span>
      </span>
      {time !== undefined && (
        <span className={`duration-pill${hit ? " hit-time" : ""}`}>
          {formatTime(time)}
        </span>
      )}
    </button>
  );
}

export interface SearchResults {
  response: SearchResponse;
  scopedVideo: string;
  objectClasses: string[];
}

export function Results({
  results,
  titles,
  clear,
  openVideo,
}: {
  results: SearchResults;
  titles: ReadonlyMap<string, string>;
  clear: () => void;
  openVideo: OpenVideo;
}) {
  const { response, scopedVideo, objectClasses } = results;
  const { hits, mode, latency_ms: latency, degraded } = response;
  const section = useRef<HTMLElement>(null);
  useEffect(() => {
    section.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [results]);

  return (
    <section
      id="results-section"
      className="content-section"
      aria-label="Resultados da busca"
      ref={section}
    >
      <div className="section-head">
        <div className="section-title-row">
          <h2>Resultados</h2>
          <span id="results-meta" className="meta-line">
            {hits.length} {hits.length === 1 ? "resultado" : "resultados"} ·{" "}
            {modeLabels[mode]} · {Math.round(latency)} ms
            {degraded.length > 0 && ` · parcial (${degraded.join("; ")})`}
          </span>
        </div>
        <div className="section-controls">
          <div id="results-chips" className="active-chips">
            {scopedVideo && (
              <span className="chip">
                Vídeo: {titles.get(scopedVideo) || scopedVideo}
              </span>
            )}
            {objectClasses.length > 0 && (
              <span className="chip">Objetos: {objectClasses.join(", ")}</span>
            )}
          </div>
          <button
            id="results-clear"
            className="btn btn-ghost btn-sm"
            type="button"
            onClick={clear}
          >
            Limpar busca
          </button>
        </div>
      </div>
      <ul id="results" className="cards results-grid">
        {hits.map((hit) => {
          const title =
            hit.video_title || titles.get(hit.video_id) || hit.video_id;
          const open = () => openVideo({ id: hit.video_id, title }, hit.t_best);
          return (
            <li key={hit.rank} className="card">
              <CardMedia
                title={title}
                thumb={hit.thumbnail_url}
                time={hit.t_best}
                open={open}
                hit
              />
              <div className="body">
                <span className="title" title={title}>
                  {title}
                </span>
                <span className="meta timecode">
                  Trecho {formatTime(hit.t_start)}–{formatTime(hit.t_end)}
                </span>
                <div className="tags-row">
                  {hit.modalities.map((mode) => (
                    <span
                      key={mode}
                      className={`tag ${modalityLabels[mode].className}`}
                    >
                      {modalityLabels[mode].label}
                    </span>
                  ))}
                </div>
                {hit.transcript_snippet && (
                  <p className="snippet">“{hit.transcript_snippet}”</p>
                )}
                <div className="actions">
                  <span className="meta mono-meta">#{hit.rank}</span>
                  <button
                    className="btn btn-secondary btn-xs"
                    type="button"
                    onClick={open}
                  >
                    <Icon name="play" size={12} />
                    Ir para {formatTime(hit.t_best)}
                  </button>
                </div>
              </div>
            </li>
          );
        })}
        {hits.length === 0 && (
          <li className="empty-state">
            <h3>Nenhum momento encontrado</h3>
            <p>
              Tente termos mais diretos, alterne o modo de busca entre Híbrido,
              Visual e Fala ou remova filtros ativos.
            </p>
          </li>
        )}
      </ul>
    </section>
  );
}
