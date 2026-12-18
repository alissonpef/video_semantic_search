import { useMemo, useState } from "react";
import type { Chapter, Scene, Segment, SimilarResponse, Track } from "./api";
import { formatTime, includesTime, percent } from "./format";
import type { OpenVideo } from "./Library";

export type Seek = (time: number, play?: boolean) => void;

export function Scenes({
  scenes,
  time,
  seek,
}: {
  scenes: Scene[];
  time: number;
  seek: Seek;
}) {
  if (!scenes.length) return null;
  return (
    <div id="scenes-wrap" className="scenes-panel">
      <div className="subpanel-head">
        <h3>
          Cenas{" "}
          <span id="scenes-count" className="count-pill">
            {scenes.length}
          </span>
        </h3>
        <span className="shortcut-hint" aria-hidden="true">
          <kbd>Espaço</kbd> pausar · <kbd>J</kbd>/<kbd>L</kbd> ±5s ·{" "}
          <kbd>I</kbd> identificar
        </span>
      </div>
      <div id="scenes" className="strip" aria-label="Cenas">
        {scenes.map((scene, index) => (
          <button
            key={scene.idx}
            type="button"
            className={
              includesTime(scene, time, index === scenes.length - 1)
                ? "active"
                : ""
            }
            title={`Cena ${scene.idx + 1} — ir para ${formatTime(scene.t_start)}`}
            onClick={() => seek(scene.t_start)}
          >
            {scene.thumbnail_url ? (
              <img
                src={scene.thumbnail_url}
                alt={`Cena ${scene.idx + 1}`}
                loading="lazy"
              />
            ) : (
              <div className="strip-placeholder" />
            )}
            <span>{formatTime(scene.t_start)}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

export function Transcript({
  segments,
  time,
  seek,
}: {
  segments: Segment[];
  time: number;
  seek: Seek;
}) {
  const [filter, setFilter] = useState("");
  const visible = useMemo(() => {
    const query = filter.trim().toLowerCase();
    return segments
      .map((segment, index) => ({ segment, index }))
      .filter(({ segment }) => segment.text.toLowerCase().includes(query));
  }, [segments, filter]);

  return (
    <div id="transcript-box" className="transcript-box">
      <div className="transcript-filter-wrap">
        <input
          id="transcript-filter"
          type="search"
          placeholder="Filtrar falas neste vídeo…"
          aria-label="Filtrar transcrição"
          autoComplete="off"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
        />
      </div>
      <ol id="transcript" className="transcript-list">
        {visible.map(({ segment, index }) => (
          <li key={index}>
            <button
              type="button"
              className={`transcript-item${includesTime(segment, time) ? " active" : ""}`}
              onClick={() => seek(segment.t_start, true)}
            >
              <span className="transcript-time">
                {formatTime(segment.t_start)}
              </span>
              <span className="transcript-text">{segment.text}</span>
            </button>
          </li>
        ))}
      </ol>
      {visible.length === 0 && (
        <p id="transcript-empty" className="pane-empty">
          {segments.length
            ? "Nenhuma fala corresponde ao filtro."
            : "Nenhuma fala indexada para este vídeo."}
        </p>
      )}
    </div>
  );
}

export function ChapterStrip({
  chapters,
  active,
  seek,
}: {
  chapters: Chapter[];
  active?: Chapter;
  seek: Seek;
}) {
  if (!chapters.length) return null;
  const total = Math.max(
    0.001,
    chapters[chapters.length - 1].t_end - chapters[0].t_start,
  );
  return (
    <div id="chapters-strip-wrap" className="chapters-strip-wrap">
      <div id="chapters-bar" aria-label="Capítulos">
        {chapters.map((chapter) => (
          <button
            key={chapter.idx}
            type="button"
            className={`chapter-seg${chapter === active ? " active" : ""}`}
            style={{
              width: `${((chapter.t_end - chapter.t_start) / total) * 100}%`,
            }}
            title={`${chapter.title} (${formatTime(chapter.t_start)}–${formatTime(chapter.t_end)})${chapter.summary ? `\n${chapter.summary}` : ""}`}
            aria-label={`Capítulo ${chapter.idx + 1}: ${chapter.title}`}
            onClick={() => seek(chapter.t_start)}
          >
            <span>{chapter.title}</span>
          </button>
        ))}
      </div>
      <div className="chapter-readout">
        <span id="chapter-current" className="chapter-current">
          {active
            ? `Capítulo ${active.idx + 1}: ${active.title} (${formatTime(active.t_start)}–${formatTime(active.t_end)})`
            : `${chapters.length} capítulos disponíveis`}
        </span>
      </div>
    </div>
  );
}

export function ChapterList({
  chapters,
  active,
  seek,
  regenerating,
  regenerate,
}: {
  chapters: Chapter[];
  active?: Chapter;
  seek: Seek;
  regenerating: boolean;
  regenerate: () => void;
}) {
  return (
    <>
      <div className="pane-head">
        <span className="meta-line">Clique em um capítulo para pular</span>
        <button
          id="chapters-regen"
          className="btn btn-ghost btn-xs"
          type="button"
          disabled={regenerating}
          onClick={regenerate}
        >
          Regenerar
        </button>
      </div>
      <ol id="chapters-list" className="chapters-list">
        {chapters.map((chapter) => (
          <li key={chapter.idx}>
            <button
              type="button"
              className={`chapter-row${chapter === active ? " active" : ""}`}
              onClick={() => seek(chapter.t_start, true)}
            >
              <span className="chapter-row-top">
                <span className="chapter-row-title">
                  {chapter.idx + 1}. {chapter.title}
                </span>
                <span className="chapter-row-time">
                  {formatTime(chapter.t_start)}
                </span>
              </span>
              {chapter.summary && (
                <span className="chapter-row-summary">{chapter.summary}</span>
              )}
            </button>
          </li>
        ))}
      </ol>
      {chapters.length === 0 && (
        <p id="chapters-empty" className="pane-empty">
          Nenhum capítulo disponível para este vídeo.
        </p>
      )}
    </>
  );
}

export function TracksTimeline({
  tracks,
  duration,
  time,
  seek,
}: {
  tracks: Track[];
  duration: number;
  time: number;
  seek: Seek;
}) {
  const [filter, setFilter] = useState("");
  const groups = useMemo(() => {
    const grouped = new Map<string, Track[]>();
    for (const track of tracks) {
      const group = grouped.get(track.cls);
      if (group) group.push(track);
      else grouped.set(track.cls, [track]);
    }
    return [...grouped].sort(([a], [b]) => a.localeCompare(b));
  }, [tracks]);
  if (!tracks.length || duration <= 0) return null;

  return (
    <div
      id="objects-timeline"
      className="tracks-panel"
      aria-label="Linha do tempo de objetos"
    >
      <div className="obj-head">
        <span className="obj-head-title">
          Objetos rastreados<span className="count-pill">{tracks.length}</span>
        </span>
        <select
          className="obj-filter"
          aria-label="Filtrar objetos por classe"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
        >
          <option value="">Todas as classes ({groups.length})</option>
          {groups.map(([name, group]) => (
            <option key={name} value={name}>
              {name} ({group.length})
            </option>
          ))}
        </select>
      </div>
      <div className="obj-rows">
        {groups
          .filter(([name]) => !filter || name === filter)
          .map(([name, group]) => (
            <div key={name} className="obj-row">
              <span className="obj-label" title={name}>
                {name}
              </span>
              <div className="obj-lane">
                <span
                  className="obj-playhead"
                  style={{ left: `${percent(time / duration)}%` }}
                />
                {group.map((track) => {
                  const label = `${name} #${track.track_id}: ${formatTime(track.t_start)}–${formatTime(track.t_end)}`;
                  return (
                    <button
                      key={track.track_id}
                      className="obj-bar"
                      type="button"
                      title={label}
                      aria-label={label}
                      style={{
                        left: `${(track.t_start / duration) * 100}%`,
                        width: `${Math.max(0.8, ((track.t_end - track.t_start) / duration) * 100)}%`,
                      }}
                      onClick={() =>
                        seek(track.best_frame_t ?? track.t_start, true)
                      }
                    />
                  );
                })}
              </div>
            </div>
          ))}
      </div>
    </div>
  );
}

export function SimilarPanel({
  result,
  titles,
  openVideo,
}: {
  result?: SimilarResponse;
  titles: ReadonlyMap<string, string>;
  openVideo: OpenVideo;
}) {
  if (!result) {
    return (
      <div id="similar-empty" className="pane-empty">
        <p>
          Pause ou navegue até um momento do vídeo e clique em{" "}
          <strong>Cenas semelhantes</strong> para comparar com toda a
          biblioteca.
        </p>
      </div>
    );
  }
  return (
    <div id="similar-results">
      <p className="similar-heading">
        Semelhantes à cena {formatTime(result.query_scene.t_start)}–
        {formatTime(result.query_scene.t_end)}
      </p>
      <ul className="similar-cards">
        {result.hits.map((hit) => {
          const title = titles.get(hit.video_id) || hit.video_id;
          const score = Math.round(percent(hit.similarity));
          return (
            <li key={`${hit.video_id}-${hit.scene_idx}`}>
              <button
                className="similar-item"
                type="button"
                onClick={() =>
                  openVideo({ id: hit.video_id, title }, hit.t_best)
                }
              >
                <span className="similar-thumb-wrap">
                  {hit.thumbnail_url && (
                    <img
                      src={hit.thumbnail_url}
                      alt={`${title} em ${formatTime(hit.t_best)}`}
                      loading="lazy"
                    />
                  )}
                  <span className="duration-pill">
                    {formatTime(hit.t_best)}
                  </span>
                </span>
                <span className="similar-info">
                  <span className="similar-title" title={title}>
                    {title}
                  </span>
                  <span className="meta timecode">
                    Cena {hit.scene_idx + 1} · {formatTime(hit.t_start)}–
                    {formatTime(hit.t_end)}
                  </span>
                  <span className="similar-score-row">
                    <span className="similar-bar">
                      <span style={{ width: `${score}%` }} />
                    </span>
                    <span className="meta mono-meta">{score}%</span>
                  </span>
                </span>
              </button>
            </li>
          );
        })}
        {result.hits.length === 0 && (
          <li className="pane-empty">Nenhuma cena semelhante encontrada.</li>
        )}
      </ul>
    </div>
  );
}
