import { useEffect, useEffectEvent, useRef, useState } from "react";
import { api, post, videoPath } from "./api";
import type {
  Chapter,
  Provider,
  Scene,
  Segment,
  SimilarResponse,
  Track,
  Video,
  VideoRef,
} from "./api";
import { errorMessage, formatTime, includesTime } from "./format";
import type { Notify } from "./format";
import { Icon } from "./Icon";
import { IdentifyPanel, useIdentify } from "./Identify";
import type { OpenVideo } from "./Library";
import {
  ChapterList,
  ChapterStrip,
  Scenes,
  SimilarPanel,
  TracksTimeline,
  Transcript,
} from "./StudioPanels";

const tabs = {
  transcript: "Transcrição",
  chapters: "Capítulos",
  identify: "Identificar",
  similar: "Similares",
};
type Tab = keyof typeof tabs;

export interface Selection {
  video: VideoRef;
  time?: number;
}

interface StudioProps {
  selection: Selection;
  titles: ReadonlyMap<string, string>;
  openVideo: OpenVideo;
  close: () => void;
  scopeTo: (id: string) => void;
  preferences: StudioPreferences;
  setPreferences: (preferences: StudioPreferences) => void;
  notify: Notify;
  trackJob: (id: string, onComplete?: () => void) => void;
}

export interface StudioPreferences {
  provider: Provider;
  excludeSameVideo: boolean;
}

export function Studio({
  selection,
  titles,
  openVideo,
  close,
  scopeTo,
  preferences,
  setPreferences,
  notify,
  trackJob,
}: StudioProps) {
  const { id, title } = selection.video;
  const path = videoPath(id);
  const player = useRef<HTMLVideoElement>(null);
  const section = useRef<HTMLElement>(null);
  const pendingSeek = useRef<{ time: number; play: boolean } | null>(null);
  const [video, setVideo] = useState<Video>();
  const [scenes, setScenes] = useState<Scene[]>([]);
  const [segments, setSegments] = useState<Segment[]>([]);
  const [chapters, setChapters] = useState<Chapter[]>([]);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [time, setTime] = useState(0);
  const [tab, setTab] = useState<Tab>("transcript");
  const [chapterVersion, setChapterVersion] = useState(0);
  const [regenerating, setRegenerating] = useState(false);
  const [similar, setSimilar] = useState<SimilarResponse>();
  const [findingSimilar, setFindingSimilar] = useState(false);
  const actions = useRef<AbortController | null>(null);
  const { provider, excludeSameVideo } = preferences;
  const identify = useIdentify(
    player,
    id,
    provider,
    (provider) => setPreferences({ ...preferences, provider }),
    () => setTab("identify"),
    notify,
  );

  useEffect(() => {
    section.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    const request = new AbortController();
    actions.current = request;
    const options = { signal: request.signal };
    api<Video>(path, options)
      .then(setVideo)
      .catch(() => {});
    api<Scene[]>(`${path}/scenes`, options)
      .then(setScenes)
      .catch(() => {});
    api<Segment[]>(`${path}/transcript`, options)
      .then(setSegments)
      .catch(() => {});
    api<Track[]>(`${path}/tracks`, options)
      .then(setTracks)
      .catch(() => {});
    return () => request.abort();
  }, [path]);

  useEffect(() => {
    const request = new AbortController();
    api<{ chapters: Chapter[] }>(`${path}/chapters`, { signal: request.signal })
      .then((response) => setChapters(response.chapters))
      .catch(() => {});
    return () => request.abort();
  }, [path, chapterVersion]);

  function seek(position: number, play = false) {
    const video = player.current;
    if (!video) return;
    if (video.readyState === 0) {
      pendingSeek.current = { time: position, play };
      return;
    }
    video.currentTime = position;
    setTime(video.currentTime);
    if (play) void video.play().catch(() => {});
  }

  useEffect(() => {
    if (selection.time !== undefined) seek(selection.time, true);
  }, [selection]);

  function loadedMetadata() {
    const target = pendingSeek.current;
    if (target) {
      pendingSeek.current = null;
      seek(target.time, target.play);
    }
  }

  const handleShortcut = useEffectEvent((event: KeyboardEvent) => {
    const target = event.target;
    if (
      event.defaultPrevented ||
      event.ctrlKey ||
      event.metaKey ||
      event.altKey ||
      (target instanceof HTMLElement &&
        target.matches("input, textarea, select, [contenteditable]"))
    )
      return;
    const media = player.current;
    if (!media) return;

    const key = event.key.toLowerCase();
    switch (key) {
      case "escape":
        if (identify.active) identify.toggle(false);
        return;
      case "i":
        identify.toggle(!identify.active);
        break;
      case "k":
      case " ":
        if (
          key === " " &&
          target instanceof HTMLElement &&
          target.closest("button, a")
        )
          return;
        if (media.paused) void media.play().catch(() => {});
        else media.pause();
        break;
      case "j":
        seek(Math.max(0, media.currentTime - 5));
        break;
      case "l":
        seek(Math.min(media.duration || Infinity, media.currentTime + 5));
        break;
      default:
        return;
    }
    event.preventDefault();
  });

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      handleShortcut(event);
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, []);

  async function regenerate() {
    const signal = actions.current?.signal;
    setRegenerating(true);
    try {
      const response = await api<{ job_id: string }>(
        `${path}/chapters:regenerate`,
        { method: "POST" },
      );
      notify("Regeneração de capítulos iniciada.", true);
      trackJob(response.job_id, () => {
        if (!signal?.aborted) setChapterVersion((version) => version + 1);
      });
    } catch (error) {
      if (!signal?.aborted) notify(errorMessage(error));
    } finally {
      if (!signal?.aborted) setRegenerating(false);
    }
  }

  async function findSimilar() {
    const signal = actions.current?.signal;
    setFindingSimilar(true);
    try {
      const response = await post<SimilarResponse>(
        "/similar",
        {
          video_id: id,
          t: player.current?.currentTime ?? 0,
          top_k: 8,
          exclude_same_video: excludeSameVideo,
        },
        signal,
      );
      if (signal?.aborted) return;
      setSimilar(response);
      setTab("similar");
    } catch (error) {
      if (!signal?.aborted) notify(errorMessage(error));
    } finally {
      if (!signal?.aborted) setFindingSimilar(false);
    }
  }

  const activeChapter = chapters.find((chapter, index) =>
    includesTime(chapter, time, index === chapters.length - 1),
  );
  const counts = {
    transcript: segments.length,
    chapters: chapters.length,
    identify: undefined,
    similar: similar?.hits.length,
  };
  const duration =
    video?.duration_s ||
    tracks.reduce((end, track) => Math.max(end, track.t_end), 0);
  const metadata =
    video &&
    [
      video.duration_s && formatTime(video.duration_s),
      video.width && video.height && `${video.width}×${video.height}`,
      video.fps && `${Math.round(video.fps)} fps`,
      `${video.n_scenes} cenas`,
      `${video.n_segments} falas`,
    ]
      .filter(Boolean)
      .join(" · ");

  return (
    <section
      id="player-section"
      className="studio"
      aria-label="Estúdio de reprodução e inspeção"
      ref={section}
    >
      <div className="studio-head">
        <div className="studio-title-group">
          <h2 id="player-title">{title || id}</h2>
          <p id="player-meta" className="meta-line">
            {metadata}
          </p>
        </div>
        <div className="studio-head-actions">
          <button
            id="player-search-this"
            className="btn btn-secondary btn-sm"
            type="button"
            onClick={() => scopeTo(id)}
          >
            <Icon name="search" size={14} />
            <span>Buscar neste vídeo</span>
          </button>
          <button
            id="player-close"
            className="icon-btn"
            type="button"
            aria-label="Fechar player"
            title="Fechar player"
            onClick={close}
          >
            <Icon name="close" />
          </button>
        </div>
      </div>
      <div className="studio-grid">
        <div className="studio-stage">
          <div id="player-wrap" className="player-wrap">
            <video
              id="player"
              controls
              preload="metadata"
              ref={player}
              src={`${path}/stream`}
              onLoadedMetadata={loadedMetadata}
              onTimeUpdate={(event) => setTime(event.currentTarget.currentTime)}
              onPlay={() => {
                if (identify.active) identify.toggle(false);
              }}
            />
            {identify.overlay}
          </div>
          <ChapterStrip
            chapters={chapters}
            active={activeChapter}
            seek={seek}
          />
          <div
            id="player-tools"
            className="player-toolbar"
            aria-label="Ferramentas do player"
          >
            {identify.tools}
            <div className="tool-group">
              <button
                id="similar-button"
                className="btn btn-secondary btn-sm"
                type="button"
                disabled={findingSimilar}
                onClick={findSimilar}
              >
                <Icon name="layers" size={14} />
                Cenas semelhantes
              </button>
              <label className="check similar-exclude">
                <input
                  id="similar-exclude"
                  type="checkbox"
                  checked={excludeSameVideo}
                  onChange={(event) =>
                    setPreferences({
                      ...preferences,
                      excludeSameVideo: event.target.checked,
                    })
                  }
                />
                Excluir este vídeo
              </label>
            </div>
          </div>
          <TracksTimeline
            tracks={tracks}
            time={time}
            duration={duration}
            seek={seek}
          />
          <Scenes scenes={scenes} time={time} seek={seek} />
        </div>
        <aside className="studio-inspector" aria-label="Inspetor do vídeo">
          <div
            className="inspector-tabs"
            role="tablist"
            aria-label="Inspetor do vídeo"
          >
            {(Object.keys(tabs) as Tab[]).map((name) => {
              const count = counts[name];
              return (
                <button
                  key={name}
                  id={`tab-btn-${name}`}
                  className={`inspector-tab${tab === name ? " active" : ""}`}
                  type="button"
                  role="tab"
                  aria-selected={tab === name}
                  aria-controls={`panel-${name}`}
                  onClick={() => setTab(name)}
                >
                  <span>{tabs[name]}</span>
                  {name === "identify" ? (
                    <span
                      id="badge-identify"
                      className="tab-dot"
                      hidden={!identify.result}
                    />
                  ) : (
                    <span
                      id={`badge-${name}`}
                      className="tab-count"
                      hidden={
                        count === undefined ||
                        (name !== "similar" && count === 0)
                      }
                    >
                      {count}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          <div
            id="panel-transcript"
            className="inspector-pane"
            role="tabpanel"
            aria-labelledby="tab-btn-transcript"
            hidden={tab !== "transcript"}
          >
            <Transcript segments={segments} time={time} seek={seek} />
          </div>
          <div
            id="panel-chapters"
            className="inspector-pane"
            role="tabpanel"
            aria-labelledby="tab-btn-chapters"
            hidden={tab !== "chapters"}
          >
            <ChapterList
              chapters={chapters}
              active={activeChapter}
              seek={seek}
              regenerate={regenerate}
              regenerating={regenerating}
            />
          </div>
          <div
            id="panel-identify"
            className="inspector-pane"
            role="tabpanel"
            aria-labelledby="tab-btn-identify"
            hidden={tab !== "identify"}
          >
            <IdentifyPanel result={identify.result} notify={notify} />
          </div>
          <div
            id="panel-similar"
            className="inspector-pane"
            role="tabpanel"
            aria-labelledby="tab-btn-similar"
            hidden={tab !== "similar"}
          >
            <SimilarPanel
              result={similar}
              titles={titles}
              openVideo={openVideo}
            />
          </div>
        </aside>
      </div>
    </section>
  );
}
