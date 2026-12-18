import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, post, videoPath } from "./api";
import type {
  IngestResponse,
  SearchMode,
  SearchResponse,
  Video,
  VideoRef,
} from "./api";
import { errorMessage } from "./format";
import { defaultFilters, Header } from "./Header";
import { Icon } from "./Icon";
import { Ingest } from "./Ingest";
import { useJobProgress } from "./jobs";
import { Library, Results } from "./Library";
import type { SearchResults } from "./Library";
import { Studio } from "./Studio";
import type { Selection, StudioPreferences } from "./Studio";

const emptyLibrary: Video[] = [];

export function App() {
  const [library, setLibrary] = useState<Video[]>();
  const videos = library ?? emptyLibrary;
  const titles = useMemo(
    () => new Map(videos.map(({ id, title }) => [id, title || id])),
    [videos],
  );
  const [filters, setFilters] = useState(defaultFilters);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [ingestOpen, setIngestOpen] = useState(false);
  const [results, setResults] = useState<SearchResults>();
  const [searching, setSearching] = useState(false);
  const [selection, setSelection] = useState<Selection>();
  const [preferences, setPreferences] = useState<StudioPreferences>({
    provider: "auto",
    excludeSameVideo: false,
  });
  const [notice, setNotice] = useState<{ message: string; success: boolean }>();
  const queryRef = useRef<HTMLInputElement>(null);
  const libraryRequest = useRef<AbortController | null>(null);
  const searchRequest = useRef<AbortController | null>(null);

  const notify = useCallback((message: string, success = false) => {
    setNotice(message ? { message, success } : undefined);
  }, []);

  useEffect(() => {
    if (!notice?.success) return;
    const timeout = window.setTimeout(() => setNotice(undefined), 4500);
    return () => window.clearTimeout(timeout);
  }, [notice]);

  const refreshLibrary = useCallback(async () => {
    libraryRequest.current?.abort();
    const controller = new AbortController();
    libraryRequest.current = controller;
    try {
      const list = await api<Video[]>("/videos", { signal: controller.signal });
      if (controller.signal.aborted) return;
      setLibrary(list);
      setFilters((current) =>
        current.videoId &&
        !list.some(
          (video) => video.id === current.videoId && video.status === "ready",
        )
          ? { ...current, videoId: "" }
          : current,
      );
    } catch (error) {
      if (!controller.signal.aborted) notify(errorMessage(error));
    }
  }, [notify]);

  useEffect(() => {
    void refreshLibrary();
    return () => {
      libraryRequest.current?.abort();
      searchRequest.current?.abort();
    };
  }, [refreshLibrary]);

  const jobs = useJobProgress(notify, refreshLibrary);

  function scopeTo(id: string) {
    setFilters((current) => ({
      ...current,
      videoId: videos.some(
        (video) => video.id === id && video.status === "ready",
      )
        ? id
        : "",
    }));
    setFiltersOpen(true);
    queryRef.current?.focus();
    queryRef.current?.select();
  }

  function openVideo(video: VideoRef, time?: number) {
    setSelection({ video, time });
  }

  async function deleteVideo(video: Video) {
    await api(videoPath(video.id), { method: "DELETE" });
    setSelection((current) =>
      current?.video.id === video.id ? undefined : current,
    );
    notify(`"${video.title || video.id}" removido da biblioteca.`, true);
    await refreshLibrary();
  }

  function uploaded(response: IngestResponse) {
    if (response.deduplicated)
      notify("Este vídeo já estava na biblioteca.", true);
    if (response.job_id) jobs.track(response.job_id);
    void refreshLibrary();
  }

  async function search(query: string, mode: SearchMode) {
    if (!query || searchRequest.current) return;
    const controller = new AbortController();
    searchRequest.current = controller;
    const scopedVideo = filters.videoId;
    const objectClasses = filters.objects
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    setSearching(true);
    try {
      const response = await post<SearchResponse>(
        "/search",
        {
          query,
          mode,
          top_k: filters.topK,
          video_ids: scopedVideo ? [scopedVideo] : undefined,
          object_classes: objectClasses.length ? objectClasses : undefined,
        },
        controller.signal,
      );
      if (!controller.signal.aborted)
        setResults({ response, scopedVideo, objectClasses });
    } catch (error) {
      if (!controller.signal.aborted) notify(errorMessage(error));
    } finally {
      if (searchRequest.current === controller) {
        searchRequest.current = null;
        setSearching(false);
      }
    }
  }

  function clearResults() {
    searchRequest.current?.abort();
    searchRequest.current = null;
    setSearching(false);
    setResults(undefined);
    if (queryRef.current) {
      queryRef.current.value = "";
      queryRef.current.focus();
    }
  }

  return (
    <>
      <a className="skip-link" href="#main-content">
        Ir para o conteúdo principal
      </a>
      <Header
        queryRef={queryRef}
        filters={filters}
        setFilters={setFilters}
        filtersOpen={filtersOpen}
        setFiltersOpen={setFiltersOpen}
        videos={videos}
        ingestOpen={ingestOpen}
        toggleIngest={() => setIngestOpen(!ingestOpen)}
        searching={searching}
        search={search}
      />
      <main id="main-content" className="workspace">
        <h1 className="sr-only">
          Ctrl+F para Vídeos — Busca semântica e inspeção local
        </h1>
        {jobs.banner}
        <Ingest
          open={ingestOpen}
          close={() => setIngestOpen(false)}
          uploaded={uploaded}
          notify={notify}
        />
        {selection && (
          <Studio
            key={selection.video.id}
            selection={selection}
            titles={titles}
            openVideo={openVideo}
            close={() => setSelection(undefined)}
            scopeTo={scopeTo}
            preferences={preferences}
            setPreferences={setPreferences}
            notify={notify}
            trackJob={jobs.track}
          />
        )}
        {results && (
          <Results
            results={results}
            titles={titles}
            clear={clearResults}
            openVideo={openVideo}
          />
        )}
        <Library
          videos={videos}
          loaded={library !== undefined}
          openVideo={openVideo}
          scopeTo={scopeTo}
          deleteVideo={deleteVideo}
          addVideo={() => setIngestOpen(true)}
        />
      </main>
      {notice && (
        <div
          id="notice"
          role="alert"
          className={`notice${notice.success ? " ok" : ""}`}
        >
          <span id="notice-text">{notice.message}</span>
          <button
            id="notice-close"
            className="icon-btn btn-xs"
            type="button"
            aria-label="Fechar aviso"
            onClick={() => notify("")}
          >
            <Icon name="close" size={14} />
          </button>
        </div>
      )}
    </>
  );
}
