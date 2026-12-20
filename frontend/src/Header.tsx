import { useEffect, useRef, useState } from "react";
import type { FormEvent, RefObject } from "react";
import type { Health, SearchMode, Video } from "./api";
import { Icon } from "./Icon";
import { t } from "./locale";

export const modeLabels: Record<SearchMode, string> = t.modes;

export interface Filters {
  videoId: string;
  objects: string;
  topK: number;
}

export const defaultFilters: Filters = { videoId: "", objects: "", topK: 10 };

interface HeaderProps {
  queryRef: RefObject<HTMLInputElement | null>;
  filters: Filters;
  setFilters: (filters: Filters) => void;
  filtersOpen: boolean;
  setFiltersOpen: (open: boolean) => void;
  videos: Video[];
  ingestOpen: boolean;
  toggleIngest: () => void;
  searching: boolean;
  search: (query: string, mode: SearchMode) => void;
}

export function Header(props: HeaderProps) {
  const {
    queryRef,
    filters,
    setFilters,
    filtersOpen,
    setFiltersOpen,
    videos,
    ingestOpen,
    toggleIngest,
    searching,
    search,
  } = props;
  const filterCount =
    Number(Boolean(filters.videoId)) +
    Number(Boolean(filters.objects.trim())) +
    Number(filters.topK !== 10);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const values = new FormData(event.currentTarget);
    search(
      String(values.get("query")).trim(),
      values.get("mode") as SearchMode,
    );
  }

  useEffect(() => {
    function focusSearch(event: KeyboardEvent) {
      const typing =
        event.target instanceof HTMLElement &&
        event.target.matches("input, textarea, select, [contenteditable]");
      const shortcut =
        (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k";
      if (shortcut || (!typing && event.key === "/")) {
        event.preventDefault();
        queryRef.current?.focus();
        if (shortcut) queryRef.current?.select();
      }
    }
    document.addEventListener("keydown", focusSearch);
    return () => document.removeEventListener("keydown", focusSearch);
  }, [queryRef]);

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <a
          id="brand-home"
          className="brand"
          href="#library-section"
          aria-label={t.header.homeAria}
          onClick={(event) => {
            event.preventDefault();
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
        >
          <span className="brand-mark">
            <Icon name="film" size={18} />
          </span>
          <span className="brand-text">
            <span className="brand-name">Ctrl+F</span>
            <span className="brand-scope">{t.header.brandScope}</span>
          </span>
        </a>
        <form
          id="search-form"
          className="search-capsule"
          role="search"
          onSubmit={submit}
        >
          <span className="search-icon">
            <Icon name="search" />
          </span>
          <input
            id="query"
            name="query"
            ref={queryRef}
            type="search"
            placeholder={t.header.queryPlaceholder}
            aria-label={t.header.queryAria}
            maxLength={300}
            autoComplete="off"
            required
          />
          <kbd className="kbd-hint" aria-hidden="true">
            Ctrl+K
          </kbd>
          <span className="capsule-divider" aria-hidden="true" />
          <select id="mode" name="mode" aria-label={t.header.modeAria}>
            {Object.entries(modeLabels).map(([mode, label]) => (
              <option key={mode} value={mode}>
                {label}
              </option>
            ))}
          </select>
          <button
            id="search-filters-toggle"
            className="icon-btn subtle"
            type="button"
            aria-expanded={filtersOpen}
            aria-controls="search-filters-bar"
            aria-label={t.header.filtersLabel}
            title={t.header.filtersLabel}
            onClick={() => setFiltersOpen(!filtersOpen)}
          >
            <Icon name="filter" />
            <span
              id="search-filters-badge"
              className="dot-count"
              hidden={!filterCount}
            >
              {filterCount}
            </span>
          </button>
          <button
            id="search-submit"
            className="btn btn-primary search-btn"
            type="submit"
            disabled={searching}
          >
            {t.header.searchButton}
          </button>
        </form>
        <div className="topbar-actions">
          <button
            id="toggle-ingest"
            className="btn btn-secondary"
            type="button"
            aria-expanded={ingestOpen}
            aria-controls="ingest-panel"
            onClick={toggleIngest}
          >
            <Icon name="plus" size={15} />
            <span>{t.header.addButton}</span>
          </button>
          <ThemeToggle />
          <HealthStatus />
        </div>
      </div>
      <div
        id="search-filters-bar"
        className="filters-bar"
        hidden={!filtersOpen}
      >
        <div className="filters-bar-inner">
          <label className="inline-field">
            <span>{t.header.videoScope}</span>
            <select
              id="filter-video"
              value={filters.videoId}
              onChange={(event) =>
                setFilters({ ...filters, videoId: event.target.value })
              }
            >
              <option value="">{t.header.entireLibrary}</option>
              {videos
                .filter((video) => video.status === "ready")
                .map((video) => (
                  <option key={video.id} value={video.id}>
                    {video.title || video.id}
                  </option>
                ))}
            </select>
          </label>
          <label className="inline-field">
            <span>{t.header.filterByObject}</span>
            <input
              id="filter-objects"
              type="text"
              value={filters.objects}
              placeholder={t.header.filterObjectsPlaceholder}
              maxLength={120}
              autoComplete="off"
              onChange={(event) =>
                setFilters({ ...filters, objects: event.target.value })
              }
            />
          </label>
          <label className="inline-field narrow">
            <span>{t.header.resultsCount}</span>
            <select
              id="filter-topk"
              value={filters.topK}
              onChange={(event) =>
                setFilters({ ...filters, topK: Number(event.target.value) })
              }
            >
              {[10, 20, 30].map((count) => (
                <option key={count} value={count}>
                  {count}
                </option>
              ))}
            </select>
          </label>
          <button
            id="search-filters-reset"
            className="btn btn-ghost"
            type="button"
            onClick={() => setFilters(defaultFilters)}
          >
            {t.header.clearFilters}
          </button>
        </div>
      </div>
    </header>
  );
}

function ThemeToggle() {
  const [light, setLight] = useState(() => {
    try {
      return localStorage.getItem("ctrlf-theme") === "light";
    } catch {
      return false;
    }
  });

  useEffect(() => {
    if (light) document.documentElement.dataset.theme = "light";
    else delete document.documentElement.dataset.theme;
    try {
      localStorage.setItem("ctrlf-theme", light ? "light" : "dark");
    } catch {
      // O tema ainda funciona quando o armazenamento local está indisponível.
    }
  }, [light]);

  return (
    <button
      id="theme-toggle"
      className="icon-btn"
      type="button"
      aria-label={t.header.toggleThemeAria}
      title={light ? t.header.switchToDark : t.header.switchToLight}
      onClick={() => setLight(!light)}
    >
      <Icon name={light ? "moon" : "sun"} />
    </button>
  );
}

function HealthStatus() {
  const [health, setHealth] = useState<Health>();
  const [offline, setOffline] = useState(false);
  const [open, setOpen] = useState(false);
  const container = useRef<HTMLDivElement>(null);
  const deps = Object.entries(health?.deps ?? {});
  const ok = health?.status === "ok";

  useEffect(() => {
    const request = new AbortController();
    fetch("/health", { signal: request.signal })
      .then((response) => response.json())
      .then(setHealth)
      .catch(() => {
        if (!request.signal.aborted) setOffline(true);
      });
    return () => request.abort();
  }, []);

  useEffect(() => {
    if (!open) return;
    function closeOutside(event: MouseEvent) {
      if (
        event.target instanceof Node &&
        !container.current?.contains(event.target)
      )
        setOpen(false);
    }
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") setOpen(false);
    }
    document.addEventListener("click", closeOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("click", closeOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [open]);

  return (
    <div className="health-wrap" ref={container}>
      <button
        id="health"
        className={`health-pill ${ok ? "ok" : health || offline ? "bad" : ""}`}
        type="button"
        aria-expanded={open}
        aria-controls="health-popover"
        onClick={() => setOpen(!open)}
        title={
          deps.map(([key, status]) => `${key}: ${status}`).join("\n") ||
          t.header.depsFallback
        }
      >
        <span className="status-dot" aria-hidden="true" />
        <span id="health-label">
          {offline
            ? t.header.apiOffline
            : health
              ? ok
                ? t.header.localOk
                : t.header.degraded
              : t.header.checking}
        </span>
      </button>
      <div
        id="health-popover"
        className="popover"
        role="dialog"
        aria-label={t.header.depsAria}
        hidden={!open}
      >
        <div className="popover-head">
          <strong>{t.header.localState}</strong>
          <span id="health-profile" className="mono-meta">
            {health?.profile}
            {health?.fake_models && " · fake"}
          </span>
        </div>
        <dl id="health-deps" className="health-deps">
          {deps.map(([key, status]) => (
            <div key={key} className="health-dep-row">
              <dt>{key}</dt>
              <dd className={status.toLowerCase() === "ok" ? "ok" : "bad"}>
                {status}
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  );
}
