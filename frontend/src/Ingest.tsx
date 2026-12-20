import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { api, post } from "./api";
import type { IngestResponse } from "./api";
import { errorMessage, formatBytes } from "./format";
import type { Notify } from "./format";
import { Icon } from "./Icon";
import { t } from "./locale";

export function Ingest({
  open,
  close,
  uploaded,
  notify,
}: {
  open: boolean;
  close: () => void;
  uploaded: (response: IngestResponse) => void;
  notify: Notify;
}) {
  const [youtubeEnabled, setYoutubeEnabled] = useState(false);
  const [youtube, setYoutube] = useState(false);
  const [file, setFile] = useState<File>();
  const [dragging, setDragging] = useState(false);
  const [cloud, setCloud] = useState(false);
  const [busy, setBusy] = useState(false);
  const panel = useRef<HTMLElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const request = new AbortController();
    api<{ youtube_enabled: boolean }>("/ui/config.json", {
      signal: request.signal,
    })
      .then((config) => setYoutubeEnabled(config.youtube_enabled))
      .catch(() => {});
    return () => request.abort();
  }, []);

  useEffect(() => {
    if (open)
      panel.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [open]);

  async function submit(
    event: FormEvent<HTMLFormElement>,
    request: (values: FormData) => Promise<IngestResponse>,
  ) {
    event.preventDefault();
    if (busy) return;
    const form = event.currentTarget;
    setBusy(true);
    notify("");
    try {
      const response = await request(new FormData(form));
      form.reset();
      if (form.id === "upload-form") {
        setFile(undefined);
        setCloud(false);
      }
      uploaded(response);
      close();
    } catch (error) {
      notify(errorMessage(error));
    } finally {
      setBusy(false);
    }
  }

  function upload(event: FormEvent<HTMLFormElement>) {
    return submit(event, (values) => {
      const title = String(values.get("title")).trim();
      const body = new FormData();
      if (file) body.set("file", file);
      body.set(
        "options",
        JSON.stringify({
          license: values.get("license"),
          cloud_vlm_allowed: cloud,
          title: title || undefined,
        }),
      );
      return api<IngestResponse>("/videos/upload", { method: "POST", body });
    });
  }

  function ingestYoutube(event: FormEvent<HTMLFormElement>) {
    return submit(event, (values) =>
      post<IngestResponse>("/videos/youtube", {
        url: String(values.get("url")).trim(),
        cloud_vlm_allowed: cloud,
      }),
    );
  }

  return (
    <section
      id="ingest-panel"
      className="panel ingest-panel"
      aria-label={t.ingest.sectionAria}
      hidden={!open}
      ref={panel}
    >
      <div className="panel-header">
        <div>
          <h2>{t.ingest.heading}</h2>
          <p className="panel-sub">{t.ingest.subtitle}</p>
        </div>
        <div className="panel-header-actions">
          <div
            id="ingest-tabs"
            className="segmented"
            role="tablist"
            aria-label={t.ingest.sourceAria}
            hidden={!youtubeEnabled}
          >
            <button
              id="tab-source-upload"
              className={`seg-btn${youtube ? "" : " active"}`}
              type="button"
              role="tab"
              aria-selected={!youtube}
              aria-controls="upload-form"
              onClick={() => setYoutube(false)}
            >
              {t.ingest.localFile}
            </button>
            <button
              id="tab-source-youtube"
              className={`seg-btn${youtube ? " active" : ""}`}
              type="button"
              role="tab"
              aria-selected={youtube}
              aria-controls="youtube-form"
              onClick={() => setYoutube(true)}
            >
              {t.ingest.youtube}
            </button>
          </div>
          <button
            id="close-ingest"
            className="icon-btn"
            type="button"
            aria-label={t.ingest.closeAria}
            onClick={close}
          >
            <Icon name="close" />
          </button>
        </div>
      </div>
      <form
        id="upload-form"
        className="ingest-form"
        hidden={youtube}
        onSubmit={upload}
      >
        <label
          id="dropzone"
          className={`dropzone${file ? " has-file" : ""}${dragging ? " dragover" : ""}`}
          htmlFor="file"
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            if (event.dataTransfer.files.length && fileInput.current) {
              fileInput.current.files = event.dataTransfer.files;
              setFile(event.dataTransfer.files[0]);
            }
          }}
        >
          <input
            id="file"
            className="dropzone-input"
            ref={fileInput}
            type="file"
            accept=".mp4,.mov,.mkv,video/*"
            required
            onChange={(event) => setFile(event.target.files?.[0])}
          />
          <span className="dropzone-icon">
            <Icon name="upload" size={24} />
          </span>
          <span id="dropzone-title" className="dropzone-title">
            {file?.name ?? t.ingest.dropzoneTitle}
          </span>
          <span id="dropzone-sub" className="dropzone-sub">
            {file
              ? t.ingest.dropzoneReplace(
                  formatBytes(file.size, t.decimalSeparator),
                )
              : t.ingest.dropzoneFormats}
          </span>
        </label>
        <div className="form-grid">
          <label className="field">
            <span>{t.ingest.titleLabel}</span>
            <input
              id="title"
              name="title"
              type="text"
              placeholder={t.ingest.titlePlaceholder}
              maxLength={200}
            />
          </label>
          <label className="field">
            <span>{t.ingest.licenseLabel}</span>
            <select id="license" name="license" defaultValue="unknown">
              <option value="own">{t.ingest.licenses.own}</option>
              <option value="unknown">{t.ingest.licenses.unknown}</option>
              <option value="pexels">{t.ingest.licenses.pexels}</option>
              <option value="cc-by">{t.ingest.licenses.ccBy}</option>
              <option value="cc-by-sa">{t.ingest.licenses.ccBySa}</option>
            </select>
          </label>
        </div>
        <div
          id="privacy-box"
          className={`privacy-box${cloud ? " cloud-on" : ""}`}
        >
          <label className="check">
            <input
              id="cloud"
              type="checkbox"
              checked={cloud}
              onChange={(event) => setCloud(event.target.checked)}
            />
            <span>{t.ingest.cloudLabel}</span>
          </label>
          <p id="cloud-warning" className="privacy-note">
            {t.ingest.cloudWarning}
          </p>
        </div>
        <div className="form-footer">
          <button className="btn btn-primary" type="submit" disabled={busy}>
            {t.ingest.uploadAndIndex}
          </button>
        </div>
      </form>
      <form
        id="youtube-form"
        className="ingest-form"
        hidden={!youtube}
        onSubmit={ingestYoutube}
      >
        <label className="field">
          <span>{t.ingest.youtubeUrlLabel}</span>
          <input
            id="youtube-url"
            name="url"
            type="url"
            placeholder="https://www.youtube.com/watch?v=…"
            required
          />
        </label>
        <p className="privacy-note">{t.ingest.youtubeNote}</p>
        <div className="form-footer">
          <button className="btn btn-primary" type="submit" disabled={busy}>
            {t.ingest.downloadAndIndex}
          </button>
        </div>
      </form>
    </section>
  );
}
