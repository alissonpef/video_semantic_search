import { useEffect, useRef, useState } from "react";
import type { MouseEvent, RefObject } from "react";
import { post } from "./api";
import type { Feedback, Identification, Provider } from "./api";
import { errorMessage, percent } from "./format";
import type { Notify } from "./format";
import { Icon } from "./Icon";
import { t } from "./locale";

interface Point {
  x: number;
  y: number;
}

interface Frame {
  width: number;
  height: number;
  offsetX: number;
  offsetY: number;
}

const providers: Record<Provider, string> = t.identify.providers;

export function useIdentify(
  videoRef: RefObject<HTMLVideoElement | null>,
  videoId: string,
  provider: Provider,
  setProvider: (provider: Provider) => void,
  showTab: () => void,
  notify: Notify,
) {
  const [active, setActive] = useState(false);
  const [marker, setMarker] = useState<Point>();
  const [result, setResult] = useState<Identification>();
  const [showBox, setShowBox] = useState(false);
  const [frame, setFrame] = useState<Frame>();
  const request = useRef<AbortController | null>(null);

  useEffect(() => () => request.current?.abort(), []);

  useEffect(() => {
    const video = videoRef.current;
    if (!active || !video) return;
    function measure() {
      if (!video) return;
      const { width, height } = video.getBoundingClientRect();
      const scale = Math.min(
        width / (video.videoWidth || width),
        height / (video.videoHeight || height),
      );
      const frameWidth = (video.videoWidth || width) * scale;
      const frameHeight = (video.videoHeight || height) * scale;
      setFrame({
        width: frameWidth,
        height: frameHeight,
        offsetX: (width - frameWidth) / 2,
        offsetY: (height - frameHeight) / 2,
      });
    }
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(video);
    video.addEventListener("loadedmetadata", measure);
    return () => {
      observer.disconnect();
      video.removeEventListener("loadedmetadata", measure);
    };
  }, [active, videoRef]);

  function toggle(on: boolean) {
    setActive(on);
    if (on) {
      videoRef.current?.pause();
    } else {
      request.current?.abort();
      request.current = null;
      setMarker(undefined);
      setShowBox(false);
    }
  }

  async function identify(event: MouseEvent<HTMLDivElement>) {
    const video = videoRef.current;
    if (!active || !video || !frame?.width || !frame.height || request.current)
      return;
    const { left, top } = video.getBoundingClientRect();
    const x = (event.clientX - left - frame.offsetX) / frame.width;
    const y = (event.clientY - top - frame.offsetY) / frame.height;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;

    const controller = new AbortController();
    request.current = controller;
    setShowBox(false);
    setMarker({ x, y });
    try {
      const response = await post<Identification>(
        "/identify",
        {
          video_id: videoId,
          t: video.currentTime,
          x,
          y,
          provider,
        },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setResult(response);
      setShowBox(true);
      showTab();
      notify("");
    } catch (error) {
      if (!controller.signal.aborted) notify(errorMessage(error));
    } finally {
      if (request.current === controller) {
        request.current = null;
        setMarker(undefined);
      }
    }
  }

  const box = showBox ? result?.box : undefined;
  const overlay = (
    <>
      <div
        id="identify-layer"
        className={`${active ? "active" : ""}${marker ? " busy" : ""}`}
        onClick={identify}
      >
        {active && frame && (
          <>
            {marker && (
              <div
                className="identify-marker"
                style={{
                  left: frame.offsetX + marker.x * frame.width,
                  top: frame.offsetY + marker.y * frame.height,
                }}
              />
            )}
            {box && (
              <div
                className="identify-box"
                style={{
                  left: frame.offsetX + box.x1 * frame.width,
                  top: frame.offsetY + box.y1 * frame.height,
                  width: (box.x2 - box.x1) * frame.width,
                  height: (box.y2 - box.y1) * frame.height,
                }}
              />
            )}
          </>
        )}
      </div>
      <div id="identify-banner" className="identify-banner" hidden={!active}>
        <span>{t.identify.banner}</span>
        <button
          id="identify-cancel"
          className="btn btn-ghost btn-xs"
          type="button"
          onClick={() => toggle(false)}
        >
          {t.identify.exit}
        </button>
      </div>
    </>
  );

  const tools = (
    <div className="tool-group">
      <button
        id="identify-button"
        className={`btn btn-secondary btn-sm${active ? " active" : ""}`}
        type="button"
        aria-pressed={active}
        onClick={() => toggle(!active)}
      >
        <Icon name="crosshair" size={14} />
        {t.identify.button}
      </button>
      <select
        id="identify-provider"
        value={provider}
        title={t.identify.providerTitle}
        aria-label={t.identify.providerTitle}
        onChange={(event) => setProvider(event.target.value as Provider)}
      >
        {Object.entries(providers).map(([value, label]) => (
          <option key={value} value={value}>
            {label}
          </option>
        ))}
      </select>
    </div>
  );
  return { active, toggle, result, overlay, tools };
}

const levels = t.identify.levels;
const engines = { google: "Google", bing: "Bing", duckduckgo: "DuckDuckGo" };

export function IdentifyPanel({
  result,
  notify,
}: {
  result?: Identification;
  notify: Notify;
}) {
  if (!result) {
    return (
      <div id="identify-empty" className="pane-empty">
        <p>
          {t.identify.emptyBefore} <strong>{t.identify.emptyStrong}</strong>{" "}
          {t.identify.emptyMiddle} <kbd>I</kbd>
          {t.identify.emptyAfter}
        </p>
      </div>
    );
  }
  const level = result.confidence_level;
  const confidence = Math.round(percent(result.confidence));
  return (
    <div id="identify-slot">
      <div id="identify-card" className="identify-card">
        <div className="identify-head">
          {result.crop_url && (
            <img
              className="identify-crop"
              src={result.crop_url}
              alt={t.identify.cropAlt(result.final_label_pt)}
            />
          )}
          <div className="identify-info">
            <div className="identify-label">{result.final_label_pt}</div>
            <span className={`tag level-${level}`}>
              {t.identify.confidence(
                levels[level],
                confidence,
                result.calibrated,
              )}
            </span>
            <div className="conf-meter">
              <div
                className={`conf-meter-fill level-${level}`}
                style={{ width: `${confidence}%` }}
              />
            </div>
            <div className="meta">
              {result.box_source === "detector"
                ? t.identify.detectorSource(
                    result.detector_class,
                    Math.round((result.detector_conf || 0) * 100),
                  )
                : t.identify.fallbackWindow}
            </div>
          </div>
        </div>
        {result.vlm && (
          <p className="identify-vlm-note">
            {result.vlm.provider} ({result.vlm.model}): {result.vlm.label_pt} —{" "}
            {result.vlm.rationale}
          </p>
        )}
        {result.candidates.length > 0 && (
          <div>
            <div className="identify-section-title">
              {t.identify.candidatesTitle}
            </div>
            <ol className="identify-candidates">
              {result.candidates.map((candidate, index) => {
                const probability = percent(candidate.prob);
                return (
                  <li className="candidate-row" key={index}>
                    <div className="candidate-row-head">
                      <span>{candidate.label_pt}</span>
                      <span className="mono-meta">
                        {probability.toFixed(1)}%
                      </span>
                    </div>
                    <div className="candidate-bar">
                      <span style={{ width: `${probability}%` }} />
                    </div>
                  </li>
                );
              })}
            </ol>
          </div>
        )}
        {result.search_links.length > 0 && (
          <div>
            <div className="identify-section-title">
              {t.identify.searchLinksTitle}
            </div>
            <div className="identify-links">
              {result.search_links
                .filter(({ url }) => url.startsWith("https://"))
                .map(({ url, engine }) => (
                  <a
                    key={engine}
                    className="ext-link-pill"
                    href={url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {engines[engine]}
                    <Icon name="external" size={12} />
                  </a>
                ))}
            </div>
          </div>
        )}
        {result.warnings.map((warning, index) => (
          <p key={index} className="warn">
            {warning}
          </p>
        ))}
        <FeedbackRow key={result.id} id={result.id} notify={notify} />
      </div>
    </div>
  );
}

function FeedbackRow({ id, notify }: { id: string; notify: Notify }) {
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);

  async function send(feedback: Feedback) {
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    try {
      await post(
        `/identify/${encodeURIComponent(id)}/feedback`,
        { feedback },
        controller.signal,
      );
      if (!controller.signal.aborted) setSaved(true);
    } catch (error) {
      if (!controller.signal.aborted) notify(errorMessage(error));
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }
  return (
    <div className="identify-feedback">
      <span className="meta">{t.identify.feedbackQuestion}</span>
      <button
        type="button"
        className="feedback-btn"
        title={t.identify.markCorrect}
        disabled={busy || saved}
        onClick={() => send("correct")}
      >
        <Icon name="thumbUp" size={13} />
        {t.identify.yes}
      </button>
      <button
        type="button"
        className="feedback-btn"
        title={t.identify.markWrong}
        disabled={busy || saved}
        onClick={() => send("wrong")}
      >
        <Icon name="thumbDown" size={13} />
        {t.identify.no}
      </button>
      {saved && <span className="meta">{t.identify.feedbackSaved}</span>}
    </div>
  );
}
