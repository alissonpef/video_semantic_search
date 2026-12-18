type VideoStatus = "pending" | "indexing" | "ready" | "failed";
export type SearchMode = "hybrid" | "visual" | "speech";
export type Provider = "auto" | "ollama" | "gemini" | "none";
export type Feedback = "correct" | "wrong";

export interface VideoRef {
  id: string;
  title: string | null;
}

export interface Video extends VideoRef {
  status: VideoStatus;
  duration_s: number | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  n_scenes: number;
  n_segments: number;
}

export interface TimeRange {
  t_start: number;
  t_end: number;
}

export interface Scene extends TimeRange {
  idx: number;
  thumbnail_url: string | null;
}

export interface Segment extends TimeRange {
  text: string;
}

export interface Chapter extends TimeRange {
  idx: number;
  title: string;
  summary: string | null;
}

export interface Track extends TimeRange {
  track_id: number;
  cls: string;
  best_frame_t: number | null;
}

interface SearchHit extends TimeRange {
  rank: number;
  video_id: string;
  video_title: string | null;
  t_best: number;
  modalities: ("visual" | "speech_sem" | "speech_bm25")[];
  thumbnail_url: string | null;
  transcript_snippet: string | null;
}

export interface SearchResponse {
  mode: SearchMode;
  hits: SearchHit[];
  latency_ms: number;
  degraded: string[];
}

interface SimilarHit extends TimeRange {
  video_id: string;
  scene_idx: number;
  t_best: number;
  similarity: number;
  thumbnail_url: string | null;
}

export interface SimilarResponse {
  query_scene: TimeRange;
  hits: SimilarHit[];
}

interface Bounds {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Identification {
  id: string;
  box: Bounds;
  box_source: "detector" | "fallback_window";
  detector_class: string | null;
  detector_conf: number | null;
  candidates: { label_pt: string; prob: number }[];
  vlm: {
    provider: string;
    model: string;
    label_pt: string;
    rationale: string;
  } | null;
  final_label_pt: string;
  confidence: number;
  confidence_level: "alta" | "media" | "baixa";
  calibrated: boolean;
  search_links: { engine: "google" | "bing" | "duckduckgo"; url: string }[];
  crop_url: string | null;
  warnings: string[];
}

export interface Health {
  status: string;
  profile: string;
  fake_models: boolean;
  deps: Record<string, string>;
}

export interface IngestResponse {
  job_id: string | null;
  deduplicated: boolean;
}

export interface JobEvent {
  status: string;
  progress: number;
  stage?: string | null;
  message?: string | null;
}

export interface JobDetails {
  kind: string;
  error: { code: string; message: string } | null;
}

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body.error) {
        message =
          body.error.message + (body.error.hint ? ` — ${body.error.hint}` : "");
      } else if (body.detail) {
        message =
          typeof body.detail === "string"
            ? body.detail
            : JSON.stringify(body.detail);
      }
    } catch {
      // Respostas sem JSON usam o status HTTP.
    }
    throw new Error(message);
  }
  return response.json();
}

export function post<T>(
  path: string,
  body: object,
  signal?: AbortSignal,
): Promise<T> {
  return api<T>(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export function videoPath(id: string): string {
  return `/videos/${encodeURIComponent(id)}`;
}
