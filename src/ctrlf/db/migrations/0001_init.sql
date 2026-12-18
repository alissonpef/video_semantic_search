PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
  version INTEGER PRIMARY KEY,
  applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS videos (
  id               TEXT PRIMARY KEY,
  source           TEXT NOT NULL CHECK (source IN ('upload','youtube','pexels','dataset')),
  source_ref       TEXT,
  youtube_id       TEXT UNIQUE,
  sha256           TEXT UNIQUE,
  title            TEXT,
  license          TEXT NOT NULL DEFAULT 'unknown',
  duration_s       REAL,
  fps              REAL,
  width            INTEGER,
  height           INTEGER,
  has_audio        INTEGER,
  file_path        TEXT,
  cloud_vlm_allowed INTEGER NOT NULL DEFAULT 0,
  status           TEXT NOT NULL DEFAULT 'pending'
                   CHECK (status IN ('pending','indexing','ready','failed')),
  index_version    INTEGER NOT NULL DEFAULT 1,
  created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS jobs (
  id            TEXT PRIMARY KEY,
  video_id      TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  kind          TEXT NOT NULL CHECK (kind IN ('index_video','chapters','reindex')),
  status        TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed','cancelled')),
  stage         TEXT,
  progress      REAL NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 1),
  stage_progress REAL NOT NULL DEFAULT 0 CHECK (stage_progress BETWEEN 0 AND 1),
  message       TEXT,
  stages_done   TEXT NOT NULL DEFAULT '[]',   -- JSON array de Stage
  error_code    TEXT,
  error_message TEXT,
  attempts      INTEGER NOT NULL DEFAULT 0,
  rq_job_id     TEXT,
  payload_json  TEXT NOT NULL,                -- IndexVideoTask/ChaptersTask
  metrics_json  TEXT,                         -- {"stage_seconds": {...}, "peak_vram_mb": ...}
  created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  started_at    TEXT,
  finished_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_video ON jobs(video_id);

CREATE TABLE IF NOT EXISTS scenes (
  video_id    TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  idx         INTEGER NOT NULL,
  t_start     REAL NOT NULL,
  t_end       REAL NOT NULL,
  keyframe_id TEXT,
  PRIMARY KEY (video_id, idx),
  CHECK (t_end > t_start)
);

CREATE TABLE IF NOT EXISTS frames (
  id         TEXT PRIMARY KEY,                -- {video_id}_f{t_ms:09d}
  video_id   TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_sec      REAL NOT NULL,
  scene_idx  INTEGER,
  source     TEXT NOT NULL CHECK (source IN ('uniform','scene_key')),
  thumb_path TEXT NOT NULL,
  embedded   INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_frames_video_t ON frames(video_id, t_sec);

CREATE TABLE IF NOT EXISTS transcript_segments (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id    TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_start     REAL NOT NULL,
  t_end       REAL NOT NULL,
  text        TEXT NOT NULL,
  lang        TEXT,
  source      TEXT NOT NULL CHECK (source IN ('asr','yt_manual','yt_auto')),
  avg_logprob REAL
);
CREATE INDEX IF NOT EXISTS idx_seg_video_t ON transcript_segments(video_id, t_start);

CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts USING fts5(
  text, content='transcript_segments', content_rowid='id',
  tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS seg_ai AFTER INSERT ON transcript_segments BEGIN
  INSERT INTO transcript_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS seg_ad AFTER DELETE ON transcript_segments BEGIN
  INSERT INTO transcript_fts(transcript_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS seg_au AFTER UPDATE ON transcript_segments BEGIN
  INSERT INTO transcript_fts(transcript_fts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO transcript_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS speech_windows (       -- janelas ~30 s indexadas no Chroma
  id        TEXT PRIMARY KEY,                     -- seg_id
  video_id  TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_start   REAL NOT NULL,
  t_end     REAL NOT NULL,
  text      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (           -- v1
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id  TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_sec     REAL NOT NULL,
  track_id  INTEGER,
  cls       TEXT NOT NULL,
  conf      REAL NOT NULL,
  x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL  -- normalizados
);
CREATE INDEX IF NOT EXISTS idx_det_video_t ON detections(video_id, t_sec);

CREATE TABLE IF NOT EXISTS tracks (               -- v1
  video_id     TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  track_id     INTEGER NOT NULL,
  cls          TEXT NOT NULL,
  t_start      REAL NOT NULL,
  t_end        REAL NOT NULL,
  n_obs        INTEGER NOT NULL,
  best_conf    REAL NOT NULL,
  best_frame_t REAL NOT NULL,
  PRIMARY KEY (video_id, track_id)
);
CREATE INDEX IF NOT EXISTS idx_tracks_cls ON tracks(cls);

CREATE TABLE IF NOT EXISTS chapters (             -- v1
  video_id      TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  idx           INTEGER NOT NULL,
  t_start       REAL NOT NULL,
  t_end         REAL NOT NULL,
  title         TEXT NOT NULL,
  summary       TEXT NOT NULL,
  keywords_json TEXT NOT NULL DEFAULT '[]',
  source        TEXT NOT NULL CHECK (source IN ('llm:ollama','llm:gemini','heuristic')),
  PRIMARY KEY (video_id, idx)
);

CREATE TABLE IF NOT EXISTS identifications (      -- v1 (auditoria + dataset de calibração)
  id          TEXT PRIMARY KEY,
  video_id    TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_sec       REAL NOT NULL,
  x REAL NOT NULL, y REAL NOT NULL,
  result_json TEXT NOT NULL,
  provider    TEXT,
  latency_ms  REAL,
  user_feedback TEXT CHECK (user_feedback IN ('correct','wrong') OR user_feedback IS NULL),
  created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS vlm_usage (
  day      TEXT NOT NULL,          -- data no fuso America/Los_Angeles (reset do RPD do Gemini [V])
  provider TEXT NOT NULL,
  model    TEXT NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0,
  errors_429 INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, provider, model)
);

INSERT OR IGNORE INTO schema_migrations(version) VALUES (1);
