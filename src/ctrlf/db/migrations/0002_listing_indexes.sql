CREATE INDEX IF NOT EXISTS idx_videos_created_at ON videos(created_at);
CREATE INDEX IF NOT EXISTS idx_videos_status_created_at ON videos(status, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_video_created_at ON jobs(video_id, created_at);
