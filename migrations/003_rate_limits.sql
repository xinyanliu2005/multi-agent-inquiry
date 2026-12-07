-- Per-user request counters in fixed windows (see db/ratelimit.py). Shared by every API
-- worker, so limits hold across processes and restarts.
CREATE TABLE IF NOT EXISTS rate_limits (
  user_id      text        NOT NULL,
  bucket       text        NOT NULL,
  window_start timestamptz NOT NULL,
  hits         integer     NOT NULL DEFAULT 0,
  PRIMARY KEY (user_id, bucket, window_start)
);
CREATE INDEX IF NOT EXISTS rate_limits_window ON rate_limits (window_start);
