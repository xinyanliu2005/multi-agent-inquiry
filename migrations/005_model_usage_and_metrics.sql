-- Model quota and per-turn performance (2026-11-29). Numbers only: no patient text.

-- Requests and rate limits per model per quota day. Google's free-tier daily quotas
-- reset at midnight Pacific, so `day` is the Pacific date. A 429 for a per-day quota
-- records the limit it reported and when it resets; every API worker reads that, so an
-- exhausted model is skipped everywhere until then.
CREATE TABLE IF NOT EXISTS model_usage (
  day             date        NOT NULL,
  model           text        NOT NULL,
  requests        integer     NOT NULL DEFAULT 0,
  rate_limited    integer     NOT NULL DEFAULT 0,
  daily_limit     integer,
  exhausted_until timestamptz,
  updated_at      timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (day, model)
);

-- One row per completed turn, for the admin performance view. Deleted with the session.
CREATE TABLE IF NOT EXISTS turn_metrics (
  id            bigserial   PRIMARY KEY,
  session_id    uuid        NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  agent         text,
  model         text,
  ms            integer     NOT NULL,
  calls         integer     NOT NULL DEFAULT 0,
  prompt_tokens integer     NOT NULL DEFAULT 0,
  cached_tokens integer     NOT NULL DEFAULT 0,
  output_tokens integer     NOT NULL DEFAULT 0,
  thinking_tokens integer   NOT NULL DEFAULT 0,
  fallback      boolean     NOT NULL DEFAULT false,
  created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS turn_metrics_created ON turn_metrics (created_at);

-- Checkpoint pruning of inactive conversations (keeps each thread's latest checkpoint).
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS pruned_at timestamptz;
