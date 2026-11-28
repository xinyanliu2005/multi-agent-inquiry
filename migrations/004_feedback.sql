-- Patients' ratings of individual replies (helpful / not helpful), for the quality page and
-- for evals. One row per (user, session, reply); deleting the session deletes its ratings.
CREATE TABLE IF NOT EXISTS feedback (
  id          bigserial PRIMARY KEY,
  user_id     text        NOT NULL,
  session_id  uuid        NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  message_key text        NOT NULL,
  agent       text,
  rating      smallint    NOT NULL CHECK (rating IN (-1, 1)),
  reason      text        NOT NULL DEFAULT '',
  comment     text        NOT NULL DEFAULT '',
  excerpt     text        NOT NULL DEFAULT '',  -- the rated reply (not the patient's words)
  created_at  timestamptz NOT NULL DEFAULT now(),
  updated_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (user_id, session_id, message_key)
);
CREATE INDEX IF NOT EXISTS feedback_updated ON feedback (updated_at DESC);
