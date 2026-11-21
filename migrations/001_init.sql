-- App-owned tables only. LangGraph's checkpoints* and store* tables are created by
-- AsyncPostgresSaver.setup() / AsyncPostgresStore.setup() in inquiry.db.migrate.

CREATE TABLE IF NOT EXISTS sessions (
  id             uuid PRIMARY KEY,                 -- = LangGraph thread_id
  user_id        text NOT NULL,
  title          text,
  status         text NOT NULL DEFAULT 'active'    -- active | archived
                 CHECK (status IN ('active', 'archived')),
  last_agent     text,
  -- Run lease: set while a chat turn is executing so two concurrent requests on the
  -- same session (two tabs, double submit, two workers) cannot interleave checkpoints.
  -- A crashed worker's lease simply expires.
  running_until  timestamptz,
  created_at     timestamptz NOT NULL DEFAULT now(),
  updated_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS sessions_user_updated ON sessions (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS documents (
  id          uuid PRIMARY KEY,
  user_id     text NOT NULL,
  session_id  uuid REFERENCES sessions (id) ON DELETE CASCADE,
  filename    text NOT NULL,
  sha256      text NOT NULL,
  pages       integer,
  mime_type   text NOT NULL DEFAULT 'application/pdf',
  -- Gemini Files API files expire after 48 hours, so the PDF bytes are kept here and
  -- re-uploaded on demand. file_uri / file_expires_at cache the latest upload.
  content     bytea NOT NULL,
  file_uri    text,
  file_expires_at timestamptz,
  status      text NOT NULL DEFAULT 'processing'
              CHECK (status IN ('processing', 'ready', 'failed')),
  error       text,
  created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS documents_user ON documents (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS documents_session ON documents (session_id);
