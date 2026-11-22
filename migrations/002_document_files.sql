-- Gemini Files API resource name (e.g. "files/abc123"), needed to delete the upload.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS file_name text;
-- When extraction finished (ready or failed).
ALTER TABLE documents ADD COLUMN IF NOT EXISTS processed_at timestamptz;
