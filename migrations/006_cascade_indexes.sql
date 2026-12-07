-- Deleting a conversation cascades to turn_metrics and feedback by session_id. Neither
-- had an index that starts with session_id (feedback's unique key starts with user_id),
-- so each delete scanned both tables. Measured on 200k turn_metrics + 40k feedback rows:
-- 12.1 ms per session delete without these indexes (2026-12-02).
CREATE INDEX IF NOT EXISTS turn_metrics_session ON turn_metrics (session_id);
CREATE INDEX IF NOT EXISTS feedback_session ON feedback (session_id);
