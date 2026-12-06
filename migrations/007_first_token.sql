-- Time to the first visible word of each reply: what a patient feels waiting (2026-12-05).
ALTER TABLE turn_metrics ADD COLUMN IF NOT EXISTS first_token_ms integer;
