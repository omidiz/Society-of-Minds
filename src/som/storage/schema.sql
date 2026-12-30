CREATE TABLE IF NOT EXISTS runs (
    id          text PRIMARY KEY,
    header      jsonb NOT NULL,
    log_hash    text,
    started_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz
);

CREATE TABLE IF NOT EXISTS events (
    run_id text NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    seq    integer NOT NULL,
    day    integer NOT NULL,
    phase  integer NOT NULL,
    type   text NOT NULL,
    agents text[] NOT NULL,
    body   jsonb NOT NULL,
    PRIMARY KEY (run_id, seq)
);

CREATE INDEX IF NOT EXISTS events_by_day ON events (run_id, day);
CREATE INDEX IF NOT EXISTS events_by_agent ON events USING gin (agents);
