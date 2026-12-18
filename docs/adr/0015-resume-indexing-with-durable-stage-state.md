# Resume indexing with durable stage state

## Context

Indexing can stop between expensive inference stages.

## Decision

Record completed stages in SQLite and use deterministic IDs for writes. Queue retries and cancellation operate on the persisted job state.

## Consequences

Retries can resume without forcing a full reindex. Cleanup must remain safe when external stores are temporarily unavailable.
