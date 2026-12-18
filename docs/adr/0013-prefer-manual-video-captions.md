# Prefer manual video captions

## Context

Captions can be useful when users permit YouTube ingestion of an authorized source.

## Decision

For eligible jobs, use manual captions before ASR. Use automatic captions only when ASR is disabled or fails.

## Consequences

Persist the chosen source with the transcript and keep the fallback deterministic.
