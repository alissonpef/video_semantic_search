# Require video opt-in for cloud VLM

## Context

Some providers accept cloud requests, but local video is private by default.

## Decision

Use an explicit per-video opt-in and provider quota before making a Gemini call. Preserve the configured local or heuristic fallback.

## Consequences

Installation of an API key alone does not authorize sending video data.
