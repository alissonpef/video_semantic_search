# Keep the frontend directory name

## Context

The React/Vite web interface lives at `frontend/` and is referenced by Docker
builds, Vite configuration, CI caching, and the Python packaging helper
(`src/ctrlf/ui/dist`).

## Decision

Keep the `frontend/` directory name instead of renaming it to `web/`.

## Consequences

Tooling, container build contexts, and contributor documentation remain aligned
with existing imports and build scripts without unnecessary churn across Docker,
CI, and frontend configuration.
