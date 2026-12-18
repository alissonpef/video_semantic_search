# Check the runtime license policy

## Context

Some package metadata include multiple license forms and bundled components.

## Decision

Run a metadata license allowlist and a separate check for disallowed license identifiers. Check the served environment and keep the external baseline isolated.

## Consequences

Investigate mixed metadata and distribution obligations before changing the allowlist.
