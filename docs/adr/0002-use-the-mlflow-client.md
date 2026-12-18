# Use the lightweight MLflow client

## Context

The application records experiments against an optional local server.

## Decision

Use mlflow-skinny in the Python project and run the full server as a separate Compose service.

## Consequences

Runtime images avoid bundling the server and its dependencies.
