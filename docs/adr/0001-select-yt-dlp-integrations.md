# Select yt-dlp integrations explicitly

## Context

The upstream default extra pulls in mutagen and its GPL terms.

## Decision

Declare the required download, networking and JavaScript dependencies individually. Keep mutagen outside the service environment.

## Consequences

Review the integrations when the default extra changes.
