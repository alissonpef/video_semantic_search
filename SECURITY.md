# Security Policy

## Supported Versions

Security fixes are applied to the latest commit on the `main` branch.

| Version | Supported |
| :--- | :--- |
| `main` | Yes |
| Earlier releases | No |

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities.

Please report vulnerabilities privately through GitHub's private vulnerability
reporting on the repository:

https://github.com/alissonpef/video_semantic_search/security/advisories/new

Include:

- A description of the vulnerability and its potential impact.
- Steps to reproduce or a minimal proof of concept.
- The affected component, file path, or configuration.

You can expect an initial acknowledgment within 7 days. Once confirmed, fixes
will be developed and released on `main`, and credit will be given upon request.

## Scope Notes

- This project is designed to run locally by default. Do not expose the API,
  Redis, or ChromaDB services directly to untrusted networks without adding
  authentication, TLS, and network isolation.
- Never commit API keys, cookies, or credentials (for example, `PEXELS_API_KEY`,
  `GEMINI_API_KEY`, or `YTDLP_COOKIES_FILE`) to the repository.
- External media ingestion (`ENABLE_YOUTUBE_INGEST`) and cloud VLM calls
  (`VLM_PROVIDER_CHAIN` with remote providers) are disabled or opt-in by
  default.
