# Deployment and Operations Runbook

## Containerization and Binding
Production Python APIs should run inside minimal containers (such as `python:3.10-slim`) with pinned dependency versions in `requirements.txt`. Development servers must disable `debug=True` and bind to `127.0.0.1` by default, exposing ports externally only behind a TLS-terminating reverse proxy.

## Logging and Error Handling
Catch unexpected exceptions inside API handlers, log the full traceback server-side with structured metadata, and return a generic error message to the client so internal file paths and stack traces never leak.

## LLM Cost Controls
Always enforce explicit character or token limits on user-supplied text fields using schema validation (for example, Pydantic `max_length` or Zod `.max(4000)`). Log upstream LLM provider failures before falling back to deterministic backup responses.

## Continuous Integration
Every push to `main` should trigger a GitHub Actions workflow running unit tests, negative security tests (missing auth, bad input, path traversal), and automated evaluation checks without requiring paid API keys or GPU hardware.
