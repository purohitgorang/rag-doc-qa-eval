# Security Architecture Handbook

## Authentication and Session Management
All administrative API endpoints must enforce server-side authentication using constant-time secret comparison (such as `hmac.compare_digest`). Endpoints must fail closed with HTTP 503 if required signing or admin secrets are not configured, and return HTTP 401 when credentials are missing or invalid.

## Biometric Liveness Verification
A biometric login API must never trust a client-side boolean claiming liveness passed. The server must track the blink challenge state machine (`open -> closed -> open`) and issue a single-use, short-lived cryptographic token (20-second TTL) bound to the target `user_id`. Verification requests without a valid, unused token are rejected with HTTP 403.

## Input Validation and Path Traversal Defense
File-serving and video-processing endpoints must never pass raw user strings directly into filesystem paths. Accept only filenames that match a strict server-side allowlist, reject path separators with HTTP 400, and verify that the resolved path stays inside the intended base directory using `relative_to()`.

## Encryption at Rest
Sensitive biometric embeddings and credentials must be encrypted at rest using authenticated encryption such as Fernet (AES-128-CBC + HMAC-SHA256) with keys supplied via environment variables rather than hardcoded in source control.
