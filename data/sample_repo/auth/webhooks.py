"""Webhook cryptographic authenticity and replay-attack protection."""

from __future__ import annotations

import hashlib
import hmac
import time


def verify_webhook_signature(
    raw_body: bytes,
    signature_header: str,
    timestamp_header: str,
    signing_secret: str,
    max_skew_seconds: int = 300,
) -> bool:
    """Verify HMAC-SHA256 webhook signature with constant-time comparison and replay window."""
    try:
        ts = int(timestamp_header)
    except ValueError:
        return False

    if abs(int(time.time()) - ts) > max_skew_seconds:
        return False

    signed_payload = f"{ts}.".encode("utf-8") + raw_body
    expected_hex = hmac.new(
        signing_secret.encode("utf-8"), signed_payload, hashlib.sha256
    ).hexdigest()
    provided_hex = signature_header.removeprefix("sha256=").strip()
    return hmac.compare_digest(expected_hex, provided_hex)


def hash_api_key(raw_key: str, pepper: str) -> str:
    """Compute keyed SHA-256 digest for storing long-lived API tokens at rest."""
    return hmac.new(pepper.encode("utf-8"), raw_key.encode("utf-8"), hashlib.sha256).hexdigest()
