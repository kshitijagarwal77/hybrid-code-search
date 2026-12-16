"""JWT creation, validation, and key rotation helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time


def sign_jwt_hs256(payload: dict, secret: str, ttl_seconds: int = 3600) -> str:
    """Create a signed HS256 JWT with issued-at and expiration claims."""
    now = int(time.time())
    body = {**payload, "iat": now, "exp": now + ttl_seconds}
    header_b64 = base64.urlsafe_b64encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode()
    ).rstrip(b"=")
    payload_b64 = base64.urlsafe_b64encode(
        json.dumps(body, separators=(",", ":")).encode()
    ).rstrip(b"=")
    signing_input = header_b64 + b"." + payload_b64
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=")
    return (signing_input + b"." + sig_b64).decode("ascii")


def verify_jwt_hs256(token: str, secret: str, leeway_seconds: int = 10) -> dict:
    """Decode and validate an HS256 token signature and expiration window."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT format")
    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    padded_sig = parts[2] + "=" * (-len(parts[2]) % 4)
    actual_sig = base64.urlsafe_b64decode(padded_sig.encode("ascii"))
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid token signature")
    padded_payload = parts[1] + "=" * (-len(parts[1]) % 4)
    claims = json.loads(base64.urlsafe_b64decode(padded_payload.encode("ascii")))
    if int(claims.get("exp", 0)) + leeway_seconds < int(time.time()):
        raise ValueError("Token expired")
    return claims
