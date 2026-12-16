"""OAuth 2.0 PKCE verifier generation and state CSRF protection."""

from __future__ import annotations

import base64
import hashlib
import secrets


def generate_pkce_pair(byte_length: int = 32) -> tuple[str, str]:
    """Create a cryptographic code_verifier and S256 code_challenge for public clients."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(byte_length)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def verify_oauth_state(expected_state: str, received_state: str) -> bool:
    """Validate OAuth redirect state parameter using constant-time equality."""
    return secrets.compare_digest(expected_state, received_state)
