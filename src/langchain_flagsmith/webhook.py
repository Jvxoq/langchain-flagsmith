"""Webhook signature check (B18)."""

from __future__ import annotations

from flagsmith.webhooks import verify_signature


def is_valid(body: bytes, signature: str | None, secret: str | None) -> bool:
    """True when `signature` (the X-Flagsmith-Signature header) matches the body under `secret`."""
    if not signature or not secret:
        return False
    try:
        return verify_signature(body, signature, secret)
    except TypeError:
        return False
