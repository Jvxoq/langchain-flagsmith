"""The guard: retry once on the fallback when a model error says the flag value is broken."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

T = TypeVar("T")

MODEL_ERROR_STATUSES = frozenset({401, 403, 404})


def is_model_error(exc: BaseException) -> bool:
    """404, 401 and 403 mean the model name or access is wrong. Read from `status_code`."""
    return getattr(exc, "status_code", None) in MODEL_ERROR_STATUSES


def call_with_fallback(
    call: Callable[[str], T],
    ref: str,
    fallback_ref: str | None,
    *,
    on_fallback: Callable[[BaseException], Any],
    is_error: Callable[[BaseException], bool] = is_model_error,
) -> T:
    """Run `call(ref)`. On a model error, run `call(fallback_ref)` once. Other errors pass."""
    try:
        return call(ref)
    except Exception as exc:
        if fallback_ref is None or not is_error(exc):
            raise
        on_fallback(exc)
        return call(fallback_ref)


async def acall_with_fallback(
    call: Callable[[str], Awaitable[T]],
    ref: str,
    fallback_ref: str | None,
    *,
    on_fallback: Callable[[BaseException], Any],
    is_error: Callable[[BaseException], bool] = is_model_error,
) -> T:
    try:
        return await call(ref)
    except Exception as exc:
        if fallback_ref is None or not is_error(exc):
            raise
        on_fallback(exc)
        return await call(fallback_ref)
