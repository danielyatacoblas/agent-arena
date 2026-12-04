"""Reintentos con backoff para errores transitorios (429, 5xx, red)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from arena.providers.base import ProviderError

Sleep = Callable[[float], Awaitable[None]]


async def with_retries[T](
    call: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_delay: float = 1.0,
    sleep: Sleep = asyncio.sleep,
) -> T:
    """Reintenta ``call`` solo si lanza un ``ProviderError`` con ``retryable=True``."""
    for attempt in range(1, attempts + 1):
        try:
            return await call()
        except ProviderError as exc:
            if not exc.retryable or attempt == attempts:
                raise
            await sleep(base_delay * 2 ** (attempt - 1))
    raise AssertionError("inalcanzable")  # pragma: no cover
