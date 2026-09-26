"""Helpers shared by graph nodes: error containment and transient-error classification."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Any

import httpx
import openai
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END
from langgraph.types import Command, RetryPolicy

from main.presentation.formatters import error_text

logger = logging.getLogger(__name__)

# Worth retrying at node level (network blips, rate limits); everything else is a bug or bad input.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
    httpx.TransportError,
)
TRANSIENT_RETRY = RetryPolicy(max_attempts=3, initial_interval=0.5, retry_on=TRANSIENT_ERRORS)


def contained(step: str, *, goto: str | None = None, reraise_transient: bool = False) -> Callable:
    """Turn unexpected exceptions into a typed, user-safe error update instead of crashing the turn.

    - ``GraphBubbleUp`` (e.g. ``interrupt()``) always propagates: it is control flow, not an error.
    - Transient API errors can propagate so the node's ``RetryPolicy`` retries them.
    - Collected reservation state is untouched, so the user can simply try again.
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(state: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            try:
                return fn(state, *args, **kwargs)
            except GraphBubbleUp:
                raise
            except TRANSIENT_ERRORS:
                if reraise_transient:
                    raise
                logger.exception("transient failure in node=%s", step)
                update = _error_update(step)
            except Exception:
                logger.exception("unexpected failure in node=%s", step)
                update = _error_update(step)
            return Command(goto=goto, update=update) if goto else update

        return wrapper

    return decorator


def _error_update(step: str) -> dict[str, Any]:
    return {
        "error": "internal_error",
        "error_step": step,
        "bot_response": error_text(),
        "response_kind": "error",
    }


SUBGRAPH_END = END
