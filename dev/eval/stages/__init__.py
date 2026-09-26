"""Stage evaluators. Each ``run(ctx, rows) -> dict`` measures one pipeline stage independently."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dev.eval.stages import dialogs, recommendation, routing, safety, slots

StageFn = Callable[..., dict[str, Any]]

# Pipeline order: routing → slots → recommendation → safety → whole dialogs.
STAGES: dict[str, StageFn] = {
    "routing": routing.run,
    "slots": slots.run,
    "recommendation": recommendation.run,
    "safety": safety.run,
    "dialogs": dialogs.run,
}

__all__ = ["STAGES"]
