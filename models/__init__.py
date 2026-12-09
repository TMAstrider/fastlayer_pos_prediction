"""Formal model definitions and checkpoint runtime.

Imports are lazy so the ONNX-only Windows runtime does not load PyTorch.
"""
from __future__ import annotations

from typing import Any

__all__ = [
    "PointDirectionInteractionScorer",
    "QueryCheckpointRuntime",
    "load_query_model",
]


def __getattr__(name: str) -> Any:
    if name == "PointDirectionInteractionScorer":
        from models.query_conditioned import (
            PointDirectionInteractionScorer,
        )

        return PointDirectionInteractionScorer
    if name in {"QueryCheckpointRuntime", "load_query_model"}:
        from models.runtime import QueryCheckpointRuntime, load_query_model

        return {
            "QueryCheckpointRuntime": QueryCheckpointRuntime,
            "load_query_model": load_query_model,
        }[name]
    raise AttributeError(name)
