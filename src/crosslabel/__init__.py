"""RedCastle Crosslabel: highlight unsupported spans in an answer given its sources."""
from __future__ import annotations

__version__ = "0.1.0"

from .hallucination import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_REASON,
    PRODUCT,
    HallucinationDetector,
    HallucinationResult,
    HallucinationSpan,
    highlight_answer,
    route_model,
)

__all__ = [
    "__version__",
    "PRODUCT",
    "HallucinationDetector",
    "HallucinationResult",
    "HallucinationSpan",
    "highlight_answer",
    "route_model",
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_REASON",
]
