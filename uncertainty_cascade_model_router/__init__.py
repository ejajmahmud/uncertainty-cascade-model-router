"""Uncertainty-aware cascade model router with log-prob entropy, schema checks, and budgets."""
from .core import (
    CandidateResponse,
    CascadeRouter,
    ConfidenceMetrics,
    ModelTier,
    RouterError,
    RoutingDecision,
    RoutingPolicy,
    TierEvaluation,
    TokenLogProb,
    compute_confidence_metrics,
    validate_json_schema,
)

__version__ = "0.1.0"
__all__ = [
    "CandidateResponse",
    "CascadeRouter",
    "ConfidenceMetrics",
    "ModelTier",
    "RouterError",
    "RoutingDecision",
    "RoutingPolicy",
    "TierEvaluation",
    "TokenLogProb",
    "compute_confidence_metrics",
    "validate_json_schema",
]
