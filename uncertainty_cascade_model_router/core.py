"""Core uncertainty metrics, lightweight JSON schema validation, and budget-capped cascade routing."""
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


class RouterError(ValueError):
    """Raised on invalid model tier definitions, candidates, or session budgets."""


@dataclass(frozen=True)
class ModelTier:
    """Pricing and ordering metadata for a model tier in the cascade."""

    name: str
    input_cost_per_1k: float
    output_cost_per_1k: float

    def __post_init__(self) -> None:
        if not self.name:
            raise RouterError("ModelTier name must be non-empty.")
        if self.input_cost_per_1k < 0 or self.output_cost_per_1k < 0:
            raise RouterError("ModelTier costs must be non-negative.")

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1000.0) * self.input_cost_per_1k + (
            output_tokens / 1000.0
        ) * self.output_cost_per_1k


@dataclass(frozen=True)
class TokenLogProb:
    """Top-k log probabilities (natural log) for a generated token."""

    chosen_logprob: float
    top_logprobs: Tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.chosen_logprob > 0.0:
            raise RouterError("chosen_logprob must be <= 0.0 (natural log probability).")
        for lp in self.top_logprobs:
            if lp > 0.0:
                raise RouterError("top_logprobs entries must be <= 0.0.")


@dataclass(frozen=True)
class CandidateResponse:
    """Observed response from a specific model tier."""

    tier_name: str
    text: str
    input_tokens: int
    output_tokens: int
    token_logprobs: Tuple[TokenLogProb, ...] = ()

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise RouterError("Token counts must be non-negative.")


@dataclass(frozen=True)
class RoutingPolicy:
    """Thresholds governing when to accept vs escalate a model tier output."""

    max_mean_entropy: float = 0.50
    min_prob_margin: float = 0.20
    max_perplexity: float = 2.20
    require_valid_json: bool = False
    max_session_cost: float = 1.0

    def __post_init__(self) -> None:
        if self.max_mean_entropy < 0 or self.max_perplexity < 1.0 or self.max_session_cost <= 0:
            raise RouterError("Invalid RoutingPolicy threshold values.")


@dataclass(frozen=True)
class ConfidenceMetrics:
    mean_entropy: float
    min_margin: float
    mean_margin: float
    perplexity: float
    token_count: int


@dataclass(frozen=True)
class TierEvaluation:
    tier_name: str
    accepted: bool
    reasons: Tuple[str, ...]
    cost: float
    schema_valid: bool
    schema_errors: Tuple[str, ...]
    confidence: ConfidenceMetrics


@dataclass(frozen=True)
class RoutingDecision:
    session_id: str
    selected_tier: str
    selected_text: str
    escalated: bool
    budget_capped: bool
    total_cost: float
    frontier_baseline_cost: float
    cost_saved: float
    session_spent_after: float
    evaluations: Tuple[TierEvaluation, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "selected_tier": self.selected_tier,
            "escalated": self.escalated,
            "budget_capped": self.budget_capped,
            "total_cost": round(self.total_cost, 6),
            "frontier_baseline_cost": round(self.frontier_baseline_cost, 6),
            "cost_saved": round(self.cost_saved, 6),
            "session_spent_after": round(self.session_spent_after, 6),
            "evaluations": [
                {
                    "tier_name": ev.tier_name,
                    "accepted": ev.accepted,
                    "reasons": list(ev.reasons),
                    "cost": round(ev.cost, 6),
                    "schema_valid": ev.schema_valid,
                    "schema_errors": list(ev.schema_errors),
                    "mean_entropy": round(ev.confidence.mean_entropy, 4),
                    "min_margin": round(ev.confidence.min_margin, 4),
                    "perplexity": round(ev.confidence.perplexity, 4),
                }
                for ev in self.evaluations
            ],
        }


def compute_confidence_metrics(logprobs: Sequence[TokenLogProb]) -> ConfidenceMetrics:
    """Compute Shannon entropy, top-1 vs top-2 probability margin, and perplexity."""
    if not logprobs:
        return ConfidenceMetrics(0.0, 1.0, 1.0, 1.0, 0)

    entropies: List[float] = []
    margins: List[float] = []
    nll_sum = 0.0

    for tok in logprobs:
        nll_sum += -tok.chosen_logprob
        raw_lps = list(tok.top_logprobs) if tok.top_logprobs else [tok.chosen_logprob]
        probs = sorted((min(1.0, math.exp(lp)) for lp in raw_lps), reverse=True)
        total_p = sum(probs)
        tail_p = max(0.0, 1.0 - total_p)
        ent = 0.0
        for p in probs:
            if p > 1e-12:
                ent -= p * math.log(p)
        if tail_p > 1e-12:
            ent -= tail_p * math.log(tail_p)
        entropies.append(ent)

        p1 = probs[0]
        p2 = probs[1] if len(probs) > 1 else tail_p
        margins.append(p1 - p2)

    count = len(logprobs)
    perplexity = math.exp(min(20.0, nll_sum / count))
    return ConfidenceMetrics(
        mean_entropy=sum(entropies) / count,
        min_margin=min(margins),
        mean_margin=sum(margins) / count,
        perplexity=perplexity,
        token_count=count,
    )


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _validate_node(value: Any, schema: Dict[str, Any], path: str, errors: List[str]) -> None:
    expected_type = schema.get("type")
    if isinstance(expected_type, str) and not _matches_type(value, expected_type):
        errors.append(f"{path}: expected type '{expected_type}'")
        return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value not in enum {schema['enum']}")
    if isinstance(value, str) and "minLength" in schema and len(value) < int(schema["minLength"]):
        errors.append(f"{path}: string shorter than minLength {schema['minLength']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required key '{req}'")
        props = schema.get("properties", {})
        for k, subschema in props.items():
            if k in value and isinstance(subschema, dict):
                _validate_node(value[k], subschema, f"{path}.{k}", errors)
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for idx, elem in enumerate(value):
            _validate_node(elem, schema["items"], f"{path}[{idx}]", errors)


def validate_json_schema(text: str, schema: Optional[Dict[str, Any]]) -> Tuple[bool, Tuple[str, ...]]:
    """Parse JSON text and validate against a lightweight JSON schema dict."""
    if schema is None:
        return True, ()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, (f"invalid_json: {exc.msg}",)
    errors: List[str] = []
    _validate_node(parsed, schema, "$", errors)
    return len(errors) == 0, tuple(errors)


class CascadeRouter:
    """Routes requests across ordered model tiers using uncertainty, schema, and cost budgets."""

    def __init__(self, tiers: Sequence[ModelTier], policy: Optional[RoutingPolicy] = None) -> None:
        if not tiers:
            raise RouterError("At least one ModelTier is required.")
        seen = set()
        for t in tiers:
            if t.name in seen:
                raise RouterError(f"Duplicate ModelTier name: '{t.name}'.")
            seen.add(t.name)
        self.tiers: Tuple[ModelTier, ...] = tuple(tiers)
        self._tier_map: Dict[str, ModelTier] = {t.name: t for t in tiers}
        self._tier_order: Dict[str, int] = {t.name: i for i, t in enumerate(tiers)}
        self.policy: RoutingPolicy = policy or RoutingPolicy()
        self._session_spend: Dict[str, float] = {}

    def session_spend(self, session_id: str) -> float:
        return self._session_spend.get(session_id, 0.0)

    def route(
        self,
        session_id: str,
        candidates: Sequence[CandidateResponse],
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> RoutingDecision:
        if not session_id:
            raise RouterError("session_id must be non-empty.")
        if not candidates:
            raise RouterError("At least one CandidateResponse is required.")

        for c in candidates:
            if c.tier_name not in self._tier_map:
                raise RouterError(f"Unknown tier '{c.tier_name}' in candidates.")

        ordered = sorted(candidates, key=lambda c: self._tier_order[c.tier_name])
        spent_so_far = self._session_spend.get(session_id, 0.0)
        remaining = max(0.0, self.policy.max_session_cost - spent_so_far)

        evaluations: List[TierEvaluation] = []
        total_cost = 0.0
        selected: Optional[CandidateResponse] = None
        budget_capped = False

        for idx, cand in enumerate(ordered):
            tier = self._tier_map[cand.tier_name]
            step_cost = tier.estimate_cost(cand.input_tokens, cand.output_tokens)

            if idx > 0 and (total_cost + step_cost) > remaining + 1e-12:
                budget_capped = True
                break

            total_cost += step_cost
            conf = compute_confidence_metrics(cand.token_logprobs)
            require_schema = json_schema is not None or self.policy.require_valid_json
            schema_ok, schema_errs = validate_json_schema(cand.text, json_schema if require_schema else None)

            reasons: List[str] = []
            if not schema_ok:
                reasons.append("schema_invalid")
            if conf.mean_entropy > self.policy.max_mean_entropy:
                reasons.append("high_entropy")
            if conf.min_margin < self.policy.min_prob_margin:
                reasons.append("low_margin")
            if conf.perplexity > self.policy.max_perplexity:
                reasons.append("high_perplexity")

            accepted = len(reasons) == 0
            evaluations.append(
                TierEvaluation(
                    tier_name=cand.tier_name,
                    accepted=accepted,
                    reasons=tuple(reasons),
                    cost=step_cost,
                    schema_valid=schema_ok,
                    schema_errors=schema_errs,
                    confidence=conf,
                )
            )
            selected = cand
            if accepted:
                break

        if selected is None:
            selected = ordered[0]
            tier0 = self._tier_map[selected.tier_name]
            total_cost = tier0.estimate_cost(selected.input_tokens, selected.output_tokens)

        self._session_spend[session_id] = spent_so_far + total_cost
        frontier_tier = self.tiers[-1]
        frontier_cost = frontier_tier.estimate_cost(selected.input_tokens, selected.output_tokens)

        return RoutingDecision(
            session_id=session_id,
            selected_tier=selected.tier_name,
            selected_text=selected.text,
            escalated=len(evaluations) > 1,
            budget_capped=budget_capped,
            total_cost=total_cost,
            frontier_baseline_cost=frontier_cost,
            cost_saved=frontier_cost - total_cost,
            session_spent_after=self._session_spend[session_id],
            evaluations=tuple(evaluations),
        )
