"""CLI entrypoint for uncertainty-cascade-model-router."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import (
    CandidateResponse,
    CascadeRouter,
    ModelTier,
    RouterError,
    RoutingPolicy,
    TokenLogProb,
)


def _run_demo() -> Dict[str, Any]:
    tiers = [
        ModelTier("small-8b", input_cost_per_1k=0.0002, output_cost_per_1k=0.0006),
        ModelTier("mid-70b", input_cost_per_1k=0.0012, output_cost_per_1k=0.0030),
        ModelTier("frontier", input_cost_per_1k=0.0050, output_cost_per_1k=0.0150),
    ]
    router = CascadeRouter(tiers, RoutingPolicy(max_mean_entropy=0.45, min_prob_margin=0.25, max_session_cost=0.05))
    schema = {"type": "object", "required": ["status", "score"], "properties": {"status": {"type": "string"}, "score": {"type": "integer"}}}
    d1 = router.route(
        session_id="demo-session",
        candidates=[
            CandidateResponse("small-8b", '{"status": "ok"}', 400, 30, (TokenLogProb(-0.08, (-0.08, -2.9)),)),
            CandidateResponse("mid-70b", '{"status": "ok", "score": 94}', 400, 45, (TokenLogProb(-0.04, (-0.04, -3.8)),)),
            CandidateResponse("frontier", '{"status": "ok", "score": 96}', 400, 45, (TokenLogProb(-0.02, (-0.02, -4.2)),)),
        ],
        json_schema=schema,
    )
    return {"demo": True, "decision": d1.to_dict()}


def _run_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    tiers = [ModelTier(**t) for t in payload["tiers"]]
    policy = RoutingPolicy(**payload.get("policy", {}))
    router = CascadeRouter(tiers, policy)
    results = []
    for req in payload.get("requests", []):
        cands = []
        for c in req["candidates"]:
            lps = tuple(TokenLogProb(float(t["chosen_logprob"]), tuple(t.get("top_logprobs", []))) for t in c.get("token_logprobs", []))
            cands.append(CandidateResponse(c["tier_name"], c["text"], int(c["input_tokens"]), int(c["output_tokens"]), lps))
        res = router.route(req["session_id"], cands, json_schema=req.get("json_schema"))
        results.append(res.to_dict())
    return {"decisions": results}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="uncertainty-cascade-model-router",
        description="Route LLM prompts across tiers using log-prob entropy, JSON schema checks, and budgets.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in cascade escalation demo")
    parser.add_argument("--input", type=str, help="Path to JSON payload with tiers, policy, and requests")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        out = _run_demo()
    elif args.input:
        try:
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            out = _run_payload(payload)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, RouterError) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
    else:
        parser.error("Provide --demo or --input <path>")
        return 2

    if args.json or args.demo or args.input:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
