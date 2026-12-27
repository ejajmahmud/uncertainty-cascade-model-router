"""Unit tests for uncertainty-cascade-model-router."""
import io
import json
import unittest
from contextlib import redirect_stdout

from uncertainty_cascade_model_router import (
    CandidateResponse,
    CascadeRouter,
    ModelTier,
    RouterError,
    RoutingPolicy,
    TokenLogProb,
    compute_confidence_metrics,
    validate_json_schema,
)
from uncertainty_cascade_model_router.cli import main as cli_main


class TestUncertaintyCascadeModelRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.tiers = [
            ModelTier("small", 0.0002, 0.0006),
            ModelTier("frontier", 0.0050, 0.0150),
        ]

    def test_accepts_confident_valid_small_tier_without_escalation(self) -> None:
        router = CascadeRouter(self.tiers, RoutingPolicy(max_mean_entropy=0.5, min_prob_margin=0.3))
        schema = {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "integer"}}}
        decision = router.route(
            "s1",
            [
                CandidateResponse("small", '{"answer": 42}', 1000, 100, (TokenLogProb(-0.05, (-0.05, -3.5)),)),
                CandidateResponse("frontier", '{"answer": 42}', 1000, 100, (TokenLogProb(-0.01, (-0.01, -5.0)),)),
            ],
            json_schema=schema,
        )
        self.assertEqual(decision.selected_tier, "small")
        self.assertFalse(decision.escalated)
        self.assertGreater(decision.cost_saved, 0.0)

    def test_escalates_on_high_entropy_and_low_margin(self) -> None:
        router = CascadeRouter(self.tiers, RoutingPolicy(max_mean_entropy=0.4, min_prob_margin=0.3))
        ambiguous = TokenLogProb(-0.70, (-0.70, -0.75))
        confident = TokenLogProb(-0.03, (-0.03, -4.0))
        decision = router.route(
            "s2",
            [
                CandidateResponse("small", "maybe", 500, 50, (ambiguous,)),
                CandidateResponse("frontier", "definitely", 500, 50, (confident,)),
            ],
        )
        self.assertTrue(decision.escalated)
        self.assertEqual(decision.selected_tier, "frontier")
        self.assertIn("high_entropy", decision.evaluations[0].reasons)
        self.assertIn("low_margin", decision.evaluations[0].reasons)

    def test_escalates_on_schema_mismatch(self) -> None:
        router = CascadeRouter(self.tiers)
        schema = {"type": "object", "required": ["id"], "properties": {"id": {"type": "integer", "minimum": 1}}}
        decision = router.route(
            "s3",
            [
                CandidateResponse("small", '{"id": 0}', 200, 20, (TokenLogProb(-0.02, (-0.02, -4.0)),)),
                CandidateResponse("frontier", '{"id": 7}', 200, 20, (TokenLogProb(-0.02, (-0.02, -4.0)),)),
            ],
            json_schema=schema,
        )
        self.assertEqual(decision.selected_tier, "frontier")
        self.assertFalse(decision.evaluations[0].schema_valid)

    def test_budget_cap_blocks_frontier_escalation(self) -> None:
        router = CascadeRouter(self.tiers, RoutingPolicy(max_session_cost=0.002))
        decision = router.route(
            "s4",
            [
                CandidateResponse("small", "{bad", 1000, 100, (TokenLogProb(-0.8, (-0.8, -0.9)),)),
                CandidateResponse("frontier", '{"ok": true}', 1000, 200, (TokenLogProb(-0.02, (-0.02, -4.0)),)),
            ],
            json_schema={"type": "object", "required": ["ok"]},
        )
        self.assertTrue(decision.budget_capped)
        self.assertEqual(decision.selected_tier, "small")

    def test_confidence_metrics_and_schema_edge_cases(self) -> None:
        empty = compute_confidence_metrics(())
        self.assertEqual(empty.token_count, 0)
        ok, errs = validate_json_schema("not-json", {"type": "object"})
        self.assertFalse(ok)
        self.assertTrue(errs[0].startswith("invalid_json"))

    def test_error_handling_for_invalid_tiers_and_logprobs(self) -> None:
        with self.assertRaises(RouterError):
            CascadeRouter([])
        with self.assertRaises(RouterError):
            TokenLogProb(0.2)
        router = CascadeRouter(self.tiers)
        with self.assertRaises(RouterError):
            router.route("s5", [CandidateResponse("unknown", "hi", 10, 5)])

    def test_cli_demo_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertEqual(data["decision"]["selected_tier"], "mid-70b")


if __name__ == "__main__":
    unittest.main()
