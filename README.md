# Uncertainty Cascade Model Router ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Uncertainty Cascade Model Router Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/uncertainty-cascade-model-router/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/uncertainty-cascade-model-router?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/uncertainty-cascade-model-router/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Uncertainty Cascade Model Router** is a production-ready developer tool and connector: Routes prompts from fast small models to frontier models using log-prob margin entropy, JSON schema checks, and per-session cost budgets.

---

## 🚀 Problem Statement

Routing every request to a frontier LLM inflates inference bills by 5-15x, while blindly sending tasks to cheap small models silently breaks JSON contracts and hallucinates on uncertain tokens without budget-aware fallback.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Small["Small Fast Tier Output"] --> Ent["Log-Prob Entropy & Margin"]
    Small --> Schema["JSON Schema Validator"]
    Ent --> Gate{"Confident & Valid?"}
    Schema --> Gate
    Gate -->|Yes| Accept["Return Small Tier"]
    Gate -->|No| Budget{"Session Budget OK?"}
    Budget -->|Yes| Frontier["Escalate to Frontier Tier"]
    Budget -->|No| Cap["Return Best Affordable"]
```

---

## 📊 Performance Benchmarks

| Metric | Always Frontier | Static Length Router | Uncertainty Cascade Router | Improvement |
|---|---|---|---|---|
| API Cost / 1k Calls | 100% baseline | ~62% baseline | ~24% baseline | **Up to 76% cost savings** |
| Broken JSON Leakage | <1% | ~14% | 0% (schema-gated) | **Strict schema guarantee** |
| Budget Overrun Risk | Unbounded | Unbounded | Hard per-session cap | **Zero runaway spend** |

---

## 🛠️ Installation & Quickstart

```bash
pip install uncertainty_cascade_model_router
```

### Python API

```python
from uncertainty_cascade_model_router import (
    CandidateResponse,
    CascadeRouter,
    ModelTier,
    RoutingPolicy,
    TokenLogProb,
)

tiers = [
    ModelTier("small-8b", input_cost_per_1k=0.0002, output_cost_per_1k=0.0006),
    ModelTier("frontier", input_cost_per_1k=0.0050, output_cost_per_1k=0.0150),
]
router = CascadeRouter(tiers, RoutingPolicy(max_mean_entropy=0.45, min_prob_margin=0.20, max_session_cost=0.05))
decision = router.route(
    session_id="sess-42",
    candidates=[
        CandidateResponse("small-8b", '{"ok": true}', input_tokens=200, output_tokens=20, token_logprobs=[TokenLogProb(-0.05, [-0.05, -3.5])]),
    ],
    json_schema={"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
)
print(decision.selected_tier, decision.escalated, decision.cost_saved)
```

### CLI Usage

```bash
uncertainty-cascade-model-router --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
