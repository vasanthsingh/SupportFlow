"""Every chaos experiment and every evaluation scenario as a test (each runs in its own isolated database).

Slower than the rest (~1-2 min). Skip with:  pytest -m "not scenario"
"""

from __future__ import annotations

import pytest

from app.chaos import EXPERIMENTS, run_experiment
from app.evaluation import SCENARIOS, run_scenario

pytestmark = [pytest.mark.asyncio(loop_scope="session"), pytest.mark.scenario]


@pytest.mark.parametrize("experiment_id", list(EXPERIMENTS))
async def test_chaos_experiment(env, experiment_id):
    result = await run_experiment(experiment_id, env, store=False)
    failed = [f"{c['name']} -> {c['detail']}" for c in result["checks"] if not c["passed"]]
    assert result["passed"], failed


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.id for s in SCENARIOS])
async def test_evaluation_scenario(env, scenario):
    result = await run_scenario(scenario, env)
    failed = [f"{g['metric']}: {g['detail']}" for g in result["grades"] if g["passed"] is False]
    assert result["passed"], result.get("error") or failed
