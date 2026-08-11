"""A sweep is hours of billable calls; one transient failure must not erase it.

The first real ablation run died 56 minutes in on an Anthropic socket timeout and
wrote nothing at all -- every completed arm was lost along with the money that paid
for it. Two causes: no retry on the vote-collection call, and no incremental
persistence.
"""

import pytest

from src.mh_research.evaluation.ablation import AblationConfig, AblationRunner


class _Boom(Exception):
    pass


@pytest.mark.asyncio
async def test_a_failing_arm_does_not_abort_the_sweep(monkeypatch):
    runner = AblationRunner.__new__(AblationRunner)
    runner._base_config = None
    runner._pricing_yaml = "configs/pricing.yaml"

    attempted = []

    async def fake_experiment(ablation, cases, gts):
        attempted.append(ablation.name)
        if ablation.name == "explodes":
            raise _Boom("transient provider timeout")
        return f"result:{ablation.name}"

    monkeypatch.setattr(runner, "run_experiment", fake_experiment)

    arms = [
        AblationConfig(name="first"),
        AblationConfig(name="explodes"),
        AblationConfig(name="third"),
    ]
    persisted = []
    results = await runner.run_sweep(arms, [], [], on_result=persisted.append)

    # The arm after the failure still ran.
    assert attempted == ["first", "explodes", "third"]
    assert results == ["result:first", "result:third"]
    # And every surviving arm was handed to the persistence callback as it finished,
    # not just at the end.
    assert persisted == ["result:first", "result:third"]


@pytest.mark.asyncio
async def test_on_result_fires_before_later_arms_run(monkeypatch):
    """Persistence must happen per arm, or a later crash still loses earlier work."""
    runner = AblationRunner.__new__(AblationRunner)
    runner._base_config = None
    runner._pricing_yaml = "configs/pricing.yaml"

    order = []

    async def fake_experiment(ablation, cases, gts):
        order.append(f"ran:{ablation.name}")
        return ablation.name

    monkeypatch.setattr(runner, "run_experiment", fake_experiment)
    await runner.run_sweep(
        [AblationConfig(name="a"), AblationConfig(name="b")], [], [],
        on_result=lambda r: order.append(f"saved:{r}"),
    )
    assert order == ["ran:a", "saved:a", "ran:b", "saved:b"]


def test_every_llm_call_site_uses_retry():
    """One unprotected call site is enough to kill a multi-hour run."""
    import pathlib
    import re

    offenders = []
    for path in pathlib.Path("src/mh_research").rglob("*.py"):
        in_retry_wrapper = False
        for i, line in enumerate(path.read_text().splitlines(), 1):
            # complete_with_retry's own body is the one place that must call
            # complete() directly -- it is what does the retrying.
            if "async def complete_with_retry" in line:
                in_retry_wrapper = True
                continue
            if in_retry_wrapper and line.strip().startswith(("def ", "async def ")):
                in_retry_wrapper = False
            if in_retry_wrapper:
                continue
            if re.search(r"await \S+\.complete\(", line) and "complete_with_retry" not in line:
                offenders.append(f"{path}:{i}")
    assert offenders == [], f"unprotected LLM calls: {offenders}"
