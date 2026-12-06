"""Validate planner responses and the ordered execution handoff."""

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import run_planner_agent as cli
from agentic_grasp_stack.planner import agent


def step(expression="red cube", x=0.55):
    return agent.PickPlaceStep(expression=expression, place_x=x, place_y=0.0)


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ([], "Stacking is unsupported"),
        ([step()] * 5, "at most"),
        ([step(" ")], "missing an object reference"),
        ([step(), step(x=float("nan"))], "Step 2 has a destination outside"),
    ],
)
def test_planner_rejects_invalid_plan(monkeypatch, steps, message):
    client = Mock()
    client.messages.parse.return_value = SimpleNamespace(
        parsed_output=agent.PickPlacePlan(steps=steps, explanation="Stacking is unsupported")
    )
    monkeypatch.setattr(agent, "get_client", lambda: client)

    with pytest.raises(ValueError, match=message):
        agent.plan_instruction("Move the cubes.")


def test_execution_refreshes_detections_and_stops_at_unresolved_step(monkeypatch):
    plan = agent.PickPlacePlan(steps=[step(), step("blue cube"), step("green cube")], explanation="")
    env = Mock()
    snapshots = [[{"label": "initial"}], [{"label": "after first move"}]]
    perception = Mock(side_effect=[{"detections": snapshot} for snapshot in snapshots])
    matched = SimpleNamespace(matched_index=0)
    grounding = Mock(side_effect=[
        matched,
        SimpleNamespace(matched_index=None, reasoning="ambiguous reference"),
    ])
    execute = Mock(return_value={"label": "red cube"})
    monkeypatch.setattr(cli, "GraspEnv", lambda gui: env)
    monkeypatch.setattr(cli, "run_perception_cycle", perception)
    monkeypatch.setattr(cli, "resolve_reference", grounding)
    monkeypatch.setattr(cli, "execute_pick_place", execute)

    with pytest.raises(ValueError, match="Step 2: ambiguous reference"):
        cli.execute_plan(plan, Namespace(headless=True, randomize=False, seed=None))

    assert grounding.call_args_list[0].args == ("red cube", snapshots[0])
    assert grounding.call_args_list[1].args == ("blue cube", snapshots[1])
    assert grounding.call_count == perception.call_count == 2
    execute.assert_called_once_with(env, snapshots[0], matched, (0.55, 0.0))
    env.close.assert_called_once()
