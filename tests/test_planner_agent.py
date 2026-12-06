"""Validate planner responses and the ordered execution handoff."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agentic_grasp_stack import workflow
from agentic_grasp_stack.grounding.agent import GroundingResult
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
    snapshots = [
        [{"label": "red cube", "position": {"x": 0.45, "y": -0.15}}],
        [{"label": "red cube", "position": {"x": 0.55, "y": 0.0}}],
    ]
    perception = Mock(side_effect=[{"detections": snapshot} for snapshot in snapshots])
    matched = GroundingResult(matched_index=0, matched_label="red cube", reasoning="", confidence="high")
    grounding = Mock(side_effect=[
        matched,
        GroundingResult(matched_index=None, matched_label=None, reasoning="ambiguous reference", confidence="low"),
    ])
    execute = Mock(return_value={"label": "red cube"})
    monkeypatch.setattr(workflow, "GraspEnv", lambda gui: env)
    monkeypatch.setattr(workflow, "run_perception_cycle", perception)
    monkeypatch.setattr(workflow, "resolve_reference", grounding)
    monkeypatch.setattr(workflow, "execute_pick_place", execute)

    with pytest.raises(ValueError, match="Step 2: ambiguous reference"):
        workflow.execute_plan(plan)

    assert grounding.call_args_list[0].args == ("red cube", snapshots[0])
    assert grounding.call_args_list[1].args == ("blue cube", snapshots[1])
    assert grounding.call_count == perception.call_count == 2
    execute.assert_called_once_with(env, snapshots[0], matched, (0.55, 0.0))
    env.close.assert_called_once()


def test_execution_stops_when_placement_fails(monkeypatch):
    plan = agent.PickPlacePlan(steps=[step(), step("blue cube")], explanation="")
    env = Mock()
    unmoved = [{"label": "red cube", "position": {"x": 0.45, "y": -0.15}}]
    grounding = Mock(return_value=GroundingResult(matched_index=0, matched_label="red cube", reasoning="", confidence="high"))
    execute = Mock(return_value=unmoved[0])
    monkeypatch.setattr(workflow, "GraspEnv", lambda gui: env)
    monkeypatch.setattr(workflow, "run_perception_cycle", lambda *args: {"detections": unmoved})
    monkeypatch.setattr(workflow, "resolve_reference", grounding)
    monkeypatch.setattr(workflow, "execute_pick_place", execute)

    with pytest.raises(ValueError, match="Step 1 verification failed"):
        workflow.execute_plan(plan)

    grounding.assert_called_once()
    assert execute.call_count == 2
    env.close.assert_called_once()


def test_retry_uses_new_index_for_same_cube(monkeypatch):
    plan = agent.PickPlacePlan(steps=[step()], explanation="")
    env = Mock()
    red = {"label": "red cube", "position": {"x": 0.45, "y": -0.15}}
    blue = {"label": "blue cube", "position": {"x": 0.60, "y": -0.15}}
    placed = {"label": "red cube", "position": {"x": 0.55, "y": 0.0}}
    first, missed, final = [red, blue], [blue, red], [blue, placed]
    observe = Mock(side_effect=[{"detections": data} for data in (first, missed, final)])
    grounding = Mock(return_value=GroundingResult(
        matched_index=0, matched_label="red cube", reasoning="", confidence="high"
    ))
    execute = Mock(return_value=red)
    report = Mock()
    monkeypatch.setattr(workflow, "GraspEnv", lambda gui: env)
    monkeypatch.setattr(workflow, "run_perception_cycle", observe)
    monkeypatch.setattr(workflow, "resolve_reference", grounding)
    monkeypatch.setattr(workflow, "execute_pick_place", execute)

    workflow.execute_plan(plan, report=report)

    grounding.assert_called_once_with("red cube", first)
    assert execute.call_count == 2
    assert execute.call_args.args[1] is missed
    assert execute.call_args.args[2].matched_index == 1
    assert execute.call_args.args[3] == (0.55, 0.0)
    assert [call.args[0] for call in report.call_args_list].count("replan") == 1


def test_planner_sends_current_labels_and_world_positions(monkeypatch):
    detection = {
        "label": "red cube",
        "position": {"x": 0.45, "y": -0.15, "z": 0.02},
        "box_px": {"x0": 10},
    }
    result = agent.PickPlacePlan(
        steps=[agent.BetweenStep(expression="green cube", first_color="red", second_color="blue")],
        explanation="",
    )
    client = Mock()
    client.messages.parse.return_value = SimpleNamespace(parsed_output=result)
    monkeypatch.setattr(agent, "get_client", lambda: client)

    assert agent.plan_instruction("Move green between red and blue", [detection]) is result
    message = client.messages.parse.call_args.kwargs["messages"][0]
    assert json.loads(message["content"]) == {
        "instruction": "Move green between red and blue",
        "detections": [{"label": "red cube", "position": detection["position"]}],
    }


def test_between_destination_uses_current_anchor_positions():
    move = agent.BetweenStep(expression="green cube", first_color="red", second_color="blue")
    detections = [
        {"label": "red cube", "position": {"x": 0.45, "y": -0.15}},
        {"label": "blue cube", "position": {"x": 0.60, "y": -0.15}},
    ]
    assert workflow.destination_xy(move, detections, "green cube") == pytest.approx((0.525, -0.15))

    detections[0]["position"]["y"] = 0.15
    assert workflow.destination_xy(move, detections, "green cube") == pytest.approx((0.525, 0.0))

    with pytest.raises(ValueError, match="moved cube"):
        workflow.destination_xy(move, detections, "red cube")
    with pytest.raises(ValueError, match="exactly one blue cube"):
        workflow.destination_xy(move, detections[:1], "green cube")
