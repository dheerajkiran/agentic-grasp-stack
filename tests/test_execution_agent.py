"""Regression guard for the handoff from a grounded detection to motion."""

from unittest.mock import Mock

import pytest

from agentic_grasp_stack.execution import agent
from agentic_grasp_stack.grounding.agent import GroundingResult


@pytest.fixture
def detections():
    return [
        {"label": "red cube", "position": {"x": 0.452, "y": -0.149, "z": 0.01}},
        {"label": "blue cube", "position": {"x": 0.598, "y": -0.151, "z": 0.01}},
    ]


def test_execution_passes_grounded_world_pose_to_motion(monkeypatch, detections):
    motion = Mock()
    monkeypatch.setattr(agent, "run_pick_place_at_pose", motion)
    env = object()
    grounding = GroundingResult(
        matched_index=1, matched_label="blue cube", reasoning="", confidence="high"
    )

    picked = agent.execute_pick_place(env, detections, grounding, (0.55, 0.0))

    assert picked is detections[1]
    motion.assert_called_once_with(env, (0.598, -0.151, 0.01), (0.55, 0.0))


def test_execution_rejects_occupied_destination_before_moving(monkeypatch, detections):
    motion = Mock()
    monkeypatch.setattr(agent, "run_pick_place_at_pose", motion)
    grounding = GroundingResult(
        matched_index=1, matched_label="blue cube", reasoning="", confidence="high"
    )

    with pytest.raises(ValueError, match="too close"):
        agent.execute_pick_place(object(), detections, grounding, (0.45, -0.15))

    motion.assert_not_called()
