"""Exercise grounding validation and SDK parsing without network access."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from agentic_grasp_stack.config.grounding_config import GROUNDING_CONFIG
from agentic_grasp_stack.grounding import agent as agent_module
from agentic_grasp_stack.grounding.agent import GroundingResult

DETECTIONS = [
    {
        "label": "red cube",
        "score": 0.9,
        "position": {"x": 0.45, "y": -0.15, "z": 0.02},
        "box_px": {"x0": 100.0, "y0": 100.0, "x1": 140.0, "y1": 140.0},
    },
    {
        "label": "blue cube",
        "score": 0.85,
        "position": {"x": 0.6, "y": 0.15, "z": 0.02},
        "box_px": {"x0": 300.0, "y0": 300.0, "x1": 340.0, "y1": 340.0},
    },
]


class _FakeMessages:
    def __init__(self, result: GroundingResult | None):
        self._result = result

    def parse(self, **kwargs):
        return SimpleNamespace(parsed_output=self._result)


class _FakeClient:
    def __init__(self, result: GroundingResult | None):
        self.messages = _FakeMessages(result)


def test_resolve_reference_returns_matched_detection(monkeypatch):
    canned = GroundingResult(
        matched_index=0,
        matched_label="red cube",
        reasoning="Only red object in the scene.",
        confidence="high",
    )
    monkeypatch.setattr(agent_module, "_get_client", lambda: _FakeClient(canned))

    result = agent_module.resolve_reference("the red block", DETECTIONS)

    assert result.matched_index == 0
    assert result.matched_label == "red cube"
    assert result.confidence == "high"


def test_resolve_reference_rejects_out_of_range_index(monkeypatch):
    hallucinated = GroundingResult(
        matched_index=5,
        matched_label="ghost cube",
        reasoning="hallucinated",
        confidence="high",
    )
    monkeypatch.setattr(agent_module, "_get_client", lambda: _FakeClient(hallucinated))

    result = agent_module.resolve_reference("the green block", DETECTIONS)

    assert result.matched_index is None
    assert result.matched_label is None
    assert result.confidence == "low"
    assert "out-of-range" in result.reasoning


def test_resolve_reference_passes_through_no_match(monkeypatch):
    no_match = GroundingResult(
        matched_index=None,
        matched_label=None,
        reasoning="No green object in the scene.",
        confidence="high",
    )
    monkeypatch.setattr(agent_module, "_get_client", lambda: _FakeClient(no_match))

    result = agent_module.resolve_reference("the green block", DETECTIONS)

    assert result.matched_index is None
    assert result.reasoning == "No green object in the scene."


@pytest.mark.parametrize(
    ("parsed_output", "reason"),
    [
        (None, "no structured grounding result"),
        (
            GroundingResult(
                matched_index=1,
                matched_label="red cube",
                reasoning="Only red cube.",
                confidence="high",
            ),
            "disagrees",
        ),
        (
            GroundingResult(
                matched_index=None,
                matched_label="red cube",
                reasoning="Ambiguous.",
                confidence="low",
            ),
            "disagrees",
        ),
    ],
)
def test_resolve_reference_rejects_missing_or_inconsistent_output(
    monkeypatch, parsed_output, reason
):
    monkeypatch.setattr(agent_module, "_get_client", lambda: _FakeClient(parsed_output))

    result = agent_module.resolve_reference("the red block", DETECTIONS)

    assert result.matched_index is None
    assert result.matched_label is None
    assert result.confidence == "low"
    assert reason in result.reasoning


def test_resolve_reference_parses_sdk_structured_response(monkeypatch):
    expected = GroundingResult(
        matched_index=0,
        matched_label="red cube",
        reasoning="Only red object in the scene.",
        confidence="high",
    )

    def respond(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/messages"
        assert body["model"] == GROUNDING_CONFIG.model_id
        assert body["output_config"]["format"]["type"] == "json_schema"
        assert "the red block" in body["messages"][0]["content"]
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": GROUNDING_CONFIG.model_id,
                "content": [{"type": "text", "text": expected.model_dump_json()}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 10},
            },
        )

    with anthropic.Anthropic(
        api_key="test-key",
        base_url="https://example.invalid",
        http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
    ) as client:
        monkeypatch.setattr(agent_module, "_get_client", lambda: client)
        assert agent_module.resolve_reference("the red block", DETECTIONS) == expected
