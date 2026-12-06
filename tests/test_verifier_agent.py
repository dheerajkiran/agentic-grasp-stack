"""Regression coverage for visual placement verification."""

import pytest

from agentic_grasp_stack.verifier.agent import verify_placement


def detection(label, x, y=0.0):
    return {"label": label, "position": {"x": x, "y": y}}


@pytest.mark.parametrize(
    ("after", "expected_status", "expected_error"),
    [
        ([detection("red cube", 0.56)], "passed", 0.01),
        ([detection("blue cube", 0.55), detection("red cube", 0.45)], "failed", 0.10),
        ([detection("blue cube", 0.55)], "inconclusive", None),
        ([detection("red cube", 0.55), detection("red cube", 0.45)], "inconclusive", None),
    ],
)
def test_verification_uses_the_selected_cube(after, expected_status, expected_error):
    result = verify_placement("red cube", [detection("red cube", 0.45)], after, (0.55, 0.0))

    assert result.status == expected_status
    if expected_error is None:
        assert result.xy_error is None
    else:
        assert result.xy_error == pytest.approx(expected_error)
