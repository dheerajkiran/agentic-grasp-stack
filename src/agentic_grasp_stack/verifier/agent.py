"""Verify a tabletop placement from a fresh perception snapshot."""

from dataclasses import dataclass
from math import dist, isfinite
from typing import Literal

PLACEMENT_XY_TOLERANCE = 0.02


@dataclass(frozen=True)
class PlacementVerification:
    status: Literal["passed", "failed", "inconclusive"]
    detail: str
    xy_error: float | None = None


def verify_placement(
    label: str,
    before: list[dict],
    after: list[dict],
    target_xy: tuple[float, float],
) -> PlacementVerification:
    """Measure the selected cube's XY error using its unique detection label."""
    if sum(detection["label"] == label for detection in before) != 1:
        return PlacementVerification("inconclusive", f"{label!r} was ambiguous before the move.")

    matches = [detection for detection in after if detection["label"] == label]
    if not matches:
        return PlacementVerification("inconclusive", f"{label!r} was not detected after the move.")
    if len(matches) > 1:
        return PlacementVerification("inconclusive", f"{label!r} was ambiguous after the move.")

    position = matches[0]["position"]
    error = dist((position["x"], position["y"]), target_xy)
    if not isfinite(error):
        return PlacementVerification("inconclusive", f"{label!r} has an invalid measured position.")

    status = "passed" if error <= PLACEMENT_XY_TOLERANCE else "failed"
    return PlacementVerification(
        status,
        f"{label!r} is {error * 1000:.1f} mm from the target "
        f"(tolerance {PLACEMENT_XY_TOLERANCE * 1000:.0f} mm).",
        error,
    )
