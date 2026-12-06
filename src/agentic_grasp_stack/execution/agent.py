"""Execute one grounded pick-and-place command in the active simulation."""

from math import dist

from agentic_grasp_stack.config.scene_config import CUBE_MIN_SEPARATION, WORKSPACE_BOUNDS
from agentic_grasp_stack.grounding.agent import GroundingResult
from agentic_grasp_stack.sim.env import GraspEnv
from agentic_grasp_stack.sim.motion import run_pick_place_at_pose


def execute_pick_place(
    env: GraspEnv,
    detections: list[dict],
    grounding: GroundingResult,
    place_xy: tuple[float, float],
) -> dict:
    """Use the matching detection from the snapshot supplied to grounding."""
    index = grounding.matched_index
    if index is None or not 0 <= index < len(detections):
        raise ValueError("Execution requires a grounded detection.")

    picked = detections[index]
    if picked["label"] != grounding.matched_label:
        raise ValueError("Grounding label disagrees with the selected detection.")

    x, y = place_xy
    if not (WORKSPACE_BOUNDS.x[0] <= x <= WORKSPACE_BOUNDS.x[1]
            and WORKSPACE_BOUNDS.y[0] <= y <= WORKSPACE_BOUNDS.y[1]):
        raise ValueError("Destination must be inside the tabletop workspace.")

    for other_index, detection in enumerate(detections):
        if other_index == index:
            continue
        position = detection["position"]
        if dist(place_xy, (position["x"], position["y"])) < CUBE_MIN_SEPARATION:
            raise ValueError(f"Destination is too close to {detection['label']!r}.")

    position = picked["position"]
    run_pick_place_at_pose(env, (position["x"], position["y"], position["z"]), place_xy)
    return picked
