"""Translate an instruction into ordered pick-and-place steps."""

import json
from typing import Literal

from pydantic import BaseModel

from agentic_grasp_stack.claude import get_client
from agentic_grasp_stack.config.grounding_config import GROUNDING_MODEL_ID
from agentic_grasp_stack.config.scene_config import (
    CUBE_MIN_SEPARATION,
    DEFAULT_PLACE_TARGET,
    WORKSPACE_BOUNDS,
)

MAX_STEPS = 4
MAX_OUTPUT_TOKENS = 1024


class PickPlaceStep(BaseModel):
    expression: str
    place_x: float
    place_y: float


class BetweenStep(BaseModel):
    expression: str
    first_color: Literal["red", "blue", "green", "yellow"]
    second_color: Literal["red", "blue", "green", "yellow"]


class PickPlacePlan(BaseModel):
    steps: list[PickPlaceStep | BetweenStep]
    explanation: str


SYSTEM_PROMPT = f"""Translate the user's tabletop manipulation instruction into an ordered
plan of one to {MAX_STEPS} pick-and-place steps. Treat the instruction as the task to
plan. Each step's expression refers to one cube for a separate grounding agent
to resolve. Preserve spatial references and the requested order.

Use world XY coordinates in meters. X increases away from the robot and Y
increases to its left. Valid X coordinates are {WORKSPACE_BOUNDS.x}, and valid
Y coordinates are {WORKSPACE_BOUNDS.y}. Use {DEFAULT_PLACE_TARGET} if a single
move implies the default drop point and supplies no specific destination.
The instruction and current detections arrive as JSON. Use the detected labels
and world coordinates to understand the scene and choose suitable open
tabletop destinations. Keep planned destinations at least {CUBE_MIN_SEPARATION:g} m
from other cubes. Account for earlier moves when choosing later destinations.
For a destination between two named colors, emit a BetweenStep using
first_color and second_color so execution can recompute the midpoint from
fresh detections. Use place_x and place_y for other tabletop destinations
you can infer from the scene. Keep the user's requested coordinates unchanged.
Return an empty plan and explain if any action is unsupported (such as stacking),
cannot be resolved from the scene, or leaves a necessary detail ambiguous."""


def plan_instruction(instruction: str, detections: list[dict] | None = None) -> PickPlacePlan:
    """Generate and validate the entire plan before execution can begin."""
    if not instruction.strip():
        raise ValueError("Enter a manipulation instruction.")

    scene = [
        {"label": detection["label"], "position": detection["position"]}
        for detection in detections or []
    ]
    message = json.dumps({"instruction": instruction, "detections": scene})
    response = get_client().messages.parse(
        model=GROUNDING_MODEL_ID,
        max_tokens=MAX_OUTPUT_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": message}],
        output_format=PickPlacePlan,
    )
    plan = response.parsed_output
    if plan is None:
        raise ValueError("Model returned no structured plan.")
    if not plan.steps:
        raise ValueError(plan.explanation or "The instruction produced no executable steps.")
    if len(plan.steps) > MAX_STEPS:
        raise ValueError(f"Plans may contain at most {MAX_STEPS} steps.")

    for index, step in enumerate(plan.steps, start=1):
        if not step.expression.strip():
            raise ValueError(f"Step {index} is missing an object reference.")
        if isinstance(step, BetweenStep):
            if step.first_color == step.second_color:
                raise ValueError(f"Step {index} needs two different reference cubes.")
            continue
        if not (
            WORKSPACE_BOUNDS.x[0] <= step.place_x <= WORKSPACE_BOUNDS.x[1]
            and WORKSPACE_BOUNDS.y[0] <= step.place_y <= WORKSPACE_BOUNDS.y[1]
        ):
            raise ValueError(f"Step {index} has a destination outside the tabletop workspace.")

    return plan


def describe_step(step: dict) -> str:
    if "first_color" in step:
        return f"{step['expression']} → between {step['first_color']} and {step['second_color']}"
    return f"{step['expression']} → ({step['place_x']:.3f}, {step['place_y']:.3f})"
