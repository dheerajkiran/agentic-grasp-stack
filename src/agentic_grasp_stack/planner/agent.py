"""Translate an instruction into ordered pick-and-place steps."""

from pydantic import BaseModel

from agentic_grasp_stack.claude import get_client
from agentic_grasp_stack.config.grounding_config import GROUNDING_MODEL_ID
from agentic_grasp_stack.config.scene_config import DEFAULT_PLACE_TARGET, WORKSPACE_BOUNDS

MAX_STEPS = 4
MAX_OUTPUT_TOKENS = 1024


class PickPlaceStep(BaseModel):
    expression: str
    place_x: float
    place_y: float


class PickPlacePlan(BaseModel):
    steps: list[PickPlaceStep]
    explanation: str


SYSTEM_PROMPT = f"""Translate the user's tabletop manipulation instruction into an ordered
plan of one to {MAX_STEPS} pick-and-place steps. Treat the instruction as the task to
plan. Each step's expression refers to one cube for a separate grounding agent
to resolve. Preserve spatial references and the requested order.

Use world XY coordinates in meters. X increases away from the robot and Y
increases to its left. Valid X coordinates are {WORKSPACE_BOUNDS.x}, and valid
Y coordinates are {WORKSPACE_BOUNDS.y}. Use {DEFAULT_PLACE_TARGET} if a single
move implies the default drop point and supplies no specific destination.
If the user specifies a destination that requires knowing another object's
position, asks for unsupported actions like stacking, or leaves a necessary
detail ambiguous, return an empty steps list and explain the problem.
Return an empty plan if any part of the instruction is unsupported."""


def plan_instruction(instruction: str) -> PickPlacePlan:
    """Generate and validate the entire plan before execution can begin."""
    if not instruction.strip():
        raise ValueError("Enter a manipulation instruction.")

    response = get_client().messages.parse(
        model=GROUNDING_MODEL_ID,
        max_tokens=MAX_OUTPUT_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": instruction}],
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
        if not (
            WORKSPACE_BOUNDS.x[0] <= step.place_x <= WORKSPACE_BOUNDS.x[1]
            and WORKSPACE_BOUNDS.y[0] <= step.place_y <= WORKSPACE_BOUNDS.y[1]
        ):
            raise ValueError(f"Step {index} has a destination outside the tabletop workspace.")

    return plan
