"""Run a plan through perception, grounding, execution, and verification."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict

from agentic_grasp_stack.execution.agent import execute_pick_place
from agentic_grasp_stack.grounding.agent import resolve_reference
from agentic_grasp_stack.perception.agent import run_perception_cycle
from agentic_grasp_stack.planner.agent import BetweenStep, PickPlacePlan, PickPlaceStep, plan_instruction
from agentic_grasp_stack.sim.env import GraspEnv
from agentic_grasp_stack.verifier.agent import verify_placement


MAX_PLACEMENT_RETRIES = 1


@contextmanager
def open_scene(
    *, headless: bool = True, randomize: bool = False, seed: int | None = None
) -> Iterator[GraspEnv]:
    env = GraspEnv(gui=not headless)
    try:
        env.connect()
        env.reset(randomize=randomize, seed=seed)
        yield env
    finally:
        env.close()


def observe_scene(env: GraspEnv, report: Callable[[str, dict], None] | None) -> list[dict]:
    observation = run_perception_cycle(env.get_rgb_image(), env.surface_z)
    if report is not None:
        report("perception", observation)
    return observation["detections"]


def run_instruction_in_scene(
    instruction: str,
    env: GraspEnv,
    *,
    execute: bool = True,
    report: Callable[[str, dict], None] | None = None,
) -> None:
    if not instruction.strip():
        raise ValueError("Enter a manipulation instruction.")
    detections = observe_scene(env, report)
    plan = plan_instruction(instruction, detections)
    if report is not None:
        report("plan", plan.model_dump())
    if execute:
        execute_plan_in_scene(plan, env, report=report, initial_detections=detections)


def destination_xy(
    step: BetweenStep | PickPlaceStep, detections: list[dict], moved_label: str
) -> tuple[float, float]:
    if isinstance(step, PickPlaceStep):
        return step.place_x, step.place_y

    positions = []
    for color in (step.first_color, step.second_color):
        label = f"{color} cube"
        if label == moved_label:
            raise ValueError("The moved cube cannot also be a destination reference.")
        matches = [detection["position"] for detection in detections if detection["label"] == label]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {label} to locate the midpoint.")
        positions.append(matches[0])
    first, second = positions
    return (first["x"] + second["x"]) / 2, (first["y"] + second["y"]) / 2


def execute_plan(
    plan: PickPlacePlan,
    *,
    headless: bool = True,
    randomize: bool = False,
    seed: int | None = None,
    report: Callable[[str, dict], None] | None = None,
) -> None:
    """Run ordered steps, retrying a measured miss with a fresh pick pose."""
    with open_scene(headless=headless, randomize=randomize, seed=seed) as env:
        execute_plan_in_scene(plan, env, report=report)


def execute_plan_in_scene(
    plan: PickPlacePlan,
    env: GraspEnv,
    *,
    report: Callable[[str, dict], None] | None = None,
    initial_detections: list[dict] | None = None,
) -> None:
    """Execute against the current scene without resetting cube positions."""
    def publish(stage: str, **data) -> None:
        if report is not None:
            report(stage, data)

    observation_pose = env.robot.get_ee_pose()
    detections = initial_detections if initial_detections is not None else observe_scene(env, report)
    for index, step in enumerate(plan.steps, start=1):
        if not detections:
            raise ValueError(f"Step {index}: no objects detected.")
        grounding = resolve_reference(step.expression, detections)
        publish("grounding", step=index, expression=step.expression, **grounding.model_dump())
        if grounding.matched_index is None:
            raise ValueError(f"Step {index}: {grounding.reasoning}")

        for attempt in range(1, MAX_PLACEMENT_RETRIES + 2):
            try:
                target_xy = destination_xy(step, detections, grounding.matched_label)
                picked = execute_pick_place(env, detections, grounding, target_xy)
            except ValueError as exc:
                raise ValueError(f"Step {index}: {exc}") from exc
            publish("execution", step=index, attempt=attempt, label=picked["label"],
                    target_xy=target_xy)

            env.robot.move_to_pose(observation_pose.position, observation_pose.orientation)
            after = observe_scene(env, report)
            try:
                target_xy = destination_xy(step, after, picked["label"])
            except ValueError as exc:
                detail = f"Step {index} verification inconclusive: {exc}"
                publish("verification", step=index, attempt=attempt, status="inconclusive",
                        detail=detail, xy_error=None)
                raise ValueError(detail) from exc
            verification = verify_placement(picked["label"], detections, after, target_xy)
            detail = f"Step {index} verification {verification.status}: {verification.detail}"
            publish("verification", step=index, attempt=attempt,
                    **(asdict(verification) | {"detail": detail}))
            detections = after
            if verification.status == "passed":
                break
            if verification.status == "inconclusive" or attempt > MAX_PLACEMENT_RETRIES:
                raise ValueError(detail)

            # A measured miss guarantees one matching label in the new snapshot.
            matched_index = next(
                i for i, detection in enumerate(detections)
                if detection["label"] == picked["label"]
            )
            grounding = grounding.model_copy(update={"matched_index": matched_index})
            publish("replan", step=index, attempt=attempt + 1, label=picked["label"],
                    target_xy=target_xy, detail=f"Step {index}: retrying from the observed pose.")
