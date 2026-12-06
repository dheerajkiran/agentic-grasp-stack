"""Run a plan through perception, grounding, execution, and verification."""

from collections.abc import Callable
from dataclasses import asdict

from agentic_grasp_stack.execution.agent import execute_pick_place
from agentic_grasp_stack.grounding.agent import resolve_reference
from agentic_grasp_stack.perception.agent import run_perception_cycle
from agentic_grasp_stack.planner.agent import PickPlacePlan
from agentic_grasp_stack.sim.env import GraspEnv
from agentic_grasp_stack.verifier.agent import verify_placement


MAX_PLACEMENT_RETRIES = 1


def execute_plan(
    plan: PickPlacePlan,
    *,
    headless: bool = True,
    randomize: bool = False,
    seed: int | None = None,
    report: Callable[[str, dict], None] | None = None,
) -> None:
    """Run ordered steps, retrying a measured miss with a fresh pick pose."""
    env = GraspEnv(gui=not headless)
    try:
        env.connect()
        env.reset(randomize=randomize, seed=seed)
        execute_plan_in_scene(plan, env, report=report)
    finally:
        env.close()


def execute_plan_in_scene(
    plan: PickPlacePlan,
    env: GraspEnv,
    *,
    report: Callable[[str, dict], None] | None = None,
) -> None:
    """Execute against the current scene without resetting cube positions."""
    def publish(stage: str, **data) -> None:
        if report is not None:
            report(stage, data)

    def observe(env: GraspEnv) -> list[dict]:
        observation = run_perception_cycle(env.get_rgb_image(), env.surface_z)
        publish("perception", **observation)
        return observation["detections"]

    observation_pose = env.robot.get_ee_pose()
    detections = observe(env)
    for index, step in enumerate(plan.steps, start=1):
        if not detections:
            raise ValueError(f"Step {index}: no objects detected.")
        grounding = resolve_reference(step.expression, detections)
        publish("grounding", step=index, expression=step.expression, **grounding.model_dump())
        if grounding.matched_index is None:
            raise ValueError(f"Step {index}: {grounding.reasoning}")

        target_xy = (step.place_x, step.place_y)
        for attempt in range(1, MAX_PLACEMENT_RETRIES + 2):
            try:
                picked = execute_pick_place(env, detections, grounding, target_xy)
            except ValueError as exc:
                raise ValueError(f"Step {index}: {exc}") from exc
            publish("execution", step=index, attempt=attempt, label=picked["label"],
                    target_xy=target_xy)

            env.robot.move_to_pose(observation_pose.position, observation_pose.orientation)
            after = observe(env)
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
