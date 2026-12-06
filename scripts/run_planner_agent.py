"""Plan a tabletop instruction and optionally execute it in PyBullet."""

import argparse
import sys

import anthropic

from agentic_grasp_stack.execution.agent import execute_pick_place
from agentic_grasp_stack.grounding.agent import resolve_reference
from agentic_grasp_stack.perception.agent import run_perception_cycle
from agentic_grasp_stack.planner.agent import PickPlacePlan, plan_instruction
from agentic_grasp_stack.sim.env import GraspEnv


def execute_plan(plan: PickPlacePlan, args: argparse.Namespace) -> None:
    env = GraspEnv(gui=not args.headless)
    try:
        env.connect()
        env.reset(randomize=args.randomize, seed=args.seed)
        for index, step in enumerate(plan.steps, start=1):
            detections = run_perception_cycle(env.get_rgb_image(), env.surface_z)["detections"]
            if not detections:
                raise ValueError(f"Step {index}: no objects detected.")
            grounding = resolve_reference(step.expression, detections)
            if grounding.matched_index is None:
                raise ValueError(f"Step {index}: {grounding.reasoning}")
            try:
                picked = execute_pick_place(env, detections, grounding, (step.place_x, step.place_y))
            except ValueError as exc:
                raise ValueError(f"Step {index}: {exc}") from exc
            print(f"Step {index} motion completed for {picked['label']!r}.")
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", required=True, help="natural-language tabletop task")
    parser.add_argument("--execute", action="store_true", help="execute the generated plan")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    try:
        plan = plan_instruction(args.instruction)
        for index, step in enumerate(plan.steps, start=1):
            print(f"{index}. {step.expression!r} → ({step.place_x:.3f}, {step.place_y:.3f})")
        if args.execute:
            execute_plan(plan, args)
    except (ValueError, anthropic.APIError) as exc:
        print(f"PLANNER STOPPED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
