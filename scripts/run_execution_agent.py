"""Detect, ground and execute one pick-and-place in the same PyBullet scene."""

import argparse
import sys

from agentic_grasp_stack.config.scene_config import DEFAULT_PLACE_TARGET
from agentic_grasp_stack.execution.agent import execute_pick_place
from agentic_grasp_stack.grounding.agent import resolve_reference
from agentic_grasp_stack.perception.agent import run_perception_cycle
from agentic_grasp_stack.sim.env import GraspEnv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expression", required=True, help="referring expression for the cube")
    parser.add_argument("--place-x", type=float, default=DEFAULT_PLACE_TARGET[0])
    parser.add_argument("--place-y", type=float, default=DEFAULT_PLACE_TARGET[1])
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    env = GraspEnv(gui=not args.headless)
    try:
        env.connect()
        env.reset(randomize=args.randomize, seed=args.seed)
        detections = run_perception_cycle(env.get_rgb_image(), env.surface_z)["detections"]
        if not detections:
            print("EXECUTION SKIPPED: no objects detected.", file=sys.stderr)
            return 1

        grounding = resolve_reference(args.expression, detections)
        if grounding.matched_index is None:
            print(f"EXECUTION SKIPPED: {grounding.reasoning}", file=sys.stderr)
            return 1

        try:
            picked = execute_pick_place(env, detections, grounding, (args.place_x, args.place_y))
        except ValueError as exc:
            print(f"EXECUTION SKIPPED: {exc}", file=sys.stderr)
            return 1

        print(
            f"EXECUTION: completed motion for {picked['label']!r} toward "
            f"({args.place_x:.3f}, {args.place_y:.3f})."
        )
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(main())
