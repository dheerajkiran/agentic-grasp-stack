"""Plan a tabletop instruction and optionally execute it in PyBullet."""

import argparse
import sys

import anthropic

from agentic_grasp_stack.planner.agent import describe_step
from agentic_grasp_stack.workflow import open_scene, run_instruction_in_scene


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", required=True, help="natural-language tabletop task")
    parser.add_argument("--execute", action="store_true", help="execute the generated plan")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    def report(stage: str, data: dict) -> None:
        if stage == "plan":
            for index, step in enumerate(data["steps"], start=1):
                print(f"{index}. {describe_step(step)}")
        if stage in {"verification", "replan"}:
            print(data["detail"])

    try:
        with open_scene(
            headless=args.headless or not args.execute, randomize=args.randomize, seed=args.seed
        ) as env:
            run_instruction_in_scene(args.instruction, env, execute=args.execute, report=report)
    except (ValueError, anthropic.APIError) as exc:
        print(f"PLANNER STOPPED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
