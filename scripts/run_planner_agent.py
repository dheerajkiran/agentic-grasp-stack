"""Plan a tabletop instruction and optionally execute it in PyBullet."""

import argparse
import sys

import anthropic

from agentic_grasp_stack.planner.agent import plan_instruction
from agentic_grasp_stack.workflow import execute_plan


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
            execute_plan(
                plan, headless=args.headless, randomize=args.randomize, seed=args.seed,
                report=lambda stage, data: print(data["detail"])
                if stage in {"verification", "replan"} else None,
            )
    except (ValueError, anthropic.APIError) as exc:
        print(f"PLANNER STOPPED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
