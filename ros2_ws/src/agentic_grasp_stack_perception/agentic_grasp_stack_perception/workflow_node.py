"""ROS2 entry point for the closed-loop manipulation workflow."""

import json
from uuid import uuid4

import anthropic
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from agentic_grasp_stack.planner.agent import plan_instruction
from agentic_grasp_stack.workflow import execute_plan


class WorkflowNode(Node):
    def __init__(self):
        super().__init__("grasp_workflow")
        self.declare_parameter("randomize", False)
        self.declare_parameter("seed", -1)
        self.stage_publishers = {
            stage: self.create_publisher(String, f"~/{stage}", 10)
            for stage in ("plan", "perception", "grounding", "execution",
                          "verification", "replan", "status")
        }
        self.instruction_subscription = self.create_subscription(
            String, "~/instruction", self.run_instruction, 1
        )
        self.get_logger().info("Waiting for instructions on ~/instruction")

    def run_instruction(self, message: String) -> None:
        run_id = uuid4().hex

        def report(stage: str, data: dict) -> None:
            self.stage_publishers[stage].publish(String(data=json.dumps({"run_id": run_id, **data})))

        report("status", {"status": "running"})
        try:
            plan = plan_instruction(message.data)
            report("plan", plan.model_dump())
            seed = self.get_parameter("seed").value
            execute_plan(
                plan,
                randomize=self.get_parameter("randomize").value,
                seed=None if seed == -1 else seed,
                report=report,
            )
        except (ValueError, anthropic.APIError) as exc:
            report("status", {"status": "failed", "detail": str(exc)})
            self.get_logger().warning(f"Run {run_id} failed: {exc}")
        else:
            report("status", {"status": "succeeded"})


def main(args=None):
    rclpy.init(args=args)
    node = WorkflowNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
