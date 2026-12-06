# Agentic Grasp Stack

Agentic Grasp Stack uses agentic AI to turn plain-English commands into verified
pick-and-place actions. Type what you want a simulated Franka Panda robot to do,
such as **“Move the green cube between the blue and red cubes.”** The robot
observes the tabletop, identifies the requested cube, plans where it should go,
moves it with its gripper, and checks the result with its camera.

The project runs in PyBullet with four colored cubes. Use the graphical
instruction panel to watch the robot move, the CLI to preview or run a command,
or ROS2 to submit instructions and monitor progress from another node.

## How it works

| Stage | What it does |
| --- | --- |
| Perception | Grounding DINO detects the cubes in an overhead image. Camera geometry projects the detections into tabletop world coordinates. |
| Planning | Claude receives the instruction and the current cube labels and positions. It produces up to four ordered pick-and-place steps. |
| Grounding | Claude resolves phrases such as “the block closest to the robot” to one of the detected cubes. |
| Execution | The workflow checks workspace bounds and clearance, then uses PyBullet inverse kinematics to guide the arm and gripper. For a “between” command it computes the midpoint from the latest detections. |
| Verification and recovery | The arm moves clear of the camera. A fresh image checks whether the selected cube is within **20 mm** of the target in XY. If the camera measures a miss, the workflow retries once from the cube’s updated position. |

If a destination is blocked or the cube cannot be identified uniquely, the
workflow stops and reports the reason. Earlier verified moves stay in effect.

## Quick start

Use Python 3.11 or 3.12. To create the project environment and install test
dependencies with `uv`, run:

```bash
uv sync --extra dev
```

Use an existing `.venv` if you already have the project dependencies there.
Grounding DINO weights are downloaded from Hugging Face on first use. Live
planning and grounding require an exported `ANTHROPIC_API_KEY`. The project
sends the instruction, detected labels, and coordinates to Claude. A command
uses one billed planning call and one grounding call for each step that reaches
grounding. Visual verification and retries add no Claude calls.

### Watch the robot and type commands

From the repository root on a graphical desktop, run:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_grasp_gui.py
```

Type an instruction in **Panda instructions** and press Enter or click
**Run instruction**. The PyBullet viewer opens beside the panel, and cube
positions persist between commands. Close the panel to end the session.

If your key is stored in a local `.env` file, load it before starting the app:

```bash
set -a
source .env
set +a
```

### Run from the CLI

```bash
PYTHONPATH=src .venv/bin/python scripts/run_planner_agent.py --headless --execute \
  --instruction "Move the green cube between the blue and red cubes."
```

Omit `--execute` to preview the plan for the observed scene. Omit `--headless`
when executing to watch the motion. Use `--randomize --seed 7` to try a
repeatable randomized layout.

Other example instructions:

- “Move the red cube to x=0.55 meters, y=0.0 meters.”
- “Move the block closest to the robot to x=0.55 meters, y=0.0 meters.” This needs a scene with one clearly closest cube.
- “Move the red cube to x=0.55, y=0, then move the blue cube to x=0.63, y=-0.23.”

The planner also supports a default tabletop drop point for a single move.
Coordinates are in meters, with positive X away from the robot and positive Y
to its left.

### Run through ROS2 Jazzy

The `grasp_workflow` node uses the same workflow as the GUI and CLI. Each
instruction starts a new headless scene. Build from the repository root using a
Python environment that can import both the project's dependencies and the
Jazzy bindings:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths ros2_ws/src --packages-select agentic_grasp_stack_perception
source install/setup.bash
PYTHONPATH="src:${PYTHONPATH}" .venv/bin/python -m agentic_grasp_stack_perception.workflow_node
```

In two other terminals, source the Jazzy setup script and start listening
before publishing:

```bash
ros2 topic echo /grasp_workflow/status

# In a separate terminal:
ros2 topic pub --once /grasp_workflow/instruction std_msgs/msg/String \
  "{data: 'Move the red cube to x=0.55, y=0'}"
```

Look for `running` followed by `succeeded` or `failed` under the same `run_id`.
The node also publishes JSON events in `std_msgs/String` on
`/grasp_workflow/{plan,perception,grounding,execution,verification,replan}`.
Start the node with `--ros-args -p randomize:=true -p seed:=7` to use a
repeatable randomized scene.

## Scope

The implemented tasks are tabletop pick-and-place with four distinct cubes.
Visual verification measures planar XY placement using the known table and
cube height. Stacking, arbitrary objects, and commands that require remembering
which cube “it” referred to in a previous instruction are outside the current
capabilities. The robot is simulated.

## Tests and demos

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src .venv/bin/python -m pytest -q
```

The regression suite makes no live Claude calls. It covers perception geometry,
structured planning and grounding, execution, and placement verification and
recovery. The project has also been exercised with live Claude in a standalone
CLI and ROS2 end-to-end run.

| Entry point | Purpose |
| --- | --- |
| `scripts/run_grasp_gui.py` | Enter commands and watch the same scene across moves. |
| `scripts/run_planner_agent.py` | Preview or execute a full instruction. |
| `scripts/run_pick_place_demo.py` | Watch a scripted grasp without using Claude. |
| `scripts/run_perception_demo.py` | Inspect detections and compare estimated positions with simulation ground truth. |
| `scripts/run_perception_agent.py` | Export camera detections as JSON for the optional ROS2 `detection_publisher`. |
| `scripts/run_grounding_agent.py` | Ground one expression against exported detections. |
| `scripts/run_execution_agent.py` | Run one grounded move to an explicit XY destination. |

The shared loop lives in `src/agentic_grasp_stack/workflow.py`. The agent modules
are in `src/agentic_grasp_stack/`, the simulation is in its `sim/` subdirectory,
and the ROS2 package is in `ros2_ws/src/agentic_grasp_stack_perception/`.
