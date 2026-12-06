# Agentic Grasp Stack

A simulated Franka Panda arm executes natural-language tabletop instructions
through Planner, Perception, Grounding, Execution and Verifier agents. The
workflow observes the result of each move and can replan a failed placement.
A ROS2 node accepts instructions and publishes the agent outputs.

**Status: Phases 1–8 implemented.** The standalone CLI and ROS2 workflow
share the same execution loop.

## Phase 1 scope (done)

- PyBullet scene: table + Franka Panda arm (with gripper) + 4 labeled colored
  cubes (`red`, `green`, `blue`, `yellow`).
- `GraspEnv.reset(randomize=True/False, seed=...)` — a fixed canonical cube
  layout for repeatable runs, or a randomized non-overlapping layout.
- A scripted (hardcoded) pick-place motion: pick one named cube, place it at a
  hardcoded target XY, using PyBullet's inverse kinematics — a smoke test that
  the arm + gripper + IK + physics pipeline works end-to-end before any
  perception/agents are added.

## Phase 2, slice 1: perception (done)

Replaces direct ground-truth access (`env.get_object_states()`) with an actual
open-vocabulary vision model — Grounding DINO (`IDEA-Research/grounding-dino-tiny`
via `transformers`) detects cubes by color name in a rendered overhead image,
still standalone (no ROS2, no agent wrapping yet). Run it:

```bash
uv run scripts/run_perception_demo.py
uv run scripts/run_perception_demo.py --box-threshold 0.25 --text-threshold 0.2
uv run scripts/run_perception_demo.py --headless --output outputs/check.png
```

Saves an annotated PNG (boxes + labels + scores) to `outputs/` and prints a
per-cube ground-truth-pixel vs. nearest-detection comparison — the visual
check is the actual validation, per the project's requirement to confirm
detections by eye before building anything else on top of them. Verified
working: 4/4 cubes detected and matched within a few pixels of ground truth.

## Phase 2, slice 2: 2D → 3D pose estimation (done)

Adds the missing inverse step: given a detected pixel, estimate the object's
3D world position (`perception/geometry.py`'s `pixel_to_world()`, the inverse
of `world_to_pixel()`) by intersecting the camera ray with the known table
plane — valid because every object here is a cube of known height on a table
of known height, not general monocular depth estimation. `run_perception_demo.py`
now prints estimated vs. ground-truth position and XY error per cube. Verified
working: 4/4 cubes, XY error 0.6–2.6mm (mean 1.7mm), well within tolerance for
a 4cm cube. Finding this out surfaced a real Phase 1 bug — the table's
AABB-reported surface height didn't match where physics actually resolved
contact (~13.6mm off), so cubes spawned slightly embedded in the table;
`GraspEnv.connect()` now self-calibrates the true surface height from a
settled cube's actual resting position instead of trusting the raw AABB.

While building slice 3, also found and fixed a second real bug: Grounding
DINO's post-processing filters by score but doesn't suppress overlapping
duplicate boxes — 2 of the "detections" earlier were near-duplicate/garbled-
label boxes sitting on top of real cubes (invisible in slice 1/2's output
since ground-truth matching implicitly picked one best box per object).
`detector.py`'s `detect()` now applies IoU-based non-max suppression, so raw
detections match real object count (verified: 6 → 4 on the canonical scene).

## Phase 2, slice 3: perception agent + ROS2 publishing (done)

Closes out Phase 2: a real agent entrypoint with **no ground-truth
involvement** (contrast with slices 1-2's demo script, which deliberately
uses ground truth to validate accuracy), plus an actual ROS2 topic on the
other end.

**Architecture:** the Mac has no CUDA and — by design — no ROS2 either; ROS2
lives only in a UTM VM. So this splits in two:
- **Mac side** (`scripts/run_perception_agent.py`, `perception/agent.py`):
  runs the same render → detect → estimate-pose pipeline as before, but reads
  nothing from `env.get_object_states()` — `run_perception_cycle()` builds its
  result purely from the detector + geometry, and writes it to
  `outputs/latest_detections.json`. Built and tested here like every other
  slice: `uv run scripts/run_perception_agent.py`, verified writing correct,
  clean (post-NMS) JSON.
- **VM side** (`ros2_ws/src/agentic_grasp_stack_perception/`): a minimal
  `ament_python` ROS2 package — `detection_publisher` node watches the JSON
  file (mtime-based change detection) and republishes it verbatim as a
  `std_msgs/String` on `/perception/detections` (QoS: RELIABLE +
  TRANSIENT_LOCAL, so a late subscriber still gets the last known detections
  immediately). JSON-as-string rather than a custom `.msg` type deliberately,
  to avoid a second `rosidl` interfaces package this slice — noted as
  deferred polish, not forgotten.

**Important caveat:** the VM-side package is written from rclpy/Humble API
knowledge only — **no ROS2 environment exists on the Mac this was built on**,
so it could not be run, built, or even import-checked here (only
syntax-checked with `py_compile`). First real test happens in your VM. If
something doesn't work there, that's expected-possible, not a sign something
else is wrong — treat it as the first real test it is.

**VM runbook** (replace `<vm-user>`/`<VM_IP>` with yours; assumes ROS2
Humble and a copy of this repo at `~/Agentic-grasp-stack` on the VM):

```bash
# one-time, on the VM:
mkdir -p ~/ros2_ws/src ~/Agentic-grasp-stack/outputs

# from the Mac, copy the package over:
scp -r ros2_ws/src/agentic_grasp_stack_perception <vm-user>@<VM_IP>:~/ros2_ws/src/

# each time you produce fresh detections on the Mac:
uv run scripts/run_perception_agent.py
scp outputs/latest_detections.json <vm-user>@<VM_IP>:~/Agentic-grasp-stack/outputs/latest_detections.json

# on the VM, build once (and again after any package edits):
source /opt/ros/humble/setup.bash
cd ~/ros2_ws && colcon build --packages-select agentic_grasp_stack_perception
source install/setup.bash

# on the VM, run it:
ros2 run agentic_grasp_stack_perception detection_publisher

# in a second VM terminal (source install/setup.bash there too):
ros2 topic echo /perception/detections
ros2 topic hz /perception/detections
```

Expect the node to log `watching ... publishing to /perception/detections` on
startup, then `published N detections (file changed)` each time a fresh JSON
file lands — and `ros2 topic echo` should show the last message immediately
even if you start it after the last publish, thanks to TRANSIENT_LOCAL.

## Phase 3: Grounding agent (in progress)

Resolves a free-form referring expression ("the red block", "the block
closest to the robot") to one specific detection from
`outputs/latest_detections.json`, via a structured Claude API call
(`client.messages.parse(..., output_format=GroundingResult)` — a Pydantic
model with `matched_index`, `matched_label`, `reasoning`, `confidence`), not
CLIP — chosen so it can handle spatial/relational phrases, not just
color/shape matching, and because the brief already earmarks Claude API
budget for this agent. Uses `claude-opus-5`.

```bash
uv run scripts/run_grounding_agent.py --expression "the red block"
uv run scripts/run_grounding_agent.py --expression "the block closest to the robot" \
    --json-input outputs/latest_detections.json
```

**Requires `ANTHROPIC_API_KEY`** (or an `ant auth login` profile) — this
makes a real, billed API call. Without it the script fails with a clear
`Could not resolve authentication method` error (confirmed — the request
itself builds and sends correctly, it only fails at the auth step).

**Verification split, same shape as Phase 2 slice 3:** the parsing/validation
logic (`tests/test_grounding_agent.py`) is built and tested with a mocked
Claude client — zero network, zero cost, verified passing. The actual live
API call has **not** been confirmed to produce a correct result — that needs
an API key, which doesn't exist on this dev machine. Not done until run for
real and checked.

## Phase 4: Standalone execution agent

Run one pick-and-place in PyBullet. The CLI renders the active scene, grounds
the referring expression against its detections, then uses the selected
detection's estimated world pose for the grasp. Supply the destination as
tabletop XY coordinates in meters. The default destination is `(0.55, 0.0)`.

```bash
uv run scripts/run_execution_agent.py --headless --expression "the red block"
uv run scripts/run_execution_agent.py --headless --expression "the blue block" \
    --place-x 0.55 --place-y 0.0
```

The CLI uses the same Claude credentials as the grounding CLI. Use
`--randomize --seed 7` for a repeatable randomized layout. Execution skips
commands with no grounded match or with a destination outside the workspace
or too close to another detection. The completion message reports that the
motion ran. Placement verification and ROS2 integration are outside this
standalone checkpoint.

## Phase 5: Standalone planner agent

The Planner turns a natural-language instruction into up to four ordered
pick-and-place steps. Claude receives the instruction and the camera-detected cube labels
and world coordinates. A destination can be a tabletop XY point or the
midpoint between two named cube colors.

```bash
uv run scripts/run_planner_agent.py --instruction "Move the red block to x=0.55, y=0"
uv run scripts/run_planner_agent.py --headless --execute \
    --instruction "Move the red block to x=0.55, y=0, then the blue block to x=0.63, y=-0.23"
```

The default mode prints the plan. With `--execute`, the CLI grounds each step against
the current detections, executes it in the same simulation, and verifies the
placement before continuing. If a step cannot proceed, execution stops
and any completed moves remain in effect. The agent supports explicit XY
destinations, the default drop point for a single move, and commands such as
“Move the green cube between the blue and red cubes.” The midpoint is
recomputed from fresh detections, and the same clearance checks apply.
Stacking remains deferred.

The CLI uses one Claude API call to plan and, with `--execute`, one more per
step that reaches grounding. A live single-step run placed the red cube
16.6 mm from its target.

### Type instructions while watching the simulation

On the graphical desktop, start the instruction panel with your Claude API
key exported:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_grasp_gui.py
```

Type an instruction in **Panda instructions** and press Enter or click
**Run instruction**. PyBullet opens in a separate window and keeps the same
scene between commands. Close the instruction panel to end the session.
Each instruction uses the same Claude API calls as the Planner CLI.

## Phase 6: Visual placement verifier

The Planner CLI moves the arm back to its observation pose after each
placement and runs Grounding DINO on a fresh image. The Verifier checks that
the selected cube's unique label is present and that its measured tabletop XY
position is within 20 mm of the target. The next step uses those same fresh
detections. A missing or ambiguous cube stops the plan. A measured placement
miss triggers the Phase 7 recovery attempt.

Verification uses the existing overhead camera and estimates XY on the known
table plane. This checkpoint verifies planar placement of uniquely labeled
cubes. It adds no Claude API calls.

## Phase 7: Closed-loop recovery

When verification measures a miss, the workflow plans one corrective pick
from the same cube's newly observed pose to the original destination. It
verifies the second placement before continuing. Missing or ambiguous
observations, blocked destinations, and repeated misses stop the plan.
Previously verified steps remain complete. Recovery uses the fresh detection
directly, so it needs no additional Claude call.

## Phase 8: ROS2 workflow

The `grasp_workflow` node accepts plain-text `std_msgs/String` instructions
and executes them in a headless PyBullet scene. A single node runs the agents
in order. Each stage publishes JSON in `std_msgs/String` on
`/grasp_workflow/{plan,perception,grounding,execution,verification,replan,status}`.
Events for one instruction share the same generated `run_id`. Status reports
`running`, then `succeeded` or `failed`. The Phase 2 file publisher can still
run independently.

On a host with ROS2 Jazzy and the Python project environment installed, build
the package and run the node with a Python interpreter that can import both
the project dependencies and ROS2 bindings. The example assumes
`ANTHROPIC_API_KEY` is already exported.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths ros2_ws/src --packages-select agentic_grasp_stack_perception
source install/setup.bash
uv run python -m agentic_grasp_stack_perception.workflow_node
```

In another ROS2 terminal, subscribe to status before submitting a command.
The instruction executes immediately and uses the normal Claude API calls.

```bash
ros2 topic echo /grasp_workflow/status
# In a separate terminal:
ros2 topic pub --once /grasp_workflow/instruction std_msgs/msg/String \
    "{data: 'Move the red block to x=0.55, y=0'}"
```

Each instruction starts a new scene. To use a randomized scene, start the node
with `--ros-args -p randomize:=true -p seed:=7`. The default scene is fixed.

## Quick start

Requires [`uv`](https://docs.astral.sh/uv/) (`brew install uv`).

```bash
uv sync
uv run scripts/run_pick_place_demo.py
```

Flags:

```bash
uv run scripts/run_pick_place_demo.py --headless                 # no GUI window
uv run scripts/run_pick_place_demo.py --randomize --seed 7        # randomized layout
uv run scripts/run_pick_place_demo.py --pick blue_cube --place-x 0.4 --place-y -0.2
```

On success the script prints `PICK-PLACE SUCCESS: ...` and exits 0; on
failure it prints `PICK-PLACE FAILED: ...` with the actual vs. expected
position and exits 1.

Run the headless regression tests:

```bash
uv run pytest tests/ -v
```

## Apple Silicon troubleshooting

The official `pybullet` PyPI package has no prebuilt macOS arm64 wheel and
tries to build Bullet's C++ core from source. On recent macOS SDKs
(confirmed on macOS 26 "Tahoe") that source build fails outright — its
vendored zlib redefines the `fdopen` macro in a way that collides with the
SDK's `stdio.h` declaration (`error: expected identifier or '('` in
`zutil.c`). This repo therefore depends on
[`pybullet-arm64`](https://pypi.org/project/pybullet-arm64/), a community
fork that ships prebuilt arm64 wheels — it's a drop-in replacement
(`import pybullet` still works, same API) so no code here depends on the
package name. If `uv sync` ever fails trying to build the real `pybullet`
from source, check that `pyproject.toml` still lists `pybullet-arm64` and not
plain `pybullet`.

## Project layout

```
src/agentic_grasp_stack/
├── config/
│   ├── scene_config.py        # scene/robot/camera constants
│   ├── perception_config.py   # Grounding DINO model id + detection thresholds
│   └── grounding_config.py    # Claude model id + max_tokens for the Grounding agent
├── sim/
│   ├── env.py     # GraspEnv: connect/reset/close, ground-truth + camera observations
│   ├── robot.py   # PandaRobot: IK-driven Cartesian motion, gripper control
│   ├── scene.py   # static plane/table loading
│   ├── objects.py # cube spawning, non-overlapping random placement, labels
│   └── motion.py  # Phase-1-only scripted pick-place state machine
├── perception/
│   ├── detector.py    # Grounding DINO prompt-building + inference + NMS
│   ├── geometry.py    # world<->pixel camera projection (both directions)
│   ├── visualize.py   # box drawing
│   └── agent.py       # ground-truth-free detect+pose cycle, JSON hand-off writer
└── grounding/
    └── agent.py    # resolve_reference(): structured Claude call -> matched detection
scripts/
├── run_pick_place_demo.py     # Phase 1 CLI verification entrypoint
├── run_perception_demo.py     # Phase 2 CLI: detection+pose vs. ground truth (validation)
├── run_perception_agent.py    # Phase 2 CLI: the real agent, writes JSON, no ground truth
└── run_grounding_agent.py     # Phase 3 CLI: resolve an expression against that JSON
tests/
├── test_env_smoke.py            # Phase 1 headless regression guard
├── test_perception_geometry.py  # Phase 2 camera-geometry round-trip test
├── test_perception_agent.py     # Phase 2 agent output schema test
└── test_grounding_agent.py      # Phase 3 parsing/validation test (mocked Claude client)
ros2_ws/src/agentic_grasp_stack_perception/   # ROS2 package -- runs in the VM, not the Mac
├── package.xml, setup.py, setup.cfg, resource/...
└── agentic_grasp_stack_perception/detection_publisher_node.py
```

The standalone execution and planner CLIs share the same Cartesian motion
primitive in `sim/motion.py`. Grounding and planning share a lazy Claude API
client and use `messages.parse` for structured output.
