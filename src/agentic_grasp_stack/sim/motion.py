"""Cartesian pick-and-place motion for the simulated Panda."""

from math import isfinite

from agentic_grasp_stack.config.scene_config import CUBE_HALF_EXTENT
from agentic_grasp_stack.sim.env import GraspEnv

APPROACH_HEIGHT = 0.15


def run_pick_place(
    env: GraspEnv, pick_object_name: str, place_xy: tuple[float, float]
) -> None:
    """Run the scripted demo using the named cube's simulator pose."""
    pick_position, _ = env.cubes.get_pose(pick_object_name)
    run_pick_place_at_pose(env, pick_position, place_xy)


def run_pick_place_at_pose(
    env: GraspEnv, pick_position: tuple[float, float, float], place_xy: tuple[float, float]
) -> None:
    """Execute the motion from a supplied world pose in meters."""
    if not all(isfinite(value) for value in (*pick_position, *place_xy)):
        raise ValueError("Pick and place coordinates must be finite.")

    robot = env.robot
    pick_x, pick_y, pick_z = pick_position
    place_x, place_y = place_xy
    place_z = env.surface_z + CUBE_HALF_EXTENT
    lift_z = max(pick_z, place_z) + APPROACH_HEIGHT

    robot.open_gripper()
    robot.move_to_pose((pick_x, pick_y, lift_z))  # pre_pick
    robot.move_to_pose((pick_x, pick_y, pick_z))  # descend
    robot.close_gripper()
    robot.move_to_pose((pick_x, pick_y, lift_z))  # lift
    robot.move_to_pose((place_x, place_y, lift_z))  # pre_place
    robot.move_to_pose((place_x, place_y, place_z))  # place_descend
    robot.open_gripper()
    robot.move_to_pose((place_x, place_y, lift_z))  # retreat
