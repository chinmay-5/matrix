# Copyright (c) 2026, Chinmay Srinivas
# SPDX-License-Identifier: BSD-3-Clause

"""Reward and termination terms for the SO-101 cube pick-and-place task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


GRIPPER_OPEN_POSITION = 1.745
GRIPPER_CLOSED_POSITION = 0.0
GRIPPER_CLOSED_TOLERANCE = 0.20
GRIPPER_OPEN_TOLERANCE = 0.20
GOAL_XY_TOLERANCE = 0.03
RESTING_HEIGHT_TOLERANCE = 0.02
MAX_SETTLED_LINEAR_SPEED = 0.05
MAX_SETTLED_ANGULAR_SPEED = 0.50
GRASP_ORIENTATION_ALIGNMENT_MIN = 0.9659258  # cos(15 degrees): full pose within 30 degrees of target.
LIFT_CONFIRMATION_HEIGHT = 0.03  # Cube center must rise 3 cm above its resting center to count as lifted.


def reset_cube_lift_history(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Clear per-environment lift evidence when episodes reset."""
    history = getattr(env, "_so101_cube_lifted_this_episode", None)
    if history is None or history.shape[0] != env.num_envs:
        history = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._so101_cube_lifted_this_episode = history
    else:
        history[env_ids] = False


def _record_cube_lift(env: ManagerBasedRLEnv, lifted_now: torch.Tensor) -> torch.Tensor:
    """Remember whether each cube has been clearly lifted during its current episode."""
    history = getattr(env, "_so101_cube_lifted_this_episode", None)
    if history is None or history.shape[0] != env.num_envs:
        history = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._so101_cube_lifted_this_episode = history
    history.logical_or_(lifted_now)
    return history


def _get_gripper_to_cube_distance(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg,
) -> tuple[Articulation, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return tool-to-cube distance, gripper joint position, and full cube-relative orientation alignment."""
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame = env.scene[ee_frame_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]
    gripper_joint_id = robot_cfg.joint_ids[0]
    ee_position = ee_frame.data.target_pos_w.torch[:, 0]
    ee_quaternion = ee_frame.data.target_quat_w.torch[:, 0]
    cube_position = cube.data.root_pos_w.torch
    cube_quaternion = cube.data.root_quat_w.torch
    distance = torch.linalg.vector_norm(ee_position - cube_position, dim=-1)
    gripper_position = robot.data.joint_pos.torch[:, gripper_joint_id]
    # Target frame basis: gripper X=-cube X, gripper Y=cube Y, gripper Z=-cube Z.
    cube_to_gripper = torch.zeros_like(cube_quaternion)
    cube_to_gripper[:, 1] = 1.0  # 180-degree rotation about cube-local Y, in xyzw format.
    desired_gripper_quaternion = math_utils.quat_mul(cube_quaternion, cube_to_gripper)
    orientation_alignment = torch.abs(torch.sum(ee_quaternion * desired_gripper_quaternion, dim=-1))
    orientation_alignment = orientation_alignment.clamp(min=0.0, max=1.0)
    return robot, distance, gripper_position, orientation_alignment


def _is_grasped(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg,
    grasp_distance: float = 0.07,
) -> torch.Tensor:
    """Approximate the requested cube-aligned grasp using proximity, closure, and full orientation."""
    _, distance, gripper_position, alignment = _get_gripper_to_cube_distance(
        env, robot_cfg, ee_frame_cfg, cube_cfg
    )
    gripper_closed = torch.abs(gripper_position - GRIPPER_CLOSED_POSITION) < GRIPPER_CLOSED_TOLERANCE
    aligned_with_cube = alignment >= GRASP_ORIENTATION_ALIGNMENT_MIN
    return (distance < grasp_distance) & gripper_closed & aligned_with_cube


def reach_cube_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg,
    distance_std: float = 0.10,
) -> torch.Tensor:
    """Dense shaping that increases as the SO-101 gripper approaches the cube."""
    _, distance, _, _ = _get_gripper_to_cube_distance(env, robot_cfg, ee_frame_cfg, cube_cfg)
    return torch.exp(-distance / distance_std)


def grasp_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward jaw closure near the cube, scaled by alignment of all three grasp-frame axes."""
    _, distance, gripper_position, alignment = _get_gripper_to_cube_distance(
        env, robot_cfg, ee_frame_cfg, cube_cfg
    )
    near_cube = distance < 0.07
    closure_fraction = torch.clamp(
        (GRIPPER_OPEN_POSITION - gripper_position)
        / (GRIPPER_OPEN_POSITION - GRIPPER_CLOSED_POSITION),
        min=0.0,
        max=1.0,
    )
    return near_cube.float() * closure_fraction * alignment


def lift_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg,
    resting_height: float,
    lift_height: float = 0.08,
) -> torch.Tensor:
    """Reward cube height above the floor after the gripper has closed near it."""
    cube: RigidObject = env.scene[cube_cfg.name]
    height_above_rest = cube.data.root_pos_w.torch[:, 2] - resting_height
    grasped = _is_grasped(env, robot_cfg, ee_frame_cfg, cube_cfg)
    lifted_now = (height_above_rest > LIFT_CONFIRMATION_HEIGHT) & grasped
    _record_cube_lift(env, lifted_now)
    lift_fraction = torch.clamp(height_above_rest / lift_height, min=0.0, max=1.0)
    return lift_fraction * grasped.float()


def transport_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg,
    resting_height: float,
    lift_gate_height: float = 0.02,
    distance_std: float = 0.12,
) -> torch.Tensor:
    """Reward carrying a lifted, grasped cube toward the goal."""
    cube: RigidObject = env.scene[cube_cfg.name]
    goal: RigidObject = env.scene[goal_cfg.name]
    cube_position = cube.data.root_pos_w.torch
    goal_position = goal.data.root_pos_w.torch
    xy_distance = torch.linalg.vector_norm(cube_position[:, :2] - goal_position[:, :2], dim=-1)
    lift_gate = torch.clamp((cube_position[:, 2] - resting_height) / lift_gate_height, min=0.0, max=1.0)
    return (
        torch.exp(-xy_distance / distance_std)
        * lift_gate
        * _is_grasped(env, robot_cfg, ee_frame_cfg, cube_cfg).float()
    )


def placement_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg,
    resting_height: float,
    xy_std: float = 0.04,
    height_std: float = 0.02,
) -> torch.Tensor:
    """Reward a released cube near the goal and at its resting height."""
    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]
    goal: RigidObject = env.scene[goal_cfg.name]
    cube_position = cube.data.root_pos_w.torch
    goal_position = goal.data.root_pos_w.torch
    xy_distance = torch.linalg.vector_norm(cube_position[:, :2] - goal_position[:, :2], dim=-1)
    height_error = torch.abs(cube_position[:, 2] - resting_height)
    gripper_joint_id = robot_cfg.joint_ids[0]
    gripper_position = robot.data.joint_pos.torch[:, gripper_joint_id]
    released = torch.abs(gripper_position - GRIPPER_OPEN_POSITION) < GRIPPER_OPEN_TOLERANCE
    lifted_this_episode = getattr(env, "_so101_cube_lifted_this_episode", None)
    if lifted_this_episode is None:
        lifted_this_episode = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return (
        torch.exp(-xy_distance / xy_std)
        * torch.exp(-height_error / height_std)
        * released.float()
        * lifted_this_episode.float()
    )


def success_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg,
    resting_height: float,
    xy_tolerance: float = GOAL_XY_TOLERANCE,
    height_tolerance: float = RESTING_HEIGHT_TOLERANCE,
    max_linear_speed: float = MAX_SETTLED_LINEAR_SPEED,
    max_angular_speed: float = MAX_SETTLED_ANGULAR_SPEED,
) -> torch.Tensor:
    """Return a one-step success indicator for a released, settled placement."""
    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]
    goal: RigidObject = env.scene[goal_cfg.name]
    cube_position = cube.data.root_pos_w.torch
    goal_position = goal.data.root_pos_w.torch
    xy_distance = torch.linalg.vector_norm(cube_position[:, :2] - goal_position[:, :2], dim=-1)
    height_error = torch.abs(cube_position[:, 2] - resting_height)
    linear_speed = torch.linalg.vector_norm(cube.data.root_lin_vel_w.torch, dim=-1)
    angular_speed = torch.linalg.vector_norm(cube.data.root_ang_vel_w.torch, dim=-1)
    gripper_joint_id = robot_cfg.joint_ids[0]
    gripper_position = robot.data.joint_pos.torch[:, gripper_joint_id]
    released = torch.abs(gripper_position - GRIPPER_OPEN_POSITION) < GRIPPER_OPEN_TOLERANCE
    lifted_this_episode = getattr(env, "_so101_cube_lifted_this_episode", None)
    if lifted_this_episode is None:
        lifted_this_episode = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return (
        (xy_distance < xy_tolerance)
        & (height_error < height_tolerance)
        & (linear_speed < max_linear_speed)
        & (angular_speed < max_angular_speed)
        & released
        & lifted_this_episode
    ).float()


def placed_successfully(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg,
    resting_height: float,
    xy_tolerance: float = GOAL_XY_TOLERANCE,
    height_tolerance: float = RESTING_HEIGHT_TOLERANCE,
    max_linear_speed: float = MAX_SETTLED_LINEAR_SPEED,
    max_angular_speed: float = MAX_SETTLED_ANGULAR_SPEED,
    stable_steps: int = 12,
) -> torch.Tensor:
    """Terminate only after a released placement remains stable for several control steps."""
    stable_now = success_reward(
        env,
        robot_cfg,
        cube_cfg,
        goal_cfg,
        resting_height,
        xy_tolerance,
        height_tolerance,
        max_linear_speed,
        max_angular_speed,
    ).bool()
    counter = getattr(env, "_so101_pick_place_stable_steps", None)
    if counter is None or counter.shape[0] != env.num_envs:
        counter = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        env._so101_pick_place_stable_steps = counter
    counter.copy_(torch.where(stable_now, counter + 1, torch.zeros_like(counter)))
    return counter >= stable_steps


def cube_out_of_bounds(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg,
    floor_height: float,
    fall_tolerance: float = 0.10,
    workspace_radius: float = 0.65,
) -> torch.Tensor:
    """Stop episodes when the cube falls below the floor or leaves the reachable workspace."""
    cube: RigidObject = env.scene[cube_cfg.name]
    # Compare against each environment's own origin so tiled clones are not mistaken for out-of-bounds.
    position = cube.data.root_pos_w.torch - env.scene.env_origins
    fell = position[:, 2] < floor_height - fall_tolerance
    left_workspace = torch.linalg.vector_norm(position[:, :2], dim=-1) > workspace_radius
    return torch.logical_or(fell, left_workspace)
