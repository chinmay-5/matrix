# Copyright (c) 2026, Chinmay Srinivas
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based scene and MDP configuration for SO-101 cube placement."""

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass, replace
from isaaclab_assets.robots.so101 import SO101_CFG

from . import so101_pick_place_mdp as pick_place_mdp


FLOOR_Z = 0.0
ROBOT_BASE_Z = -0.03008  # SO-101 mount correction; the tabletop itself is at z=0.
CUBE_SIZE = (0.037, 0.057, 0.057)  # X=breadth, Y=width, Z=height (meters).
CUBE_CENTER_Z = FLOOR_Z + CUBE_SIZE[2] / 2.0
GOAL_SIZE = (CUBE_SIZE[0], CUBE_SIZE[1], 0.001)
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
GRIPPER_OPEN_POSITION = 1.745
GRIPPER_FRAME_VISUALIZER_CFG = replace(
    FRAME_MARKER_CFG,
    prim_path="/Visuals/GripperFrame",
    markers={
        "frame": replace(FRAME_MARKER_CFG.markers["frame"], scale=(0.04, 0.04, 0.04)),
        # FrameTransformer expects marker index 1 for lines; make the line fully transparent.
        "connecting_line": sim_utils.CylinderCfg(
            radius=0.002,
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 1.0, 0.0), opacity=0.0, roughness=1.0
            ),
        ),
    },
)


@configclass
class SO101PickPlaceSceneCfg(InteractiveSceneCfg):
    """Robot, dynamic cube, floor-level goal marker, ground, and lighting."""

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, FLOOR_Z)),
    )

    robot: ArticulationCfg = replace(
        SO101_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=replace(SO101_CFG.spawn, variants={"Robot": "robot", "Sensor": "sensors", "Physics": "physx"}),
        init_state=replace(
            SO101_CFG.init_state,
            pos=(0.0, 0.0, ROBOT_BASE_Z),
            rot=(0.0, 0.0, 0.70710678, 0.70710678),
            joint_pos={**SO101_CFG.init_state.joint_pos, "gripper": GRIPPER_OPEN_POSITION},
        ),
    )

    # Match gripper_frame_link in the SO-101 new-calibration URDF. Its +Z axis points
    # out through the jaws, and its origin is at the tool instead of the gripper body root.
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/gripper",
                name="grasp_frame",
                offset=OffsetCfg(pos=(-0.0079, -0.000218121, -0.0981274), rot=(0.0, 1.0, 0.0, 0.0)),
            )
        ],
        debug_vis=True,
        visualizer_cfg=GRIPPER_FRAME_VISUALIZER_CFG,
    )

    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=CUBE_SIZE,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.08),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.12, 0.08)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.20, -0.16, CUBE_CENTER_Z)),
    )

    goal = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Goal",
        spawn=sim_utils.CuboidCfg(
            size=GOAL_SIZE,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassCfg(mass=0.001),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.75, 0.18)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.05, -0.25, FLOOR_Z + GOAL_SIZE[2] / 2.0)),
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DistantLightCfg(intensity=2500.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class ActionsCfg:
    """Six relative joint-position increments: five arm joints and one gripper joint."""

    arm = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES[:-1],
        scale=0.1,
        preserve_order=True,
    )
    gripper = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=[JOINT_NAMES[-1]],
        scale=0.05,
        preserve_order=True,
    )


@configclass
class RewardsCfg:
    """Dense stage shaping with a larger bonus for a stable, released placement."""

    reach_cube = RewardTermCfg(
        func=pick_place_mdp.reach_cube_reward,
        weight=1.0,
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper"], joint_names=["gripper"]),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
        },
    )
    grasp_cube = RewardTermCfg(
        func=pick_place_mdp.grasp_reward,
        weight=1.0,
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper"], joint_names=["gripper"]),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
        },
    )
    lift_cube = RewardTermCfg(
        func=pick_place_mdp.lift_reward,
        weight=3.0,
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper"], joint_names=["gripper"]),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
            "resting_height": CUBE_CENTER_Z,
        },
    )
    carry_to_goal = RewardTermCfg(
        func=pick_place_mdp.transport_reward,
        weight=2.0,
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper"], joint_names=["gripper"]),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
            "goal_cfg": SceneEntityCfg("goal"),
            "resting_height": CUBE_CENTER_Z,
        },
    )
    place_in_goal = RewardTermCfg(
        func=pick_place_mdp.placement_reward,
        weight=3.0,
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper"], joint_names=["gripper"]),
            "cube_cfg": SceneEntityCfg("cube"),
            "goal_cfg": SceneEntityCfg("goal"),
            "resting_height": CUBE_CENTER_Z,
        },
    )
    stable_success = RewardTermCfg(
        func=pick_place_mdp.success_reward,
        weight=100.0,
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper"], joint_names=["gripper"]),
            "cube_cfg": SceneEntityCfg("cube"),
            "goal_cfg": SceneEntityCfg("goal"),
            "resting_height": CUBE_CENTER_Z,
        },
    )


@configclass
class ObservationsCfg:
    """Initial policy state: cube and goal poses plus the six SO-101 joint angles."""

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        cube_position = ObservationTermCfg(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("cube")})
        cube_orientation = ObservationTermCfg(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("cube")})
        goal_position = ObservationTermCfg(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("goal")})
        goal_orientation = ObservationTermCfg(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("goal")})
        joint_positions = ObservationTermCfg(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """End on stable placement, cube loss, or the configured time limit."""

    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    success = TerminationTermCfg(
        func=pick_place_mdp.placed_successfully,
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper"], joint_names=["gripper"]),
            "cube_cfg": SceneEntityCfg("cube"),
            "goal_cfg": SceneEntityCfg("goal"),
            "resting_height": CUBE_CENTER_Z,
            "stable_steps": 12,
        },
    )
    cube_out_of_bounds = TerminationTermCfg(
        func=pick_place_mdp.cube_out_of_bounds,
        params={"cube_cfg": SceneEntityCfg("cube"), "floor_height": FLOOR_Z},
    )


@configclass
class EventsCfg:
    """Default scene reset plus per-episode task-state reset."""

    reset_scene = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")
    reset_lift_history = EventTermCfg(func=pick_place_mdp.reset_cube_lift_history, mode="reset")


@configclass
class SO101PickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based pick-and-place environment configuration with staged shaping rewards."""

    decimation = 2
    episode_length_s = 10.0
    scene: SO101PickPlaceSceneCfg = SO101PickPlaceSceneCfg(num_envs=1, env_spacing=2.0)
    sim = sim_utils.SimulationCfg(dt=1.0 / 120.0, render_interval=2)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
