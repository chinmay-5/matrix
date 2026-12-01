# Copyright (c) 2026, Chinmay Srinivas
# SPDX-License-Identifier: Apache-2.0

"""Open an Isaac Sim pick-and-place scene with the SO-101 follower arm."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="View the SO-101 pick-and-place scene.")
add_launcher_args(parser)
args_cli = parser.parse_args()
# Isaac Lab 3.x defaults to headless when no Kit visualizer is requested.
if args_cli.visualizer is None:
    args_cli.visualizer = ["kit"]

# Keep the GUI small and reduce renderer memory use for low-VRAM workstations.
args_cli.width = 640
args_cli.height = 480
args_cli.multi_gpu = False
args_cli.limit_cpu_threads = 8
low_vram_kit_args = (
    "--/rtx/rendermode=MinimalRendering "
    "--/rtx/minimal/mode=3 "
    "--/rtx-transient/resourcemanager/texturestreaming/memoryBudget=0.25"
)
args_cli.kit_args = " ".join(arg for arg in (low_vram_kit_args, args_cli.kit_args) if arg).strip()

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import replace
from isaaclab_assets.robots.so101 import SO101_CFG

BOX_SIZE = (0.06, 0.06, 0.09)  # Original 6 x 4 x 6 cm dimensions, scaled (1, 1.5, 1.5).
FLOOR_Z = -0.03008
BOX_CENTER_Z = FLOOR_Z + BOX_SIZE[2] / 2.0
GOAL_THICKNESS = 0.001  # Thin visual marker laid on the floor.


def main() -> None:
    """Launch Isaac Sim and hold the SO-101 at its configured ready pose."""
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args_cli.device)

    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        sim.set_camera_view(eye=[0.65, -0.65, 0.55], target=[0.08, 0.0, 0.18])

        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/GroundPlane", ground_cfg, translation=(0.0, 0.0, FLOOR_Z))

        light_cfg = sim_utils.DistantLightCfg(intensity=2500.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        robot_cfg = replace(
            SO101_CFG,
            prim_path="/World/Robot",
            spawn=replace(
                SO101_CFG.spawn,
                variants={"Robot": "robot", "Sensor": "sensors", "Physics": "physx"},
            ),
            init_state=replace(
                SO101_CFG.init_state,
                pos=(0.0, 0.0, FLOOR_Z),
                rot=(0.0, 0.0, 0.70710678, 0.70710678),
            ),
        )
        robot = Articulation(cfg=robot_cfg)

        cube_cfg = RigidObjectCfg(
            prim_path="/World/Cube",
            spawn=sim_utils.CuboidCfg(
                size=BOX_SIZE,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                mass_props=sim_utils.MassCfg(mass=0.08),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.12, 0.08)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(0.20, -0.16, BOX_CENTER_Z),
                rot=(0.0, 0.0, 0.0, 1.0),
            ),
        )
        cube = RigidObject(cfg=cube_cfg)

        goal_cfg = sim_utils.CuboidCfg(
            size=(BOX_SIZE[0], BOX_SIZE[1], GOAL_THICKNESS),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.75, 0.18)),
        )
        goal_cfg.func(
            "/World/GoalRegion",
            goal_cfg,
            translation=(0.05, -0.25, FLOOR_Z + GOAL_THICKNESS / 2.0),
        )

        sim.reset()
        robot.reset()
        cube.reset()
        joint_targets = robot.data.default_joint_pos.torch.clone()
        print(
            "[INFO]: SO-101 scene ready with a 6 x 6 x 9 cm cube and matching goal region. "
            "Close the Isaac Sim window to exit."
        )

        while sim.is_running():
            robot.set_joint_position_target_index(target=joint_targets)
            robot.write_data_to_sim()
            cube.write_data_to_sim()
            sim.step()
            robot.update(sim.get_physics_dt())
            cube.update(sim.get_physics_dt())


if __name__ == "__main__":
    main()
