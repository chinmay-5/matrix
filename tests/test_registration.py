# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import matrix.tasks  # noqa: F401


def test_so101_pick_place_registration():
    """The SO-101 task must expose its manager environment and config entry point."""
    spec = gym.spec("Matrix-SO101-Pick-Place-v0")

    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"] == (
        "matrix.tasks.so101_pick_place.so101_pick_place_env_cfg:SO101PickPlaceEnvCfg"
    )

