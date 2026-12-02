# Copyright (c) 2026, Chinmay Srinivas
# SPDX-License-Identifier: BSD-3-Clause

"""SO-101 cube pick-and-place task registration."""

import gymnasium as gym

from . import agents

gym.register(
    id="Matrix-SO101-Pick-Place-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_pick_place_env_cfg:SO101PickPlaceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SO101PickPlacePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
