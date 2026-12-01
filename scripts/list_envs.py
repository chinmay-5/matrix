# Copyright (c) 2026, Chinmay Srinivas
# SPDX-License-Identifier: Apache-2.0

"""Compatibility wrapper for ``isaaclab list_envs``."""

import sys

from isaaclab.cli.commands.list_envs import command_list_envs

if __name__ == "__main__":
    command_list_envs(sys.argv[1:])
