"""
Configuration module for data paths and environment settings.

This module provides centralized configuration for file paths that may differ
between local development and cluster environments. Set the DATA_PATH environment
variable to override the default paths.
"""

import os
from pathlib import Path


def get_data_path() -> str:
    """
    Get the base path for turbulence box data.

    Uses DATA_PATH environment variable if set, otherwise falls back to
    cluster default path.

    Returns:
        str: Path to the turbulence box data directory.
    """
    return os.environ.get(
        "DATA_PATH",
        "/work/users/manils/rl_timestep/Boxes/V80env/"
    )


def get_turbbox_path(box_name: str = "") -> str:
    """
    Get the full path to a specific turbulence box.

    Args:
        box_name: Name of the specific box (e.g., "Random"). Empty string for base path.

    Returns:
        str: Full path to the turbulence box.
    """
    base = get_data_path()
    if box_name:
        return os.path.join(base, box_name)
    return base


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent


def get_runs_dir() -> Path:
    """Get the directory for training runs."""
    return get_project_root() / "runs"


def get_runs_mpc_dir() -> Path:
    """Get the directory for MPC training runs."""
    return get_project_root() / "runs_MPC"


def get_evals_dir() -> Path:
    """Get the directory for evaluation results."""
    return get_project_root() / "evals"
