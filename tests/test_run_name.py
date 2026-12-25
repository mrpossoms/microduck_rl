"""Run names say what was trained, so runs can be told apart without opening their settings."""

from mjlab_microduck import layout
from mjlab_microduck.tasks.microduck_velocity_env_cfg import ENABLE_WALK_REWARDS, MicroduckRlCfg


def test_velocity_run_name_counts_the_driven_joints():
    driven = len(layout.JOINT_NAMES) - len(MicroduckRlCfg.actor.distribution_cfg["frozen"])
    assert MicroduckRlCfg.run_name == f"velocity_xl330_{driven}j" + ("_walk3" if ENABLE_WALK_REWARDS else "")
    assert MicroduckRlCfg.experiment_name == "velocity"  # the folder: keeps older runs resumable
