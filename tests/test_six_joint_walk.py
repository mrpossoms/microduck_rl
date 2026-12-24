"""Six-joint walk: no hip roll, no sidestepping."""

from mjlab_microduck import layout
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg


def test_driven_joints_and_commands():
    frozen = MicroduckRlCfg.actor.distribution_cfg["frozen"]
    driven = {n for i, n in enumerate(layout.JOINT_NAMES) if i not in frozen}
    assert driven == {f"{side}_{j}" for side in ("left", "right") for j in ("hip_yaw", "hip_pitch", "knee")}
    for play in (False, True):
        cfg = make_microduck_velocity_env_cfg(play=play)
        assert cfg.commands["twist"].ranges.lin_vel_y == (-0.01, 0.01)
        assert cfg.commands["twist"].ranges.lin_vel_x[1] >= 0.2
        assert not [k for k, c in cfg.curriculum.items() if "lin_vel" in str(c.params)]
