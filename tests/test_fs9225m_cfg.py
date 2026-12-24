"""FS9225M walk: servo per joint, listed specs, and the extra servo mass."""

import pytest
from bam.model import load_model

from mjlab_microduck import layout
from mjlab_microduck.bam_servos import joint_motor_names
from mjlab_microduck.tasks import fs9225m_velocity_env_cfg as fs
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg


def test_every_driven_joint_has_the_servo():
    a = fs.fs9225m_actuators
    motors = joint_motor_names(layout.JOINT_NAMES, a.motor_name, a.per_joint_motors)
    frozen = MicroduckRlCfg.actor.distribution_cfg["frozen"]
    assert [i for i, m in enumerate(motors) if m == str(fs.FS9225M_JSON)] == [i for i in range(15) if i not in frozen]


def test_estimate_matches_listed_specs():
    m = load_model(str(fs.FS9225M_JSON))
    kt, r = m.kt.value, m.R.value
    stall = kt * 6 / r - m.friction_base.value
    assert stall == pytest.approx(fs.FS9225M_STALL_NM, rel=0.01)
    assert stall / (kt**2 / r + m.friction_viscous.value) == pytest.approx(fs.FS9225M_SPEED, rel=0.01)


def test_heavier_by_six_servos():
    base, model = fs.get_walk_spec().compile(), fs.get_fs9225m_spec().compile()
    assert model.body_mass.sum() - base.body_mass.sum() == pytest.approx(6 * 0.011, abs=1e-6)
    assert model.body_ipos == pytest.approx(base.body_ipos)


def test_only_the_new_servos_get_smaller_commands():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = fs.make_fs9225m_velocity_env_cfg()
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    frozen = MicroduckRlCfg.actor.distribution_cfg["frozen"]
    scale = env.action_manager.get_term("joint_pos").scale[0].tolist()
    assert scale == pytest.approx([1.0 if i in frozen else 0.2 for i in range(15)])
    env.close()
