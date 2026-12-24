"""Mixed-servo walk: which joint gets which servo, and that nothing else differs from the walk."""

import pytest
import torch
from bam.model import load_model

from mjlab_microduck import layout
from mjlab_microduck.bam_servos import joint_motor_names
from mjlab_microduck.robot.microduck_constants import actuators
from mjlab_microduck.tasks import mixed_servo_velocity_env_cfg as mixed
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

CHEAP = {f"{side}_hip_{j}" for side in ("left", "right") for j in ("yaw", "pitch")}


def test_servo_of_each_joint():
    a = mixed.mixed_actuators
    motors = dict(zip(layout.JOINT_NAMES, joint_motor_names(layout.JOINT_NAMES, a.motor_name, a.per_joint_motors)))
    assert {j for j, m in motors.items() if m == str(mixed.SCS0009_JSON)} == CHEAP
    assert motors["left_knee"] == motors["right_knee"] == "xl330m288t-MG"
    assert motors["left_hip_roll"] == motors["right_hip_roll"] == "xl330"


def test_estimate_matches_listed_specs():
    m = load_model(str(mixed.SCS0009_JSON))
    kt, r, base = m.kt.value, m.R.value, m.friction_base.value
    stall = kt * 6 / r - base
    assert stall == pytest.approx(mixed.SCS0009_STALL_NM, rel=0.01)
    assert stall / (kt**2 / r + m.friction_viscous.value) == pytest.approx(10.47, rel=0.01)  # 100 rpm


def test_only_the_servos_differ_from_the_walk():
    walk, cfg = make_microduck_velocity_env_cfg(), mixed.make_mixed_servo_velocity_env_cfg()
    a, b = walk.scene.entities["robot"], cfg.scene.entities["robot"]
    assert (a.spec_fn, a.init_state, a.collisions) == (b.spec_fn, b.init_state, b.collisions)
    assert {k: v.weight for k, v in walk.rewards.items()} == {k: v.weight for k, v in cfg.rewards.items()}
    assert mixed.MixedServoRlCfg.actor == MicroduckRlCfg.actor
    assert "scs0009" not in str(a.articulation.actuators)


def test_simulated_servos_have_their_own_torque_and_gain():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = mixed.make_mixed_servo_velocity_env_cfg()
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    act = env.scene["robot"].actuators[0]
    gains = dict(zip(layout.JOINT_NAMES, act._base_kp.tolist()))
    assert {j for j, kp in gains.items() if kp == 800.0} == CHEAP
    assert {kp for j, kp in gains.items() if j not in CHEAP} == {245.0}
    bam = act._bam_model
    stiffness = act._base_kp * bam.actuator.error_gain * 6.0 * bam.kt.value / bam.R.value
    xl330 = load_model(motor_name="xl330", model="m6")  # the walk's: gain 200, mean battery voltage
    walk = actuators.kp_fw * xl330.actuator.error_gain * sum(actuators.vin_range) / 2 * xl330.kt.value / xl330.R.value
    assert stiffness.tolist() == pytest.approx([walk] * 15, rel=0.1)
    env.reset()
    peak = torch.zeros(15)
    for i in range(20):  # full-range commands: every servo saturates
        env.step(torch.full((2, 15), 3.0 if i % 4 < 2 else -3.0))
        peak = torch.maximum(peak, env.scene["robot"].data.actuator_force.abs().amax(0))
    for joint, torque in zip(layout.JOINT_NAMES, peak.tolist()):
        if joint in CHEAP:  # back-EMF adds to the stall torque when driven backwards
            assert torque < 0.5
    assert peak[layout.JOINT_NAMES.index("left_knee")] > 0.4
    env.close()
