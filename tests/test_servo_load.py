"""Servo load penalty: relative to the rating, a cost, and only on the walking tasks."""

from types import SimpleNamespace

import pytest
import torch

from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_velocity_env_cfg as vel
from mjlab_microduck.tasks.microduck_velstand_env_cfg import make_microduck_velstand_env_cfg


def test_cost_is_one_per_servo_at_its_rating():
    force = torch.tensor([[0.074, -0.074, 0.0], [0.148, 0.0, 0.0]])
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(actuator_force=force))})
    cost = microduck_mdp.servo_load_l2(env, rated_torque_nm=0.074)
    assert cost.tolist() == pytest.approx([2.0, 4.0])


@pytest.mark.parametrize("play", [False, True])
def test_velocity_penalizes_load_only_once_the_gait_exists(play):
    cfg = vel.make_microduck_velocity_env_cfg(play=play)
    term = cfg.rewards["servo_load"]
    assert term.weight == 0.0 and term.params["rated_torque_nm"] == vel.SERVO_RATED_TORQUE_NM
    params = cfg.curriculum["servo_load_weight"].params
    assert params["reward_name"] == "servo_load"
    stages = params["weight_stages"]
    assert stages[1]["step"] == 500 * vel.NUM_STEPS_PER_ENV
    weights = [s["weight"] for s in stages]
    assert weights == sorted(weights, reverse=True) and weights[0] == 0.0 and weights[-1] < 0


def test_velstand_does_not_inherit_it():
    cfg = make_microduck_velstand_env_cfg()
    assert "servo_load" not in cfg.rewards and "servo_load_weight" not in cfg.curriculum


def test_run_name_says_what_was_trained():
    cfg = vel.MicroduckRlCfg
    driven = len(layout.JOINT_NAMES) - len(cfg.actor.distribution_cfg["frozen"])
    assert cfg.run_name == f"velocity_xl330_{driven}j" + ("_load" if vel.ENABLE_SERVO_LOAD_PENALTY else "")
    assert cfg.experiment_name == "velocity"  # the folder: keeps older runs resumable
