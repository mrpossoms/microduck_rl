"""Walk rewards: the wobble of walking is free, standing still when told to move is not."""

from types import SimpleNamespace

import pytest
import torch

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_velocity_env_cfg as vel
from mjlab_microduck.tasks.microduck_velstand_env_cfg import make_microduck_velstand_env_cfg

DT = 0.02
TAU = vel.WALK_REWARD_TAU_S


def _run(cls, command, velocity, air=0.2, seconds=6.0, **params):
    """Mean reward over the last 2 s for a body velocity ``velocity(t) -> (vx, vy, wz)``."""
    data = SimpleNamespace(root_link_lin_vel_b=torch.zeros(1, 3), root_link_ang_vel_b=torch.zeros(1, 3))
    sensor = SimpleNamespace(data=SimpleNamespace(current_air_time=torch.tensor([[air, 0.0]])))
    env = SimpleNamespace(
        num_envs=1, device="cpu", step_dt=DT, extras={"log": {}},
        scene={"robot": SimpleNamespace(data=data), "feet": sensor},
        command_manager=SimpleNamespace(get_command=lambda name: torch.tensor([command])),
    )
    term = cls(SimpleNamespace(params={}), env)
    out = []
    for i in range(int(seconds / DT)):
        vx, vy, wz = velocity(torch.tensor(i * DT))
        data.root_link_lin_vel_b[0, :2] = torch.tensor([float(vx), float(vy)])
        data.root_link_ang_vel_b[0] = torch.tensor([3.0 * float(vy), 0.0, float(wz)])  # some roll rate too
        out.append(term(env, command_name="twist", tau_s=TAU, **params).item())
    return sum(out[-100:]) / 100, term


def _wobble(vx):
    s = lambda t: torch.sin(2 * torch.pi * t / 0.4)  # noqa: E731
    return lambda t: (vx, 0.2 * s(t), 1.0 * s(t))


LIN, YAW = {"std": 0.1**0.5}, {"std": 0.5**0.5}
AIR = {"sensor_name": "feet", "threshold_min": 0.125, "threshold_max": 0.3, "command_threshold": 0.01}


def test_wobble_is_nearly_free():
    assert _run(microduck_mdp.track_mean_linear_velocity, (0.3, 0.0, 0.0), _wobble(0.3), **LIN)[0] > 0.97
    assert _run(microduck_mdp.track_mean_yaw_rate, (0.3, 0.0, 0.0), _wobble(0.3), **YAW)[0] > 0.95


def test_real_drift_is_not():
    turning = lambda t: (0.3, 0.0, 1.0)  # noqa: E731
    assert _run(microduck_mdp.track_mean_yaw_rate, (0.3, 0.0, 0.0), turning, **YAW)[0] < 0.2


@pytest.mark.parametrize(
    "command, velocity, expected",
    [
        ((0.4, 0.0, 0.0), (0.4, 0.0, 0.0), 1.0),
        ((0.4, 0.0, 0.0), (0.2, 0.0, 0.0), 0.5),
        ((0.4, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0),  # stepping on the spot
        ((0.4, 0.0, 0.0), (-0.3, 0.0, 0.0), 0.0),  # the wrong way
        ((0.4, 0.0, 0.0), (0.8, 0.0, 0.0), 1.0),  # no bonus for overshooting
        ((0.0, 0.0, 1.0), (0.0, 0.0, 0.5), 0.5),
        ((0.0, 0.0, 0.0), (0.2, 0.0, 0.0), 0.0),  # told to stand
    ],
)
def test_stepping_pays_for_progress(command, velocity, expected):
    got, _ = _run(microduck_mdp.feet_air_time_moving, command, lambda t: velocity, **AIR)
    assert got == pytest.approx(expected, abs=0.01)


def test_reset_clears_only_the_given_envs():
    _, term = _run(microduck_mdp.track_mean_yaw_rate, (0.3, 0.0, 0.0), lambda t: (0.3, 0.0, 0.0), **YAW)
    term._mean = torch.ones(3, 3)
    term.reset(torch.tensor([1]))
    assert term._mean.sum(1).tolist() == [3.0, 0.0, 3.0]


def test_stepping_reward_moves_to_the_new_term():
    cfg = vel.make_microduck_velocity_env_cfg(walk_rewards=True)
    old, new = (cfg.curriculum[f"{n}_weight"].params["weight_stages"] for n in ("air_time", "air_time_moving"))
    assert [a["weight"] + b["weight"] for a, b in zip(old, new)] == [3.0, 3.0, 3.0]
    assert [a["step"] for a in old] == [b["step"] for b in new] == [i * vel.NUM_STEPS_PER_ENV for i in (0, 500, 1000)]
    assert (old[0]["weight"], cfg.rewards["air_time"].weight, cfg.rewards["air_time_moving"].weight) == (3.0, 3.0, 0.0)
    assert old[-1]["weight"] == 0.0


def test_velstand_keeps_the_stock_terms():
    assert "air_time_moving" not in make_microduck_velstand_env_cfg().rewards


@pytest.mark.parametrize("speed", [0.1, 0.2, 0.4])
def test_standing_still_earns_little_at_any_commanded_speed(speed):
    rel = {**LIN, "rel_std": vel.WALK_REWARD_REL_STD}
    track = lambda vx: _run(microduck_mdp.track_mean_linear_velocity, (speed, 0.0, 0.0), lambda t: (vx, 0.0, 0.0), **rel)[0]  # noqa: E731
    assert track(0.0) < 0.21
    assert track(0.5 * speed) > 2.5 * track(0.0)
    assert track(speed) == pytest.approx(1.0, abs=0.01)


def test_standing_and_turning_commands_keep_the_stock_tolerance():
    rel = {**LIN, "rel_std": vel.WALK_REWARD_REL_STD}
    for command in ((0.0, 0.0, 0.0), (0.01, 0.0, 1.0)):
        drift = lambda t: (0.05, 0.0, 0.0)  # noqa: E731
        with_rel = _run(microduck_mdp.track_mean_linear_velocity, command, drift, **rel)[0]
        assert with_rel == pytest.approx(_run(microduck_mdp.track_mean_linear_velocity, command, drift, **LIN)[0])


def test_the_walk_uses_the_relative_tolerance():
    cfg = vel.make_microduck_velocity_env_cfg(walk_rewards=True)
    assert cfg.rewards["track_linear_velocity"].params["rel_std"] == vel.WALK_REWARD_REL_STD
