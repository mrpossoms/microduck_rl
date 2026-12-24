"""Can $5 hobby servos with a position wire (Feetech FS9225M) walk the 6-joint robot? (DINO.md)

The 6-joint walk of Mjlab-Velocity-Flat-MicroDuck on this branch, with FS9225M on all six
driven joints. The locked joints keep their XL330s, as in the run it is compared with.

The servo parameters (robot/fs9225m_estimate_m6.json) are NOT measured. They reproduce the
listed 6 V figures (5.2 kg.cm stall, 0.12 s/60 deg); friction and armature are guesses.
"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import mujoco

from mjlab_microduck.robot.microduck_constants import METAL_GEAR_PER_JOINT_MOTORS, actuators, get_walk_spec
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

FS9225M_JOINTS = r"(left|right)_(hip_yaw|hip_pitch|knee)"
FS9225M_JSON = Path(__file__).resolve().parents[1] / "robot" / "fs9225m_estimate_m6.json"
FS9225M_STALL_NM = 0.51  # listed, 6 V
FS9225M_SPEED = 8.73  # rad/s, listed, 6 V

# 29 g against the XL330's 18 g. Both hip yaw servos sit in the trunk, each hip pitch and
# knee servo in the upper leg.
EXTRA_MASS_KG = {"trunk_base": 0.022, "upper_leg_left": 0.022, "upper_leg_right": 0.022}

fs9225m_actuators = replace(
    actuators,
    per_joint_motors=(*METAL_GEAR_PER_JOINT_MOTORS, (FS9225M_JOINTS, str(FS9225M_JSON))),
    kp_fw=245.0,  # locked XL330s: the walk's stiffness at 6 V
    # Not adjustable on this servo, and not listed. Assumes full power at an 11 degree error, as
    # measured on another Feetech servo at its default gain (STS3215, in BAM): about 5 times
    # stiffer than the XL330s here. In XL330 gain units.
    per_joint_kp=((FS9225M_JOINTS, 1845.0),),
    vin_range=(5.7, 6.1),  # regulated 6 V supply, the servo's maximum
    vin_min=5.5,
)

# Smaller position commands, so that an action asks for about the same torque as on the XL330s.
# At full scale the stiff servo runs near its torque limit all the time.
ACTION_SCALE = {FS9225M_JOINTS: 0.2}


def get_fs9225m_spec() -> mujoco.MjSpec:
    spec = get_walk_spec()
    for name, extra in EXTRA_MASS_KG.items():
        body = spec.body(name)
        scale = (body.mass + extra) / body.mass
        body.mass *= scale
        body.inertia = body.inertia * scale
        body.fullinertia = body.fullinertia * scale
    return spec


def make_fs9225m_velocity_env_cfg(play: bool = False):
    cfg = make_microduck_velocity_env_cfg(play=play)
    robot = cfg.scene.entities["robot"]
    articulation = replace(robot.articulation, actuators=(fs9225m_actuators,))
    robot = replace(robot, spec_fn=get_fs9225m_spec, articulation=articulation)
    cfg.scene.entities = {**cfg.scene.entities, "robot": robot}
    cfg.actions["joint_pos"].scale = ACTION_SCALE
    return cfg


Fs9225mRlCfg = deepcopy(MicroduckRlCfg)
Fs9225mRlCfg.experiment_name = "fs9225m"
Fs9225mRlCfg.run_name = MicroduckRlCfg.run_name.replace("xl330", "fs9225m")
