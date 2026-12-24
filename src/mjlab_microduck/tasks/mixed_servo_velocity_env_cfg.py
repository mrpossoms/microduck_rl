"""Can cheaper servos take the lightly loaded leg joints? (DINO.md, "Servo per joint")

The 8-joint Microduck walk, unchanged except for the servos: SCS0009 on hip yaw and hip
pitch, XL330 on the rest. Same geometry, mass (0.82 kg), rewards and locked joints as
Mjlab-Velocity-Flat-MicroDuck on this branch, so runs of the two can be compared.

The SCS0009 parameters (robot/scs0009_estimate_m6.json) are NOT measured. They reproduce
the listed 6 V figures (0.226 N.m stall, 100 rpm no-load); friction and armature are
guesses. Good for feasibility, not for sim2real.
"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from mjlab_microduck.robot.microduck_constants import METAL_GEAR_PER_JOINT_MOTORS, actuators
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

SCS0009_JOINTS = r"(left|right)_hip_(yaw|pitch)"
SCS0009_JSON = Path(__file__).resolve().parents[1] / "robot" / "scs0009_estimate_m6.json"
SCS0009_STALL_NM = 0.226  # listed, 6 V

mixed_actuators = replace(
    actuators,
    per_joint_motors=(*METAL_GEAR_PER_JOINT_MOTORS, (SCS0009_JOINTS, str(SCS0009_JSON))),
    # Both gains give about the baseline's joint stiffness (0.55 N.m/rad, XL330 at 7.35 V
    # and gain 200). The SCS0009's is in XL330 units; the real servo's gain scale is unknown.
    kp_fw=245.0,
    per_joint_kp=((SCS0009_JOINTS, 800.0),),
    # One regulated 6 V supply: the SCS0009 is not rated for the 2-cell battery's 8.4 V.
    vin_range=(5.7, 6.1),
    vin_min=5.5,
)


def make_mixed_servo_velocity_env_cfg(play: bool = False):
    cfg = make_microduck_velocity_env_cfg(play=play)
    robot = cfg.scene.entities["robot"]
    articulation = replace(robot.articulation, actuators=(mixed_actuators,))
    cfg.scene.entities = {**cfg.scene.entities, "robot": replace(robot, articulation=articulation)}
    return cfg


MixedServoRlCfg = deepcopy(MicroduckRlCfg)
MixedServoRlCfg.experiment_name = "mixed_servo"
MixedServoRlCfg.run_name = MicroduckRlCfg.run_name.replace("xl330", "xl330_scs0009")
