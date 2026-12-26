"""The bench's model fit (bench/servo_test/host) simulates the same servo as BAM does."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from bam.model import load_model
from bam.simulate import Simulator
from bam.testbench import Pendulum

sys.path.insert(0, str(Path(__file__).parents[1] / "bench" / "servo_test" / "host"))
fit = pytest.importorskip("servo_rig.fit")

SERVO = {
    "kt": 0.72, "R": 8.5, "armature": 0.0025, "gain": 5.5, "friction_base": 0.015, "friction_stribeck": 0.01,
    "load_friction_motor": 0.06, "load_friction_external": 0.03, "friction_viscous": 0.004, "latency": 0.008, "offset": 0.0,
}  # fmt: skip
VOLTS, MASS, LENGTH = 6.0, 0.35, 0.1


@pytest.mark.parametrize("servo", [SERVO, SERVO | {"R": 2.5}], ids=["normal", "at the current limit"])
def test_same_motion_as_bam(tmp_path, servo):
    path = tmp_path / "servo.json"
    path.write_text(json.dumps(fit.model_file(servo, {"servo": "1"})))
    model = load_model(str(path))
    model.actuator.kp, model.actuator.vin = json.loads(path.read_text())["kp"], VOLTS
    model.actuator.testbench = Pendulum({"mass": MASS, "arm_mass": 0.0, "length": LENGTH})
    bam = Simulator(model)
    level = np.pi / 2  # BAM's angles are 0 with the arm hanging down
    bam.reset(level, 0.0)
    q, dq, dt = 0.0, 0.0, 0.001
    ours, theirs = [], []
    for n in range(2000):
        target = 0.6 * np.sign(np.sin(2 * np.pi * 1.5 * n * dt))
        ours.append(q), theirs.append(bam.q - level)
        q, dq, _ = fit.step(servo, q, dq, target, VOLTS, MASS * 9.80665 * LENGTH, MASS * LENGTH**2, dt)
        bam.step(model.actuator.compute_control(target + level, bam.q, bam.dq, dt), True, dt)
    assert np.ptp(ours) > 0.5
    assert ours == pytest.approx(theirs, abs=1e-9)
