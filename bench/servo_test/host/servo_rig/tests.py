"""The test sequences of docs/servo_test_plan.md. Each drives a connected Bench."""

import csv
from pathlib import Path

import numpy as np

KNEE_MOTION = Path(__file__).resolve().parents[4] / "docs" / "fs9225m_knee_motion.csv"


def go_to(b, deg):
    """Move gently, from wherever the servo is now."""
    b.ramp(within_reach(b, b.rig.angle_deg(b.last.pos_raw)), deg, 45.0)
    b.run_for(1.0)


def within_reach(b, deg):
    """The arm can hang lower than the pulse limits allow the servo to be sent."""
    limits = b.rig.settings["limits"]
    ends = sorted(b.rig.commanded_deg(limits[k]) for k in ("min_pulse_us", "max_pulse_us"))
    return float(np.clip(deg, ends[0] + 0.5, ends[1] - 0.5))


def rest(b, a):
    go_to(b, within_reach(b, a.rest_deg))


def calibrate(b, a):
    """Unloaded staircase over the allowed pulse range, both ways. Works without a calibration."""
    limits = b.rig.settings["limits"]
    up = np.linspace(limits["min_pulse_us"], limits["max_pulse_us"], a.points).round().astype(int)
    rng = np.random.default_rng(0)
    for p in [*up, *up[::-1]]:
        b.pulse(p)
        b.run_for(0.6 + rng.uniform(0, 0.3))  # uneven, so the video can only line up one way


def noise(b, a):
    go_to(b, 0)
    b.meta["still_from_s"] = b.temps[-1][0] + 1.0
    b.run_for(a.seconds)
    b.meta["still_to_s"] = b.temps[-1][0]
    b.follow(lambda t: 20 * np.sin(2 * np.pi * 0.5 * t), 10)


def stiffness(b, a):
    """Settle at level from above and below: friction hides half of the sag each way."""
    b.meta["holds"] = []
    for start in (10, -10) * 3:
        go_to(b, start)
        b.angle(0)
        b.run_for(1.5)
        t = b.temps[-1][0]
        b.run_for(1.5)
        b.meta["holds"].append([t, b.temps[-1][0]])
    rest(b, a)


def friction(b, a):
    go_to(b, -30)
    for _ in range(3):
        b.ramp(-30, 30, 10)
        b.ramp(30, -30, 10)
    rest(b, a)


def steps(b, a):
    rng = np.random.default_rng(0)
    for size in a.sizes:
        go_to(b, -size / 2)
        for i in range(2 * a.repeats):
            b.angle(size / 2 if i % 2 == 0 else -size / 2)
            b.run_for(0.7 + rng.uniform(0, 0.1))
    rest(b, a)


def rate(b, a):
    a.sizes = [45.0]
    b.meta["rates"] = []
    for hz in a.hz:
        b.configure(pwm_hz=hz)
        b.run_for(0.5)
        start = b.temps[-1][0]
        steps(b, a)
        b.meta["rates"].append([hz, start, b.temps[-1][0]])
    b.configure()


def torque(b, a):
    """One hold under 2 s. Repeat with more weight, letting the servo cool in between."""
    rest(b, a)
    b.angle(0)
    b.run_for(1.9)
    b.angle(within_reach(b, a.rest_deg))
    b.run_for(1.0)


def heat(b, a):
    go_to(b, 0)
    start = b.link.now()
    while b.link.now() - start < a.minutes * 60:
        b.run_for(10)
        temps = np.array(b.temps)
        recent = temps[temps[:, 0] > temps[-1, 0] - 300]
        print(f"\r{(b.link.now() - start) / 60:5.1f} min  {temps[-1, 1]:.1f} C ", end="", flush=True)
        if b.link.now() - start > 600 and abs(np.polyfit(recent[:, 0], recent[:, 1], 1)[0]) * 300 < 0.5:
            print("\nTemperature is flat")
            break
    rest(b, a)


def replay(b, a):
    rows = [r for r in csv.DictReader(open(a.motion)) if a.segment in (None, r["segment"])]
    angles = np.array([float(r["angle_deg"]) for r in rows]) * (-1 if a.flip else 1) + a.centre_deg
    hz = 1 / (float(rows[1]["time_s"]) - float(rows[0]["time_s"]))
    go_to(b, angles[0])
    b.meta["replay_from_s"] = b.temps[-1][0]
    b.follow(lambda t: angles[round(t * hz) % len(angles)], a.minutes * 60)
    rest(b, a)


def sweep(b, a):
    """Rising-frequency sine, then random steps: data for fitting the simulation model."""
    go_to(b, 0)
    seconds, low, high = 30.0, 0.2, 3.0
    b.follow(lambda t: 20 * np.sin(2 * np.pi * (low * t + (high - low) * t**2 / (2 * seconds))), seconds)
    rng = np.random.default_rng(0)
    for _ in range(30):
        b.angle(rng.uniform(-30, 30))
        b.run_for(rng.uniform(0.2, 0.8))
    rest(b, a)


TESTS = {f.__name__: f for f in (calibrate, noise, stiffness, friction, steps, rate, torque, heat, replay, sweep)}
