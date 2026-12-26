"""Fits the BAM servo model used in training to bench recordings.

The simulation follows bam.simulate.Simulator and the m6 friction model step by step
(tests/test_servo_fit.py in the main repo holds them together), but runs many parameter sets and
recordings at once. The result is a parameter file that training loads as it is.
"""

import json
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from .config import G

DT = 0.001
EVERY = 2  # compare with the recording every 2 ms, its own rate
SEGMENT_S = 1.0
MAX_SEGMENTS = 160
# BAM's XL330 class turns kp * error into a duty cycle with this factor. The file uses that class.
XL330_ERROR_GAIN = 4096 / (2 * np.pi) / (256 * 885)
XL330_MAX_A = 1.75  # that class also limits the motor current
AMPS_WEIGHT = 10.0  # 10 mA of mean supply current counts as much as 0.1 degree
PHYSICS_STEP_S = 0.005  # of the training simulation


@dataclass(frozen=True)
class Range:
    start: float
    low: float
    high: float
    log: bool = False

    def to_x(self, value):
        return np.log(value) if self.log else (value - self.low) / (self.high - self.low)

    def to_value(self, x):
        return np.exp(x) if self.log else self.low + x * (self.high - self.low)


FITTED = {
    "kt": Range(0.65, 0.1, 3.0, log=True),  # N·m/A at the output shaft
    "R": Range(7.0, 0.5, 50.0, log=True),  # ohm
    "armature": Range(0.002, 1e-4, 0.03, log=True),  # kg·m2 at the output shaft
    "gain": Range(5.0, 0.5, 60.0, log=True),  # duty cycle per radian of error
    "friction_base": Range(0.02, 0.0, 0.2),
    "friction_stribeck": Range(0.01, 0.0, 0.2),
    "load_friction_motor": Range(0.05, 0.0, 0.5),
    "load_friction_external": Range(0.05, 0.0, 0.5),
    "friction_viscous": Range(0.005, 0.0, 0.1),
    "latency": Range(0.010, 0.0, 0.05),  # s, from pulse start to the motor reacting
    "offset": Range(0.0, -0.1, 0.1),  # rad, between the angle asked for and the servo's own zero
}
# Not told apart by these tests: held at values that keep BAM's formula simple.
FIXED = {
    "q_offset": 0.0,
    "load_friction_motor_stribeck": 0.0,
    "load_friction_external_stribeck": 0.0,
    "load_friction_motor_quad": 0.0,
    "load_friction_external_quad": 0.0,
    "dtheta_stribeck": 0.2,
    "alpha": 1.35,
}


def step(p, q, dq, target, volts, moment, inertia, dt):
    """One step of BAM's pendulum: returns the new state and the supply current.

    Angles are 0 with the arm level, so gravity is -moment * cos(q).
    """
    back_emf, room = p["kt"] * dq / volts, p["R"] * XL330_MAX_A / volts
    duty = np.clip(np.clip((target - q) * p["gain"], back_emf - room, back_emf + room), -1, 1)
    amps = (duty * volts - p["kt"] * dq) / p["R"]
    motor = p["kt"] * amps
    external = -moment * np.cos(q)
    stopped = np.exp(-(np.abs(dq / FIXED["dtheta_stribeck"]) ** FIXED["alpha"]))
    friction = p["friction_base"] + stopped * p["friction_stribeck"]
    friction = friction + np.abs(external * p["load_friction_external"] - motor * p["load_friction_motor"])
    friction = friction + p["friction_viscous"] * np.abs(dq)
    total = inertia + p["armature"]
    to_stop = total / dt * dq + motor + external
    acceleration = (motor + external - np.sign(to_stop) * np.minimum(np.abs(to_stop), friction)) / total
    dq = np.clip(dq + acceleration * dt, -100, 100)
    # Not counting current pushed back while braking: whether it reaches the supply depends on the servo
    return q + dq * dt + 0.5 * acceleration * dt**2, dq, np.maximum(duty * amps, 0)


class Data:
    """One-second pieces of recordings, each started from the measured state."""

    def __init__(self, recordings):
        self.idle_missing = any(r.rig.settings["servo"]["idle_a"] == 0 for r in recordings)
        pieces = []
        for r in recordings:
            angle, commands = np.radians(r.angle), np.radians(r.rig.commanded_deg(r.pulse_us))
            moment = float(r.rig.gravity_torque(0, r.load_g))
            inertia = r.rig.inertia(r.load_g)
            t0 = r.pulse_t[0] + 0.1
            while t0 + SEGMENT_S + 0.02 < r.t[-1]:
                grid = t0 + np.arange(0, SEGMENT_S, DT)
                near = r.between(t0 - 0.008, t0 + 0.009)
                during = r.between(t0, t0 + SEGMENT_S)
                # Skip pieces near the hard stops, with gaps, or after the servo was released
                whole = during.sum() > 0.95 * SEGMENT_S / np.median(np.diff(r.t)) and near.sum() >= 5
                if whole and np.abs(angle[during]).max() < np.radians(78) and (r.sample_pulse[during] > 0).all():
                    speed, start = np.polyfit(r.t[near] - t0, angle[near], 1)
                    pieces.append(
                        {
                            "q0": start,
                            "dq0": speed,
                            "commands": (r.pulse_t, commands),
                            "grid": grid,
                            "volts": np.interp(grid, r.t, r.voltage),
                            "angle": np.interp(grid[::EVERY], r.t, angle),
                            "amps": float(np.maximum(r.current[during] - r.rig.settings["servo"]["idle_a"], 0).mean()),
                            "moment": moment,
                            "inertia": inertia,
                            "from": r.dir.name,
                        }
                    )
                t0 += SEGMENT_S
        if len(pieces) < 20:
            raise SystemExit(f"Only {len(pieces)} usable seconds of recordings. Record sweeps and steps with several weights.")
        if len(pieces) > MAX_SEGMENTS:
            pieces = [pieces[i] for i in np.linspace(0, len(pieces) - 1, MAX_SEGMENTS).astype(int)]
        self.pieces = pieces
        stack = lambda key: np.array([s[key] for s in pieces])  # noqa: E731
        self.q0, self.dq0, self.volts, self.angle = stack("q0"), stack("dq0"), stack("volts"), stack("angle")
        self.amps, self.moment, self.inertia = stack("amps"), stack("moment"), stack("inertia")

    def targets(self, latency):
        """Angle asked for in each time step, for each latency: (latencies, pieces, steps).

        Averaged over the step, so that the error changes smoothly with the latency.
        """
        out = []
        for s in self.pieces:
            when, value = s["commands"]
            edges = np.append(s["grid"], s["grid"][-1] + DT)[None] - latency[:, None]
            area = np.concatenate([[0], np.cumsum(np.diff(when) * value[:-1])])
            k = np.clip(np.searchsorted(when, edges, side="right") - 1, 0, len(when) - 1)
            out.append(np.diff(area[k] + (edges - when[k]) * value[k], axis=1) / DT)
        return np.stack(out, axis=1)

    def simulate(self, sets, pick=slice(None)):
        """Angles (sets, pieces, samples) and mean supply current (sets, pieces)."""
        p = {k: np.array([s[k] for s in sets])[:, None] for k in FITTED}
        target = self.targets(p["latency"][:, 0])[:, pick] + p["offset"][..., None]
        q = np.repeat(self.q0[pick][None], len(sets), 0)
        dq = np.repeat(self.dq0[pick][None], len(sets), 0)
        angles, amps = [], 0.0
        for n in range(target.shape[2]):
            if n % EVERY == 0:
                angles.append(q)
            q, dq, supply = step(p, q, dq, target[..., n], self.volts[pick, n], self.moment[pick], self.inertia[pick], DT)
            amps = amps + supply
        return np.stack(angles, axis=2), amps / target.shape[2]


def fit(data, pick, start):
    names = list(FITTED)
    low = np.array([FITTED[n].to_x(FITTED[n].low) for n in names])
    high = np.array([FITTED[n].to_x(FITTED[n].high) for n in names])
    unpack = lambda x: {n: float(FITTED[n].to_value(v)) for n, v in zip(names, x)}  # noqa: E731

    def errors(sets):
        """In degrees. Motion alone cannot tell back-EMF from viscous friction; the current can."""
        angles, amps = data.simulate(sets, pick)
        angle_error = np.degrees(angles - data.angle[pick])
        amps_error = AMPS_WEIGHT * (amps - data.amps[pick])[..., None]
        return np.concatenate([angle_error, np.broadcast_to(amps_error, angle_error.shape)], axis=2)

    def residual(x):
        return errors([unpack(x)])[0].ravel()

    def slopes(x):  # all parameters at once
        step_by = np.where(x + 2e-3 < high, 2e-3, -2e-3)
        moved = errors([unpack(x)] + [unpack(x + np.eye(len(x))[i] * step_by[i]) for i in range(len(x))])
        return ((moved[1:] - moved[0]).reshape(len(x), -1) / step_by[:, None]).T

    x0 = np.array([FITTED[n].to_x(start[n]) for n in names])
    margin = 1e-4 * (high - low)
    x0 = np.clip(x0, low + margin, high - margin)
    done = least_squares(residual, x0, slopes, bounds=(low, high), loss="soft_l1", f_scale=0.5, x_scale=0.1, max_nfev=60)
    return unpack(done.x), done.cost


def rms_deg(data, p, pick):
    return float(np.degrees(np.sqrt(np.mean((data.simulate([p], pick)[0][0] - data.angle[pick]) ** 2))))


def derived(p, volts):
    stall = p["kt"] * volts / p["R"]
    losses = p["friction_base"] + p["load_friction_motor"] * stall
    return {
        "stall_torque_nm": (stall - losses) / (1 + p["load_friction_external"]),  # what it can hold up while moving
        "no_load_speed_rad_s": (stall - p["friction_base"]) / (p["kt"] ** 2 / p["R"] + p["friction_viscous"]),
        "stiffness_nm_per_rad": p["gain"] * volts * p["kt"] / p["R"],
        "full_power_at_deg": float(np.degrees(1 / p["gain"])),
    }


def model_file(p, about):
    """The file training loads: BAM's m6 parameters, plus notes that BAM ignores."""
    names = ("kt", "R", "armature", "friction_base", "friction_stribeck", "load_friction_motor", "load_friction_external", "friction_viscous")
    return (
        {n: p[n] for n in names}
        | FIXED
        | {"model": "m6", "actuator": "xl330", "kp": p["gain"] / XL330_ERROR_GAIN, "latency_ms": p["latency"] * 1e3, "about": about}
    )


def run(recordings, out, starts=3, pwm_hz=50, seed=0):
    servos = {r.meta.get("servo") for r in recordings}
    if len(servos) > 1:
        raise SystemExit(f"These are recordings of different servos ({', '.join(sorted(servos))}). Fit one at a time.")
    data = Data(recordings)
    rng = np.random.default_rng(seed)
    every = np.arange(len(data.pieces))
    held_out = every[::4]
    used = np.setdiff1d(every, held_out)

    # From several starting points, in case one gets stuck
    best = None
    for k in range(starts):
        start = {n: r.start for n, r in FITTED.items()}
        if k:
            for n in ("kt", "R", "armature", "gain"):
                start[n] = float(np.clip(start[n] * np.exp(rng.normal(0, 0.4)), FITTED[n].low, FITTED[n].high))
        found = fit(data, used, start)
        if best is None or found[1] < best[1]:
            best = found
    p = best[0]
    # Refitting on random halves of the data shows how well each value is pinned down
    halves = [fit(data, np.sort(rng.choice(used, len(used) // 2, replace=False)), p)[0] for _ in range(4)]

    volts = float(np.median(data.volts))
    angles, amps = data.simulate([p], held_out)
    summary = derived(p, volts)
    spread = [derived(h, volts) for h in halves]
    report = {
        "error_deg": rms_deg(data, p, used),
        "error_on_unused_data_deg": rms_deg(data, p, held_out),
        "servo": {n: {"value": v, "from_half_the_data": [min(s[n] for s in spread), max(s[n] for s in spread)]} for n, v in summary.items()},
        "parameters": {n: {"value": p[n], "from_half_the_data": [min(h[n] for h in halves), max(h[n] for h in halves)]} for n in FITTED},
        "supply_current_a": {"measured": float(data.amps[held_out].mean()), "model": float(amps[0].mean())},
        "for_training": training_settings(p, volts, pwm_hz),
        "warnings": warnings(data, p, halves, held_out),
    }
    about = {"servo": servos.pop(), "recordings": [r.dir.name for r in recordings], "supply_v": volts, "error_deg": report["error_on_unused_data_deg"]}
    if any(r.meta.get("simulated") for r in recordings):
        about["simulated"] = True
        report["warnings"].insert(0, "Made from simulated recordings: not a real servo")
    out.write_text(json.dumps(model_file(p, about), indent=4) + "\n")

    show = held_out[np.argsort(-np.ptp(data.angle[held_out], axis=1))[:6]]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    drawn = data.simulate([p], show)[0][0]
    for ax, i, model in zip(axes.flat, show, drawn):
        t = np.arange(len(model)) * DT * EVERY
        ax.plot(t, np.degrees(data.angle[i]), label="measured")
        ax.plot(t, np.degrees(model), "--", label="model")
        ax.set_title(f"{data.moment[i]:.2f} N·m", fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("s"), fig.supylabel("angle (deg), on data not used for the fit")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=110)
    plt.close(fig)
    return report


def training_settings(p, volts, pwm_hz):
    """For tasks/fs9225m_velocity_env_cfg.py. Its values so far belong to a guessed servo."""
    kp = p["gain"] / XL330_ERROR_GAIN
    slowest = p["latency"] + 1 / pwm_hz  # a command can just miss a pulse
    guess = 0.6503 / 7.362 * 1845.0  # torque per error of the estimate, for which 0.2 was chosen
    return {
        "per_joint_kp": kp,
        "ACTION_SCALE": 0.2 * guess / (p["kt"] / p["R"] * kp),
        "delay_min_lag": int(p["latency"] / PHYSICS_STEP_S),
        "delay_max_lag": int(np.ceil(slowest / PHYSICS_STEP_S)),
    }


def warnings(data, p, halves, held_out):
    found = []
    for n, r in FITTED.items():
        at_low, at_high = p[n] <= r.low + 1e-3 * (r.high - r.low), p[n] >= r.high - 1e-3 * (r.high - r.low)
        if at_high or (at_low and r.low != 0):
            found.append(f"{n} ended at the edge of its allowed range: do not trust it")
    for n in ("kt", "R", "armature", "gain"):
        values = [h[n] for h in halves]
        if max(values) > 1.3 * min(values):
            found.append(f"{n} is not pinned down: it varies {max(values) / min(values):.1f}x between halves of the data")
    if data.idle_missing:
        found.append("idle_a in rig.toml is 0: measure it with the noise test, the fit uses the supply current")
    if len(set(np.round(data.moment, 3))) < 3:
        found.append("Fewer than three different weights: friction and torque may be mixed up")
    measured, model = data.amps[held_out].mean(), data.simulate([p], held_out)[1].mean()
    if abs(model - measured) > 0.15 * measured:
        found.append("The supply current does not match: kt, R and viscous friction are unsure, though the motion may still be right")
    if data.volts.max() / p["R"] > XL330_MAX_A:
        found.append(f"BAM's XL330 class limits this servo to {XL330_MAX_A} A, less than it can draw")
    error = rms_deg(data, p, held_out)
    if error > 1.0:
        found.append(f"Off by {error:.1f} deg on data it was not fitted to: the servo does something this model does not have")
    return found
