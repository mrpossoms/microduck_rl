"""Turns recordings into the numbers of docs/servo_test_plan.md."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares


class Recording:
    def __init__(self, path, rig):
        self.dir, self.rig = Path(path), rig
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.test, self.load_g = self.meta["test"], self.meta.get("load_g", 0.0)
        s = np.genfromtxt(self.dir / "samples.csv", delimiter=",", names=True)
        p = np.atleast_1d(np.genfromtxt(self.dir / "pulses.csv", delimiter=",", names=True))
        self.t, self.pos_raw, self.sample_pulse = s["t_s"], s["pos_raw"], s["pulse_us"]
        self.pulse_t, self.pulse_us = p["t_s"], p["pulse_us"]
        self.current, self.voltage = rig.current_a(s["current_raw"]), rig.voltage_v(s["bus_raw"])
        self.temp = rig.temp_c(s["temp_raw"])

    @property
    def angle(self):
        return self.rig.angle_deg(self.pos_raw)

    def between(self, start, end):
        return (self.t >= start) & (self.t < end)

    def heating_power(self):
        """Watts above idle. With the arm still, all of it becomes heat in the servo.

        The sensor sits in the supply line, and the servo switches the motor on and off quickly, so
        supply current is lower than motor current whenever the servo is not at full power.
        Power, not supply current, is what follows torque: about R * motor_current**2 when still.
        """
        return np.clip(self.voltage * (self.current - self.rig.settings["servo"]["idle_a"]), 0, None)

    def save(self, figure, name):
        figure.savefig(self.dir / f"{name}.png", dpi=110)
        plt.close(figure)


def slope(t, x, width=5):
    """Derivative from a straight-line fit over `width` samples, to keep noise down."""
    k = np.arange(width) - width // 2
    dt = np.median(np.diff(t))
    return np.convolve(np.pad(x, width // 2, mode="edge"), -k / (k @ k) / dt, mode="valid")


def median_and_range(values):
    low, middle, high = np.nanpercentile(values, [10, 50, 90])
    return {"median": float(middle), "p10": float(low), "p90": float(high)}


def calibrate(r, a):
    """Position feedback and pulse width against the true angle, from the video or two references."""
    dwells = []
    for start, end, pulse in zip(r.pulse_t, [*r.pulse_t[1:], r.t[-1]], r.pulse_us):
        still = r.between(start + 0.4, end - 0.02)
        if still.sum() > 20:
            dwells.append((start + 0.4, end - 0.02, pulse, np.median(r.pos_raw[still])))
    start, end, pulse, raw = np.array(dwells).T
    result = {}
    if a.video:
        from . import video

        lens = video.load_intrinsics(a.intrinsics) if a.intrinsics else None
        times, angles, led = video.track(video.read_ring(a.video), a.led, lens)
        when, scatter = video.uno_times(times, led, r.pulse_t)
        true = np.array([np.nanmedian(angles[(when > s) & (when < e)]) if ((when > s) & (when < e)).any() else np.nan for s, e in zip(start, end)])
        ok = ~np.isnan(true)
        true = (-1 if a.flip else 1) * true
        true -= np.polyval(np.polyfit(pulse[ok], true[ok], 1), a.level_pulse)
        result["video_sync_scatter_ms"] = scatter * 1e3
    elif a.ref and len(a.ref) >= 2:
        points = np.array(a.ref)
        true, ok = np.polyval(np.polyfit(points[:, 0], points[:, 1], 1), pulse), np.ones(len(pulse), bool)
    else:
        raise SystemExit("Calibrating needs --video with --led and --level-pulse, or two --ref PULSE_US:DEG")
    # Pulses beyond the servo's travel leave it standing still; they must not bend the fit.
    moving = ok & (np.abs(np.gradient(raw)) > 0.2 * np.median(np.abs(np.diff(raw))))
    from_raw, from_pulse = np.polyfit(raw[moving], true[moving], 1), np.polyfit(pulse[moving], true[moving], 1)
    error = true[moving] - np.polyval(from_raw, raw[moving])
    by_pulse = {}
    for p, x in zip(pulse, np.polyval(from_raw, raw)):
        by_pulse.setdefault(p, []).append(x)
    gaps = [abs(v[0] - v[-1]) for v in by_pulse.values() if len(v) > 1]
    r.rig.save_calibration({"deg_from_raw": list(from_raw), "deg_from_pulse": list(from_pulse), "from": r.dir.name})
    fig, ax = plt.subplots(2, 1, sharex=True)
    ax[0].plot(raw[ok], true[ok], ".", raw, np.polyval(from_raw, raw), lw=1)
    ax[0].set_ylabel("true angle (deg)")
    ax[1].plot(raw[moving], error, ".")
    ax[1].set(xlabel="position feedback (counts)", ylabel="error of line (deg)")
    r.save(fig, "calibration")
    return result | {
        "deg_per_count": float(from_raw[0]),
        "deg_per_us": float(from_pulse[0]),
        "worst_nonlinearity_deg": float(np.abs(error).max()) if a.video else None,
        "up_down_gap_deg": float(np.median(gaps)) if gaps else None,
    }


def noise(r, a):
    still = r.between(r.meta["still_from_s"], r.meta["still_to_s"])
    t, x = r.t[still], r.angle[still]
    policy = np.interp(np.arange(t[0], t[-1], 0.02), t, x)  # what the policy would see, 50 times a second
    return {
        "position_noise_deg": float(x.std()),
        "position_peak_to_peak_deg": float(np.ptp(x)),
        "speed_noise_rad_s": float(np.radians(np.diff(policy) / 0.02).std()),
        "idle_a": float(np.median(r.current[still])),
    }


def reaction_time(t, y):
    """When the move really began, before it was big enough to see.

    Fits the start of a motor at full power: speed climbs towards a limit set by back-EMF. Only
    large steps give full power for long enough; smaller ones read early.
    """
    early = slice(0, (y > 0.5).argmax())
    seen = (y > 0.08).argmax()
    if (y[early] > 0.08).sum() < 4:
        return np.nan

    def move(p):
        since = np.clip(t[early] - p[0], 0, None)
        return p[1] * (since - p[2] * (1 - np.exp(-since / p[2])))

    start = (0.7 * t[seen], 10.0, 0.05)
    done = least_squares(lambda p: move(p) - y[early], start, bounds=((-0.02, 0.1, 0.002), (0.2, 1000, 5)), x_scale=(0.01, 10, 0.05))
    return done.x[0]


def step_table(r, start=-np.inf, end=np.inf, plot=None):
    """Every settled-to-settled move of at least 2 degrees."""
    rows, angle = [], r.angle
    ends = [*r.pulse_t[1:], r.t[-1]]
    for i in range(1, len(r.pulse_t)):
        t0, t1 = r.pulse_t[i], min(ends[i], r.pulse_t[i] + 0.6)
        if t0 - r.pulse_t[i - 1] < 0.4 or t1 - t0 < 0.4 or not start <= t0 < end:
            continue
        before, after = r.between(t0 - 0.05, t0), r.between(t0, t1)
        if before.sum() < 10 or after.sum() < 100:
            continue
        t, x = r.t[after] - t0, angle[after] - np.median(angle[before])
        final = np.median(x[-25:])
        if abs(final) < 2:
            continue
        y = x / final
        moved = np.convolve(y > max(0.03, 5 * angle[before].std() / abs(final)), np.ones(3), "valid") == 3
        if not moved.any() or not (y > 0.9).any():
            continue
        speed = np.radians(slope(t, x)) * np.sign(final)
        rows.append((abs(final), reaction_time(t, y), t[moved.argmax()], t[(y > 0.9).argmax()], speed.max(), slope(t, speed).max()))
        if plot is not None:
            plot.plot(t * 1e3, y, lw=0.5, alpha=0.4, color="tab:blue")
    return np.array(rows).reshape(-1, 6)


def describe_steps(rows):
    result = {}
    for size in np.unique(np.round(rows[:, 0] / 5) * 5) if len(rows) else []:
        group = rows[np.abs(rows[:, 0] - size) <= 2.5]
        names = ("latency_ms", "first_movement_ms", "reach_90_percent_ms", "peak_speed_rad_s", "peak_acceleration_rad_s2")
        result[f"{size:.0f} deg"] = {"count": len(group)} | {
            n: median_and_range(group[:, k + 1] * (1e3 if n.endswith("ms") else 1))
            for k, n in enumerate(names)
            if n != "latency_ms" or size >= 30
        }
    return result


def steps(r, a):
    fig, ax = plt.subplots()
    rows = step_table(r, plot=ax)
    ax.set(xlabel="ms after the pulse", ylabel="share of the step")
    r.save(fig, "steps")
    return describe_steps(rows)


def rate(r, a):
    return {f"{hz} Hz": describe_steps(step_table(r, start, end)) for hz, start, end in r.meta["rates"]}


def stiffness(recordings, a):
    """Sag at level against torque, over recordings with different weights."""
    torque, sag, spread = [], [], []
    for r in recordings:
        held = np.array([r.angle[r.between(*hold)].mean() for hold in r.meta["holds"]])
        torque.append(float(r.rig.gravity_torque(0, r.load_g)))
        sag.append(-held.mean())
        spread.append(np.ptp(held))
    result = {"torque_nm": torque, "sag_deg": sag, "gap_from_above_and_below_deg": spread}
    if len(set(torque)) >= 2:
        per_deg = np.polyfit(torque, sag, 1)[0]
        result["stiffness_nm_per_rad"] = float(1 / np.radians(per_deg))
        fig, ax = plt.subplots()
        ax.plot(torque, sag, "o")
        ax.set(xlabel="torque (N·m)", ylabel="sag (deg)")
        recordings[-1].save(fig, "stiffness")
    else:
        result["note"] = "Give at least two recordings with different weights to get the stiffness"
    return result


def friction(r, a):
    """Friction as torque, from the power used raising against lowering the same weight.

    When slow, power goes with torque squared. Raising takes gravity + friction and lowering takes
    gravity - friction, so the ratio gives friction without knowing the motor constants.
    """
    angle, speed = r.angle, slope(r.t, r.angle, 101)
    power, near = r.heating_power(), np.abs(angle) < 15
    up, down = near & (speed > 5), near & (speed < -5)
    gravity = float(r.rig.gravity_torque(0, r.load_g))
    if up.sum() < 100 or down.sum() < 100:
        raise SystemExit("Not enough steady movement near level in this recording")
    high, low = np.sqrt(power[up].mean()), np.sqrt(power[down].mean())
    share = (high - low) / (high + low)
    result = {"gravity_nm": gravity, "friction_nm": float(share * gravity)}
    if share > 0.6:
        result["note"] = "Friction is close to gravity here, so this is rough. Use more weight."
    return result


def torque(r, a):
    start = r.pulse_t[np.flatnonzero(np.abs(r.rig.commanded_deg(r.pulse_us)) < 1)[-1]]
    held = r.between(start + 1.0, start + 1.85)
    angle, volts, amps = r.angle[held].mean(), r.voltage[held].mean(), r.current[held].mean()
    return {
        "torque_nm": float(r.rig.gravity_torque(angle, r.load_g)),
        "sag_deg": float(-angle),
        "still_falling_deg_s": float(-np.polyfit(r.t[held], r.angle[held], 1)[0]),
        "supply_v": float(volts),
        "supply_a": float(amps),
        "heating_power_w": float(r.heating_power()[held].mean()),
    }


def heat(r, a):
    """Fits temperature = settled - rise * exp(-t / tau), and says how much was really seen."""
    t = r.t - r.t[0]
    every = np.arange(0, t[-1], 5.0)
    temp = np.interp(every, t, np.convolve(np.pad(r.temp, 250, mode="edge"), np.ones(501) / 501, "valid"))
    best = None
    for tau in np.geomspace(30, 7200, 200):
        basis = np.column_stack([np.ones_like(every), np.exp(-every / tau)])
        fit, *_ = np.linalg.lstsq(basis, temp, rcond=None)
        error = np.sum((basis @ fit - temp) ** 2)
        if best is None or error < best[0]:
            best = error, tau, fit
    _, tau, (settled, _) = best
    fig, ax = plt.subplots()
    ax.plot(t[::500] / 60, r.temp[::500], lw=0.8)
    ax.set(xlabel="minutes", ylabel="case temperature (C)")
    r.save(fig, "temperature")
    result = {
        "minutes": float(t[-1] / 60),
        "start_c": float(temp[0]),
        "end_c": float(temp[-1]),
        "settles_at_c": float(settled),
        "time_constant_min": float(tau / 60),
        "heating_power_w": float(r.heating_power().mean()),
    }
    if t[-1] < 2 * tau:
        result["note"] = "Stopped well before it settled, so settles_at_c is an extrapolation"
    return result


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return float(f"{x:.4g}") if isinstance(x, float) else x


def analyze(recordings, a) -> dict:
    """All recordings must be of the same test. Returns results by recording."""
    kinds = {r.test for r in recordings}
    if len(kinds) > 1:
        raise SystemExit(f"Analyze one kind of test at a time, not {', '.join(sorted(kinds))}")
    kind = kinds.pop()
    if kind == "stiffness":
        return rounded({"all": stiffness(recordings, a)})
    if kind == "sweep":
        raise SystemExit("Sweeps are for `servo-rig fit`")
    single = {"calibrate": calibrate, "noise": noise, "steps": steps, "rate": rate, "friction": friction, "torque": torque, "heat": heat, "replay": heat}
    return rounded({r.dir.name: single[kind](r, a) for r in recordings})
