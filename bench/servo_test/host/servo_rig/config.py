"""Rig settings (rig.toml) and the conversions from raw counts to units."""

import json
import math
import tomllib
from pathlib import Path

import numpy as np

G = 9.81


class Rig:
    def __init__(self, path):
        self.path = Path(path)
        self.settings = tomllib.loads(self.path.read_text())
        self.calibration_path = self.path.with_name("calibration.json")
        self.calibration = json.loads(self.calibration_path.read_text()) if self.calibration_path.exists() else None

    def save_calibration(self, calibration: dict):
        self.calibration = calibration
        self.calibration_path.write_text(json.dumps(calibration, indent=2) + "\n")

    # Angles: 0 = arm level, positive = arm raised.
    def _need_calibration(self) -> dict:
        if self.calibration is None:
            raise SystemExit("Not calibrated yet. Run `servo-rig record calibrate`, then `servo-rig analyze` on it.")
        return self.calibration

    def angle_deg(self, pos_raw):
        return np.polyval(self._need_calibration()["deg_from_raw"], pos_raw)

    def pulse_us(self, angle_deg: float) -> int:
        slope, offset = self._need_calibration()["deg_from_pulse"]
        return round((angle_deg - offset) / slope)

    def commanded_deg(self, pulse_us):
        return np.polyval(self._need_calibration()["deg_from_pulse"], pulse_us)

    def gravity_torque(self, angle_deg, load_g: float):
        arm = self.settings["arm"]
        moment = load_g * 1e-3 * arm["load_at_m"] + arm["mass_g"] * 1e-3 * arm["centre_of_mass_m"]
        return moment * G * np.cos(np.radians(angle_deg))

    def inertia(self, load_g: float) -> float:
        """kg·m2 about the shaft: the load as a point, the arm as a uniform rod."""
        arm = self.settings["arm"]
        return load_g * 1e-3 * arm["load_at_m"] ** 2 + 4 / 3 * arm["mass_g"] * 1e-3 * arm["centre_of_mass_m"] ** 2

    def current_a(self, raw):  # INA226 shunt voltage register: 2.5 uV per count
        return np.asarray(raw) * 2.5e-6 / self.settings["ina226"]["shunt_ohm"]

    def voltage_v(self, raw):  # INA226 bus voltage register: 1.25 mV per count
        return np.asarray(raw) * 1.25e-3

    def temp_c(self, raw):
        t, volts = self.settings["temperature"], np.asarray(raw) * self.settings["adc"]["volts_per_count"]
        if t["kind"] == "linear":
            return (volts - t["volts_at_0c"]) / t["volts_per_c"]
        volts = np.clip(volts, 1e-4, t["supply_v"] - 1e-4)
        ratio = volts / (t["supply_v"] - volts)
        ohms = t["fixed_ohm"] * (ratio if t["ntc_to_ground"] else 1 / ratio)
        return 1 / (1 / 298.15 + np.log(ohms / t["ohm_at_25c"]) / t["beta"]) - 273.15

    def temp_raw(self, celsius: float) -> int:
        t = self.settings["temperature"]
        if t["kind"] == "linear":
            volts = t["volts_at_0c"] + celsius * t["volts_per_c"]
        else:
            ohms = t["ohm_at_25c"] * math.exp(t["beta"] * (1 / (celsius + 273.15) - 1 / 298.15))
            top, bottom = (t["fixed_ohm"], ohms) if t["ntc_to_ground"] else (ohms, t["fixed_ohm"])
            volts = t["supply_v"] * bottom / (top + bottom)
        return int(min(max(volts / self.settings["adc"]["volts_per_count"], -32768), 32767))
