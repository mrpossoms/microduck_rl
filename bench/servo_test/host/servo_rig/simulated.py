"""A stand-in for the Uno and servo, following README.md's protocol, for testing without hardware.

Time is simulated, so tests run much faster than they would on the bench.
"""

import math
import random

from . import protocol as p
from .config import G

SAMPLE_US = 2000
DT_US = 250


class SimulatedLink:
    # What the analysis should find again
    latency_us = 8000  # from pulse start to the servo reacting
    stiffness = 2.7  # N·m/rad
    friction = 0.03  # N·m
    stall = 0.51  # N·m
    kt, ohms, volts = 0.65, 7.36, 6.0
    idle_a = 0.008
    noise_counts = 6.0
    counts_per_deg, counts_at_level = 110.0, 14000.0
    deg_per_us, level_pulse = 0.09, 1500.0
    ambient_c, heat_c_per_w, heat_tau_s = 24.0, 18.0, 300.0

    def __init__(self, rig, load_g=0.0, seed=0):
        arm = rig.settings["arm"]
        load, arm_kg = load_g * 1e-3, arm["mass_g"] * 1e-3
        self.moment = (load * arm["load_at_m"] + arm_kg * arm["centre_of_mass_m"]) * G
        self.inertia = 0.0018 + load * arm["load_at_m"] ** 2 + arm_kg * arm["centre_of_mass_m"] ** 2
        self.rig, self.random = rig, random.Random(seed)
        self.us = 0
        self.angle, self.speed = math.radians(-20), 0.0
        self.temp = self.ambient_c
        self.wanted = self.sent = None  # (seq, pulse_us): asked for, and on the wire
        self.pulse_us = 0
        self.target = None  # radians, what the servo is steering to
        self.pending = []  # (when, target)
        self.period_us, self.config = 20000, None
        self.heard_us = 0
        self.power = 0.0
        self.led_us = -(10**9)
        self.out = bytearray()
        self.parser = p.Parser()
        self.history = [(0, self.angle)]  # (us, radians) at every sample, for made-up video

    def now(self):
        return self.us * 1e-6

    def close(self):
        pass

    def write(self, data):
        for m in self.parser.feed(data):
            self.heard_us = self.us
            if isinstance(m, p.Set):
                if self.config is None or not self.config.min_pulse_us <= m.pulse_us <= self.config.max_pulse_us:
                    self.fault(4)
                else:
                    self.wanted = (m.seq, m.pulse_us)
            elif isinstance(m, p.Config):
                self.config, self.period_us = m, 1_000_000 // m.pwm_hz
            elif isinstance(m, p.Ping):
                self.send(p.Pong(m.seq, self.us % 2**32))
            elif isinstance(m, p.Release):
                self.release()

    def read(self):
        for _ in range(5000 // DT_US):
            self.step()
        data, self.out = bytes(self.out), bytearray()
        return data

    def send(self, message):
        self.out += p.encode(message)

    def release(self):
        self.wanted = self.sent = self.target = None
        self.pending.clear()
        self.pulse_us = 0

    def fault(self, code):
        self.release()
        self.send(p.Fault(code))

    def step(self):
        self.us += DT_US
        if self.wanted and self.us % self.period_us < DT_US and self.wanted != self.sent:
            self.sent = self.wanted
            self.pulse_us = self.sent[1]
            self.send(p.Pulse(self.sent[0], self.us % 2**32, self.pulse_us))
            if self.us - self.led_us >= 100_000:
                self.led_us = self.us
            self.pending.append((self.us + self.latency_us, math.radians((self.pulse_us - self.level_pulse) * self.deg_per_us)))
        while self.pending and self.pending[0][0] <= self.us:
            self.target = self.pending.pop(0)[1]
        self.physics(DT_US * 1e-6)
        if self.us % SAMPLE_US == 0:
            self.sample()

    def physics(self, dt):
        gravity = self.moment * math.cos(self.angle)
        if self.target is None:
            motor = 0.0
        else:
            motor = self.stiffness * (self.target - self.angle) - 0.1 * self.speed
            motor = max(-self.stall, min(self.stall, motor))
        push = motor - gravity
        if abs(self.speed) < 0.01 and abs(push) < self.friction:
            self.speed = 0.0
        else:
            way = self.speed if abs(self.speed) >= 0.01 else push
            self.speed += (push - math.copysign(self.friction, way)) / self.inertia * dt
        self.angle += self.speed * dt
        if abs(self.angle) > 1.4:  # hard stops
            self.angle, self.speed = math.copysign(1.4, self.angle), 0.0
        amps = motor / self.kt
        self.power = max(0.0, amps * amps * self.ohms + motor * self.speed)
        self.temp += (self.ambient_c + self.heat_c_per_w * amps * amps * self.ohms - self.temp) / self.heat_tau_s * dt

    def sample(self):
        self.history.append((self.us, self.angle))
        temp_raw = self.rig.temp_raw(self.temp)
        if self.config and not self.config.temp_raw_min <= temp_raw <= self.config.temp_raw_max:
            if self.wanted:
                self.fault(1)
        if self.wanted and self.us - self.heard_us > 500_000:
            self.fault(2)
        shunt = self.rig.settings["ina226"]["shunt_ohm"]
        self.send(
            p.Sample(
                self.us % 2**32,
                self.pulse_us,
                round(self.counts_at_level + math.degrees(self.angle) * self.counts_per_deg + self.random.gauss(0, self.noise_counts)),
                round((self.power / self.volts + self.idle_a) * shunt / 2.5e-6 + self.random.gauss(0, 0.5)),
                round(self.volts / 1.25e-3),
                temp_raw,
                int(self.us - self.led_us < 25_000),
            )
        )
