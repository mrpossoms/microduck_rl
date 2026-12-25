"""Talks to the Uno and records everything it sends."""

import csv
import glob
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .protocol import FAULTS, VERSION, Clock, Config, Fault, Hello, Parser, Ping, Pong, Pulse, Release, Sample, Set, encode

PING_EVERY_S = 0.1  # the Uno releases the servo after 0.5 s of silence
STALE_AFTER_S = 1.0


class RigError(Exception):
    pass


class SerialLink:
    def __init__(self, port: str, baud: int):
        import serial

        ports = sorted(glob.glob(port))
        if not ports:
            raise SystemExit(f"No serial port matches {port}. Set it in rig.toml.")
        self._serial = serial.Serial(ports[0], baud, timeout=0.005)  # opening the port resets the Uno

    def now(self) -> float:
        return time.monotonic()

    def read(self) -> bytes:
        return self._serial.read(max(1, self._serial.in_waiting))

    def write(self, data: bytes):
        self._serial.write(data)

    def close(self):
        self._serial.close()


class Bench:
    def __init__(self, link, rig, root, test: str, meta: dict):
        self.link, self.rig, self.meta = link, rig, {"test": test, **meta}
        name, copy = f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{test}", 1
        while (Path(root) / name).exists():
            copy += 1
            name = f"{name.split('+')[0]}+{copy}"
        self.dir = Path(root) / name
        self.dir.mkdir(parents=True)
        self._parser, self._clock = Parser(), Clock()
        self._files, self._writers = [], {}
        self._open("samples", ["t_s", *Sample._fields[1:]])
        self._open("pulses", ["t_s", "seq", "pulse_us", "sent_to_pulse_s"])
        self._seq = 0
        self._sent = {}  # seq -> host time
        self._ping_sent = {}
        self._next_ping = 0.0
        self._offset = None  # Uno time minus host time, from the quickest ping
        self._rtts = []
        self._last_sample_at = None
        self.last = None  # newest sample
        self.temps = []  # (Uno s, deg C), about one a second

    def _open(self, name, header):
        f = open(self.dir / f"{name}.csv", "w", newline="")
        self._files.append(f)
        self._writers[name] = csv.writer(f)
        self._writers[name].writerow(header)

    # Setup and shutdown
    def __enter__(self):
        try:
            self._connect()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _connect(self):
        deadline = self.link.now() + 5.0
        while self.last is None:
            if self.link.now() > deadline:
                raise RigError("No data from the Uno. Is it running the protocol 2 sketch at this baud rate?")
            self.configure()
            self._pump(0.2)
        self.run_for(0.5)

    def __exit__(self, *exc):
        try:
            self.link.write(encode(Release()))
        finally:
            if self._rtts:
                self.meta["ping_ms"] = {"min": min(self._rtts) * 1e3, "median": float(np.median(self._rtts)) * 1e3}
            self.meta["skipped_bytes"] = self._parser.skipped_bytes
            self.meta["settings"], self.meta["calibration"] = self.rig.settings, self.rig.calibration
            (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2) + "\n")
            for f in self._files:
                f.close()

    def configure(self, pwm_hz: int = 50):
        limits = self.rig.settings["limits"]
        raw = sorted((self.rig.temp_raw(limits["min_temp_c"]), self.rig.temp_raw(limits["max_temp_c"])))
        self.link.write(encode(Config(limits["min_pulse_us"], limits["max_pulse_us"], *raw, pwm_hz)))

    # Running
    def _pump(self, seconds: float):
        end = self.link.now() + seconds
        while (now := self.link.now()) < end:
            if now >= self._next_ping:
                self._next_ping = now + PING_EVERY_S
                self._seq = (self._seq + 1) % 256
                self._ping_sent[self._seq] = now
                self.link.write(encode(Ping(self._seq)))
            for message in self._parser.feed(self.link.read()):
                self._handle(message)

    def _handle(self, m):
        now = self.link.now()
        if isinstance(m, Sample):
            t = self._clock.seconds(m.t_us)
            self._writers["samples"].writerow([f"{t:.6f}", *m[1:]])
            self.last, self._last_sample_at = m, now
            if not self.temps or t - self.temps[-1][0] >= 1.0:
                self.temps.append((t, float(self.rig.temp_c(m.temp_raw))))
        elif isinstance(m, Pulse):
            t = self._clock.seconds(m.t_us)
            sent = self._sent.pop(m.seq, None)
            delay = "" if sent is None or self._offset is None else f"{t - self._offset - sent:.6f}"
            self._writers["pulses"].writerow([f"{t:.6f}", m.seq, m.pulse_us, delay])
        elif isinstance(m, Pong) and m.seq in self._ping_sent:
            sent = self._ping_sent.pop(m.seq)
            if now - sent < min(self._rtts, default=1.0):
                self._offset = self._clock.seconds(m.t_us) - (sent + now) / 2
            self._rtts.append(now - sent)
        elif isinstance(m, Fault):
            raise RigError(f"The Uno stopped the servo: {FAULTS.get(m.code, f'fault {m.code}')}")
        elif isinstance(m, Hello) and m.version != VERSION:
            raise RigError(f"The sketch speaks protocol {m.version}, this program speaks {VERSION}")

    def run_for(self, seconds: float):
        """Record for this long, watching for trouble."""
        end = self.link.now() + seconds
        while (left := end - self.link.now()) > 1e-6:
            self._pump(min(left, 0.25))
            if self.link.now() - self._last_sample_at > STALE_AFTER_S:
                raise RigError("The Uno stopped sending data")
            if self.temps[-1][1] > self.rig.settings["limits"]["max_temp_c"]:
                raise RigError(f"Servo at {self.temps[-1][1]:.0f} C")  # the Uno should have stopped first

    def pulse(self, pulse_us: int):
        limits = self.rig.settings["limits"]
        if not limits["min_pulse_us"] <= pulse_us <= limits["max_pulse_us"]:
            raise RigError(f"Pulse {pulse_us} us is outside the limits in rig.toml")
        self._seq = (self._seq + 1) % 256
        self._sent[self._seq] = self.link.now()
        self.link.write(encode(Set(self._seq, int(pulse_us))))

    def angle(self, deg: float):
        self.pulse(self.rig.pulse_us(deg))

    def ramp(self, start_deg: float, end_deg: float, deg_per_s: float):
        self.follow(lambda t: start_deg + np.sign(end_deg - start_deg) * deg_per_s * t, abs(end_deg - start_deg) / deg_per_s)
        self.angle(end_deg)

    def follow(self, angle_at, seconds: float, hz: float = 50.0):
        """Command angle_at(t) at a steady rate, without accumulating drift."""
        start, k = self.link.now(), 0
        while k / hz < seconds:
            self.angle(float(angle_at(k / hz)))
            k += 1
            if (wait := start + k / hz - self.link.now()) > 0:
                self.run_for(wait)
