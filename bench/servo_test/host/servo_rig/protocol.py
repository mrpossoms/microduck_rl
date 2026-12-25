"""Serial protocol, version 2. README.md has the same tables for the Arduino side.

Frame: 0xA5, type, payload (fixed length per type, little-endian), CRC-8 of type + payload.
CRC-8 is polynomial 0x07 starting at 0: `_crc8_ccitt_update` in AVR's <util/crc16.h>.
"""

import struct
from collections import namedtuple

VERSION = 2
SYNC = 0xA5

Sample = namedtuple("Sample", "t_us pulse_us pos_raw current_raw bus_raw temp_raw flags")
Pulse = namedtuple("Pulse", "seq t_us pulse_us")
Pong = namedtuple("Pong", "seq t_us")
Fault = namedtuple("Fault", "code")
Hello = namedtuple("Hello", "version")
Set = namedtuple("Set", "seq pulse_us")
Config = namedtuple("Config", "min_pulse_us max_pulse_us temp_raw_min temp_raw_max pwm_hz")
Ping = namedtuple("Ping", "seq")
Release = namedtuple("Release", "")

MESSAGES = {
    0x01: (Sample, struct.Struct("<IHhhHhB")),
    0x02: (Pulse, struct.Struct("<BIH")),
    0x03: (Pong, struct.Struct("<BI")),
    0x04: (Fault, struct.Struct("<B")),
    0x05: (Hello, struct.Struct("<B")),
    0x10: (Set, struct.Struct("<BH")),
    0x11: (Config, struct.Struct("<HHhhH")),
    0x12: (Ping, struct.Struct("<B")),
    0x13: (Release, struct.Struct("<")),
}
TYPE_OF = {cls: kind for kind, (cls, _) in MESSAGES.items()}
FAULTS = {1: "too hot", 2: "host went quiet", 3: "sensor not responding", 4: "command outside limits"}


def crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc << 1 ^ 0x07) & 0xFF if crc & 0x80 else crc << 1
    return crc


def encode(message) -> bytes:
    kind = TYPE_OF[type(message)]
    body = bytes([kind]) + MESSAGES[kind][1].pack(*message)
    return bytes([SYNC]) + body + bytes([crc8(body)])


class Parser:
    """Finds frames in a byte stream, skipping anything damaged."""

    def __init__(self):
        self._buffer = bytearray()
        self.skipped_bytes = 0

    def feed(self, data: bytes) -> list:
        self._buffer += data
        buffer, messages, i = self._buffer, [], 0
        while len(buffer) - i >= 2:
            if buffer[i] == SYNC and buffer[i + 1] in MESSAGES:
                cls, layout = MESSAGES[buffer[i + 1]]
                end = i + 3 + layout.size
                if len(buffer) < end:
                    break
                body = bytes(buffer[i + 1 : end - 1])
                if crc8(body) == buffer[end - 1]:
                    messages.append(cls(*layout.unpack(body[1:])))
                    i = end
                    continue
            i += 1
            self.skipped_bytes += 1
        del buffer[:i]
        return messages


class Clock:
    """Unwraps the Uno's 32-bit microseconds (they restart every 71.6 min) into seconds."""

    def __init__(self):
        self._last = None
        self._us = 0

    def seconds(self, t_us: int) -> float:
        if self._last is None:
            self._us = t_us
        else:  # signed difference: frames may arrive slightly out of order
            self._us += (t_us - self._last + 2**31) % 2**32 - 2**31
        self._last = t_us
        return self._us * 1e-6
