"""Marker angle from a locbench camera recording, placed on the Uno's clock with the sync LED.

locbench captures and records (`cam`, `ring record`), prints the markers (`marker generate`) and
calibrates the lens (`cal`). This reads its files: the layouts mirror include/data/*.hpp,
tools/ring/main.cpp and scripts/ringdata there, and must be kept in step by hand.

It reads the video, not `marker track`'s poses: those need 30 detections in a row before
they are published, and come from full 3D pose fits, which are noisier than the in-plane angle.
"""

import struct
from pathlib import Path

import cv2
import numpy as np

LED_GAP_S = 0.1  # the Uno skips a flash that would start this soon after the previous one
FRAME_HEADER = struct.Struct("<QIHI")  # timestamp_us, sequence_id, next_hdr_type, tail_bytes
VIDEO_HEADER = struct.Struct("<BBIH")  # camera_id, format, body_size_bytes, width
CHANNELS = {1: 3, 2: 1}  # PixelFormat: OPENCV_BGR, OPENCV_GREY
# locbench picks the marker's grid from its size, so try them all until one is found
DICTIONARIES = (cv2.aruco.DICT_4X4_1000, cv2.aruco.DICT_5X5_1000, cv2.aruco.DICT_6X6_1000, cv2.aruco.DICT_7X7_1000)


def read_ring(path):
    """Yields (timestamp in seconds, grey image) from a locbench video.ring."""
    with open(path, "rb") as f:
        if f.read(4) not in (b"RING", b"ECH0"):
            raise SystemExit(f"{path} is not a locbench recording")
        version, kind, name_length = struct.unpack("<HHI", f.read(8))
        if version != 1 or kind != 1:
            raise SystemExit(f"{path}: expected a version 1 video recording, got version {version}, type {kind}")
        f.read(name_length)
        while len(size := f.read(4)) == 4:
            raw = f.read(struct.unpack("<I", size)[0])
            if len(raw) < struct.unpack("<I", size)[0]:
                return  # recording was cut off mid-frame
            t_us = FRAME_HEADER.unpack_from(raw)[0]
            _, pixel_format, length, width = VIDEO_HEADER.unpack_from(raw, FRAME_HEADER.size)
            start, channels = FRAME_HEADER.size + VIDEO_HEADER.size, CHANNELS[pixel_format]
            image = np.frombuffer(raw, np.uint8, length, start).reshape(-1, width, channels)
            yield t_us * 1e-6, image[..., 0] if channels == 1 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def load_intrinsics(path):
    """Camera matrix and distortion from locbench's cam_<id>_intrinsics.bin."""
    raw = Path(path).expanduser().read_bytes()
    if len(raw) != 40 or raw[:4] != struct.pack("<I", 0x494E5452):
        raise SystemExit(f"{path} is not a locbench intrinsics .bin file")
    fx, fy, cx, cy, *distortion = struct.unpack("<9f", raw[4:])
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.array(distortion)


def make_detector(dictionary):
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary), parameters)


def track(frames, led_box, intrinsics=None):
    """Per frame: camera time, marker angle in degrees (NaN where not seen), LED brightness.

    Counter-clockwise in the picture is positive.
    """
    x, y, w, h = led_box
    detectors = [make_detector(d) for d in DICTIONARIES]
    times, angles, led = [], [], []
    for t, grey in frames:
        times.append(t)
        led.append(grey[y : y + h, x : x + w].mean())
        angle = np.nan
        for detector in detectors:
            corners, _, _ = detector.detectMarkers(grey)
            if len(corners):
                detectors = [detector]  # one marker on the rig: stay with its grid
                c = corners[0]
                if intrinsics is not None:
                    c = cv2.undistortPoints(c.reshape(-1, 1, 2), *intrinsics).reshape(1, 4, 2)
                across = (c[0, 1] - c[0, 0]) + (c[0, 2] - c[0, 3])
                angle = np.degrees(np.arctan2(-across[1], across[0]))
                break
        angles.append(angle)
    angles, seen = np.array(angles), ~np.isnan(angles)
    if not seen.any():
        raise SystemExit("The marker was never found in the video")
    angles[seen] = np.degrees(np.unwrap(np.radians(angles[seen])))
    return np.array(times), angles, np.array(led)


def frame_numbers(times):
    """Which camera frame each one was, counting lost frames.

    locbench stamps a frame when it is read, a few ms late by a varying amount, and drops some
    if the recorder falls behind. The camera itself is regular, so count whole periods.
    """
    period = np.median(np.diff(times))
    for _ in range(3):  # refine the period, so that rounding holds up over a long recording
        n = np.cumsum([0, *np.maximum(1, np.round(np.diff(times) / period))])
        period = np.polyfit(n, times, 1)[0]
    return n, period


def flashes(pulse_times):
    """Which pulses the Uno flashed the LED for."""
    kept = []
    for t in pulse_times:
        if not kept or t - kept[-1] >= LED_GAP_S:
            kept.append(t)
    return np.array(kept)


def uno_times(times, led, pulse_times):
    """Uno time of every frame, and the scatter of the fit in seconds.

    The LED comes on up to one frame before it is seen, so on average half a frame before.
    """
    n, period = frame_numbers(times)
    on = led > (led.min() + led.max()) / 2
    first = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    first = first[n[first] - n[first - 1] == 1]  # a lost frame there would hide when it came on
    seen, sent = n[first] - 0.5, flashes(pulse_times)
    if len(seen) < 5:
        raise SystemExit(f"Only {len(seen)} LED flashes found. Check --led.")
    # Try pairing the first few flashes seen with each one sent, then match the rest by time.
    best = None
    for k in range(min(5, len(seen))):
        for t0 in sent:
            fit = np.array([period, t0 - period * seen[k]])
            for tolerance in (0.02, 0.02, 1.5 * period):
                expected = np.polyval(fit, seen)
                nearest = sent[np.abs(sent[None] - expected[:, None]).argmin(1)]
                good = np.abs(nearest - expected) < tolerance
                if good.sum() < 5:
                    break
                fit = np.polyfit(seen[good], nearest[good], 1)
            else:
                scatter = np.std(nearest[good] - np.polyval(fit, seen[good]))
                if best is None or (good.sum(), -scatter) > (best[2], -best[1]):
                    best = fit, scatter, good.sum()
    if best is None or best[2] < 0.8 * len(seen) or best[1] > period:
        raise SystemExit("Video and recording do not line up. Are they from the same test, and is --led right?")
    return np.polyval(best[0], n), best[1]
