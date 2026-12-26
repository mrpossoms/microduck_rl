"""Runs each test on the simulated servo and checks that the analysis finds its known properties."""

import json
import random
import shutil
import struct
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from servo_rig import protocol, tests, video
from servo_rig.bench import Bench, RigError
from servo_rig.cli import HERE, main
from servo_rig.config import Rig
from servo_rig.simulated import SimulatedLink

SIM = SimulatedLink


@pytest.fixture
def rig_path(tmp_path):
    path = tmp_path / "rig.toml"
    shutil.copy(HERE / "rig.toml", path)
    truth = {
        "deg_from_raw": [1 / SIM.counts_per_deg, -SIM.counts_at_level / SIM.counts_per_deg],
        "deg_from_pulse": [SIM.deg_per_us, -SIM.level_pulse * SIM.deg_per_us],
    }
    (tmp_path / "calibration.json").write_text(json.dumps(truth))
    return path


def record(rig_path, *args):
    return main(["--rig", str(rig_path), "--simulate", "record", *map(str, args), "--out", str(rig_path.parent / "out")])


def analyze(rig_path, *args):
    results = main(["--rig", str(rig_path), "analyze", *map(str, args)])
    return next(iter(results.values()))


# Protocol


def test_messages_survive_noise_and_odd_chunks():
    sent = [
        protocol.Sample(2**32 - 1, 1500, -5, -32768, 4800, 32767, 1),
        protocol.Pulse(7, 123456, 2000),
        protocol.Release(),
        protocol.Config(1000, 2000, -10, 400, 333),
    ]
    data = b"READY\r\n" + b"\xa5\x01junk".join(protocol.encode(m) for m in sent)
    parser, got, rng = protocol.Parser(), [], random.Random(0)
    while data:
        n = rng.randint(1, 7)
        got += parser.feed(data[:n])
        data = data[n:]
    got += parser.feed(bytes(40))  # lets the parser give up on a false start
    assert got == sent
    assert parser.skipped_bytes > 0


def test_damaged_message_is_dropped():
    data = bytearray(protocol.encode(protocol.Pulse(1, 2, 3)))
    data[4] ^= 1
    assert protocol.Parser().feed(bytes(data) + protocol.encode(protocol.Hello(2))) == [protocol.Hello(2)]


def test_frame_bytes_match_the_readme():
    assert protocol.encode(protocol.Set(1, 1500)).hex(" ") in (HERE / "README.md").read_text()


def test_clock_survives_rollover_and_small_reordering():
    clock = protocol.Clock()
    start = clock.seconds(2**32 - 1000)
    assert clock.seconds(1000) - start == pytest.approx(0.002)
    assert clock.seconds(500) - start == pytest.approx(0.0015)


def test_samples_fit_the_serial_link():
    sample = len(protocol.encode(protocol.Sample(*[0] * 7)))
    pulse = len(protocol.encode(protocol.Pulse(0, 0, 0)))
    assert 500 * sample + 50 * pulse < 0.9 * 115200 / 10


# Measurements


def test_steps_find_the_latency(rig_path):
    result = analyze(rig_path, record(rig_path, "steps", "--sizes", 45, "--repeats", 5, "--load-g", 100))["45 deg"]
    assert result["count"] >= 9
    assert result["latency_ms"]["median"] == pytest.approx(SIM.latency_us / 1e3, abs=1)


def test_stiffness(rig_path):
    runs = [record(rig_path, "stiffness", "--load-g", g) for g in (50, 200, 350)]
    assert analyze(rig_path, *runs)["stiffness_nm_per_rad"] == pytest.approx(SIM.stiffness(), rel=0.1)


def test_friction(rig_path):
    result = analyze(rig_path, record(rig_path, "friction", "--load-g", 200))
    assert result["friction_nm"] == pytest.approx(SIM.moving_friction(result["gravity_nm"]), rel=0.25)


def test_noise(rig_path):
    result = analyze(rig_path, record(rig_path, "noise", "--seconds", 5))
    assert result["position_noise_deg"] == pytest.approx(SIM.noise_counts / SIM.counts_per_deg, rel=0.2)


def test_torque_hold_reports_whether_the_arm_stayed_up(rig_path):
    held = analyze(rig_path, record(rig_path, "torque", "--load-g", 300))
    assert held["torque_nm"] == pytest.approx(0.3, abs=0.02) and held["sag_deg"] < 10
    assert analyze(rig_path, record(rig_path, "torque", "--load-g", 700))["sag_deg"] > 15


def test_rate_compares_pulse_rates(rig_path):
    result = analyze(rig_path, record(rig_path, "rate", "--hz", 50, 200, "--repeats", 3))
    assert set(result) == {"50 Hz", "200 Hz"} and all(result.values())


def test_heat_finds_where_the_temperature_settles(rig_path, monkeypatch):
    monkeypatch.setattr(SIM, "heat_tau_s", 30.0)
    result = analyze(rig_path, record(rig_path, "heat", "--minutes", 2, "--load-g", 200))
    torque = Rig(rig_path).gravity_torque(0, 200)
    expected = SIM.ambient_c + SIM.heat_c_per_w * (torque / SIM.kt) ** 2 * SIM.ohms
    assert result["settles_at_c"] == pytest.approx(expected, abs=2.5)


def test_replay_and_sweep_run(rig_path):
    record(rig_path, "replay", "--segment", "forward", "--minutes", 0.2, "--load-g", 100)
    record(rig_path, "sweep", "--load-g", 100)


# Calibration


def test_calibrate_from_two_references(rig_path):
    (rig_path.parent / "calibration.json").unlink()
    run = record(rig_path, "calibrate", "--points", 11)
    analyze(rig_path, run, "--ref", "1200:-27", "--ref", "1800:27")
    rig = Rig(rig_path)
    assert rig.angle_deg(SIM.counts_at_level + 20 * SIM.counts_per_deg) == pytest.approx(20, abs=1)
    assert rig.pulse_us(18.0) == pytest.approx(1700, abs=3)


def write_ring(path, link, fps=120, drop=()):
    """A locbench recording of a rotating locbench marker (id 0, 4 cm) and the sync LED."""
    tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 1, 120)
    tag = cv2.copyMakeBorder(tag, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    t_us, angle = np.array(link.history).T
    flashes, rng = np.array(link.flash_times), random.Random(1)
    with open(path, "wb") as f:
        name = b"/cam/0/video"
        f.write(b"RING" + struct.pack("<HHI", 1, 1, len(name)) + name)
        for n in range(int(t_us[-1] * 1e-6 * fps)):
            t = (n + 0.37) / fps
            picture = np.full((260, 320), 90, np.uint8)
            turn = cv2.getRotationMatrix2D((89.5, 89.5), np.degrees(np.interp(t * 1e6, t_us, angle)) + 7, 1)
            turn[:, 2] += (30, 40)
            cv2.warpAffine(tag, turn, (320, 260), dst=picture, borderMode=cv2.BORDER_TRANSPARENT)
            if ((flashes <= t) & (t - flashes < 0.025)).any():
                picture[10:30, 280:300] = 255
            if n in drop:
                continue
            read_at = 5000 + t * 1.00005 + rng.uniform(0.001, 0.004)  # its own clock, stamped late
            body = picture.tobytes()
            record = video.FRAME_HEADER.pack(int(read_at * 1e6), n, 1, video.VIDEO_HEADER.size + len(body))
            record += video.VIDEO_HEADER.pack(0, 2, len(body), 320) + body
            f.write(struct.pack("<I", len(record)) + record)


def test_calibrate_from_a_locbench_video_with_lost_frames(rig_path, tmp_path):
    rig = Rig(rig_path)
    link = SIM(rig)
    link.flash_times = []
    send = link.send

    def note_flashes(message):
        send(message)
        if isinstance(message, protocol.Pulse) and link.us - link.led_us >= 100_000:
            link.flash_times.append(link.us * 1e-6)

    link.send = note_flashes
    with Bench(link, rig, tmp_path / "out", "calibrate", {}) as bench:
        tests.calibrate(bench, SimpleNamespace(points=8))
    write_ring(tmp_path / "video.ring", link, drop={200, 201, 500, 777, 778, 779})
    (tmp_path / "calibration.json").unlink()
    result = analyze(rig_path, bench.dir, "--video", tmp_path / "video.ring", "--led", "280,10,20,20", "--level-pulse", 1500)
    assert result["video_sync_scatter_ms"] < 4
    assert result["worst_nonlinearity_deg"] < 0.3
    assert abs(result["deg_per_count"] * SIM.counts_per_deg - 1) < 0.01


def test_reads_locbench_intrinsics(tmp_path):
    path = tmp_path / "cam_0_intrinsics.bin"
    path.write_bytes(struct.pack("<I9f", 0x494E5452, 900, 910, 640, 400, 0.1, 0, 0, 0, 0))
    matrix, distortion = video.load_intrinsics(path)
    assert matrix[0, 0] == 900 and matrix[1, 2] == 400 and distortion[0] == pytest.approx(0.1)


# Simulation model


def test_fit_recovers_the_simulated_servo(rig_path, tmp_path):
    runs = [record(rig_path, "sweep", "--load-g", g) for g in (0, 150, 350)]
    runs += [record(rig_path, "steps", "--sizes", 45, "--repeats", 6, "--load-g", g) for g in (0, 200)]
    out = tmp_path / "servo.json"
    result = main(["--rig", str(rig_path), "fit", *map(str, runs), "--out", str(out)])
    assert result["error_on_unused_data_deg"] < 0.3
    model = json.loads(out.read_text())
    assert model["kt"] == pytest.approx(SIM.kt, rel=0.05)
    assert model["R"] == pytest.approx(SIM.ohms, rel=0.07)
    assert result["servo"]["stiffness_nm_per_rad"]["value"] == pytest.approx(SIM.stiffness(), rel=0.05)
    assert model["armature"] == pytest.approx(SIM.armature, rel=0.15)
    assert model["friction_base"] == pytest.approx(SIM.friction, abs=0.006)
    assert model["latency_ms"] == pytest.approx(SIM.latency_us / 1e3, abs=1)
    current = result["supply_current_a"]
    assert current["model"] == pytest.approx(current["measured"], rel=0.1)
    assert model["about"]["simulated"]


def test_fit_refuses_to_mix_servos(rig_path, tmp_path):
    runs = [record(rig_path, "torque", "--servo", s) for s in ("1", "2")]
    with pytest.raises(SystemExit, match="different servos"):
        main(["--rig", str(rig_path), "fit", *map(str, runs), "--out", str(tmp_path / "x.json")])


# Safety


def test_overheating_stops_the_test_and_keeps_the_recording(rig_path, monkeypatch):
    monkeypatch.setattr(SIM, "heat_tau_s", 5.0)
    monkeypatch.setattr(SIM, "heat_c_per_w", 100.0)
    with pytest.raises(SystemExit, match="too hot"):
        record(rig_path, "heat", "--minutes", 2, "--load-g", 200)
    (run,) = (rig_path.parent / "out").iterdir()
    assert (run / "meta.json").exists() and len((run / "samples.csv").read_text().splitlines()) > 500


def test_pulses_outside_the_limits_are_refused(rig_path, tmp_path):
    rig = Rig(rig_path)
    with Bench(SIM(rig), rig, tmp_path / "out", "x", {}) as bench, pytest.raises(RigError, match="limits"):
        bench.pulse(2500)


def test_silence_from_the_host_releases_the_simulated_servo(rig_path):
    link = SIM(Rig(rig_path))
    link.write(protocol.encode(protocol.Config(1000, 2000, -32768, 32767, 50)) + protocol.encode(protocol.Set(1, 1500)))
    data = b"".join(link.read() for _ in range(200))
    assert protocol.Fault(2) in protocol.Parser().feed(data)
    assert link.target is None
