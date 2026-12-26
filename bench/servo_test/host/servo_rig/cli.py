"""servo-rig record TEST | analyze RECORDING... | fit RECORDING... | tests"""

import argparse
import json
from pathlib import Path

from . import analyze, tests
from .bench import Bench, RigError, SerialLink
from .config import Rig

HERE = Path(__file__).resolve().parents[1]


def reference(text):
    pulse, deg = text.split(":")
    return float(pulse), float(deg)


def build_parser():
    p = argparse.ArgumentParser(prog="servo-rig", description="Servo test bench (docs/servo_test_plan.md)")
    p.add_argument("--rig", default=HERE / "rig.toml", help="settings file")
    p.add_argument("--simulate", action="store_true", help="use a simulated servo, faster than real time")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("tests", help="list the tests")

    r = sub.add_parser("record", help="run a test on the bench")
    r.add_argument("test", choices=tests.TESTS)
    r.add_argument("--load-g", type=float, default=0.0, help="weight on the arm, without the arm itself")
    r.add_argument("--servo", default="1", help="which servo this is, for the notes")
    r.add_argument("--out", default=HERE / "recordings")
    r.add_argument("--rest-deg", type=float, default=-60.0, help="where to leave the arm (0 = level)")
    r.add_argument("--points", type=int, default=25, help="calibrate: positions each way")
    r.add_argument("--seconds", type=float, default=30.0, help="noise: how long to hold still")
    r.add_argument("--sizes", type=float, nargs="+", default=[5.0, 15.0, 45.0], help="steps: degrees")
    r.add_argument("--repeats", type=int, default=25, help="steps, rate: moves each way")
    r.add_argument("--hz", type=int, nargs="+", default=[50, 100, 200, 333], help="rate: pulses a second")
    r.add_argument("--minutes", type=float, default=None, help="heat (default 60), replay (default 20)")
    r.add_argument("--motion", default=tests.KNEE_MOTION, help="replay: CSV with time_s, segment, angle_deg")
    r.add_argument("--segment", help="replay: only this part, such as forward")
    r.add_argument("--centre-deg", type=float, default=0.0, help="replay: arm angle for the motion's zero")
    r.add_argument("--flip", action="store_true", help="replay: mirror the motion")

    a = sub.add_parser("analyze", help="get results from recordings of one kind of test")
    a.add_argument("recordings", nargs="+")
    a.add_argument("--video", help="calibrate: locbench video.ring of the same test")
    a.add_argument("--led", type=lambda s: tuple(int(v) for v in s.split(",")), help="calibrate: LED's box in the picture, x,y,w,h")
    a.add_argument("--intrinsics", help="calibrate: locbench cam_<id>_intrinsics.bin")
    a.add_argument("--level-pulse", type=float, help="calibrate: pulse in us at which the arm is level")
    a.add_argument("--flip", action="store_true", help="calibrate: raising the arm turns the marker clockwise in the picture")
    a.add_argument("--ref", type=reference, action="append", help="calibrate without video: PULSE_US:DEG, at least twice")

    f = sub.add_parser("fit", help="make a simulation model from sweeps and steps of one servo")
    f.add_argument("recordings", nargs="+")
    f.add_argument("--out", type=Path, required=True, help="model file to write, .json")
    f.add_argument("--pwm-hz", type=int, default=50, help="pulses a second on the robot, for the suggested delay")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    rig = Rig(args.rig)
    if args.command == "tests":
        for name, test in tests.TESTS.items():
            print(f"{name:10s} {(test.__doc__ or '').strip().splitlines()[0] if test.__doc__ else ''}")
    elif args.command == "record":
        if args.minutes is None:
            args.minutes = 20.0 if args.test == "replay" else 60.0
        if args.simulate:
            from .simulated import SimulatedLink

            link = SimulatedLink(rig, args.load_g)
        else:
            link = SerialLink(rig.settings["serial"]["port"], rig.settings["serial"]["baud"])
        notes = {"load_g": args.load_g, "servo": args.servo, "simulated": args.simulate}
        bench = Bench(link, rig, args.out, args.test, notes)
        try:
            with bench:
                tests.TESTS[args.test](bench, args)
        except RigError as e:
            raise SystemExit(f"\nStopped: {e}\nRecorded so far: {bench.dir}") from None
        except KeyboardInterrupt:
            raise SystemExit(f"\nStopped by you, servo released.\nRecorded so far: {bench.dir}") from None
        print(f"Recorded {bench.dir}")
        return bench.dir
    elif args.command == "fit":
        from . import fit

        results = analyze.rounded(fit.run([analyze.Recording(p, rig) for p in args.recordings], args.out, pwm_hz=args.pwm_hz))
        print(json.dumps(results, indent=2))
        print(f"Wrote {args.out} and {args.out.with_suffix('.png')}")
        return results
    else:
        if args.video and (args.led is None or args.level_pulse is None):
            parser.error("--video needs --led and --level-pulse")
        results = analyze.analyze([analyze.Recording(p, rig) for p in args.recordings], args)
        print(json.dumps(results, indent=2))
        last = Path(args.recordings[-1])
        (last / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        return results


def run():
    main()


if __name__ == "__main__":
    run()
