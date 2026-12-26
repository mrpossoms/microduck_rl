# How servo_rig works

For commands and the serial protocol, see [the README one folder up](../README.md).

```
Uno --serial--> bench.py --> recordings/<date>_<test>/ --> analyze.py --> numbers and plots
                                                      \--> fit.py -----> servo model for training
```

1. **Record.** A test in `tests.py` sends pulse widths through `bench.py`, which saves everything the
   Uno returns: 500 samples a second in `samples.csv`, the exact time of each new pulse in
   `pulses.csv`, and the settings in `meta.json`. Raw register values are kept, so a recording can be
   converted again after a better calibration.
2. **Calibrate.** Video of the marker, or two positions measured by hand, gives two straight lines:
   feedback to angle, and pulse width to angle.
3. **Analyze.** `analyze.py` measures one thing per test: latency, stiffness, friction, heating...
4. **Fit.** `fit.py` finds the servo model that best reproduces the recorded motion.

## What kind of model is it?

**A physics model**, not a polynomial or a neural network: the equations of a DC motor with
friction, in which 11 constants are unknown. This is
the m6 model of BAM, which the training simulation already uses for the XL330.

The advantages here: each constant means something and can be checked against the datasheet, about a
minute of data per weight is enough, and it behaves sensibly for loads that were never tested. The
drawback: it can only do what its equations describe. See [Limits](#limits).

Each step of the simulation (1 ms in the fit) computes:

```
duty     = gain * (target - angle)            limited to -1..1: the servo's position control
current  = (duty * supply - kt * speed) / R   kt * speed is the back-EMF
motor    = kt * current                       torque
gravity  = -moment * cos(angle)               0 degrees = arm level

friction = friction_base
         + friction_stribeck * s              s: 1 at rest, fading to 0 as it moves
         + |load_friction_external * gravity - load_friction_motor * motor|
         + friction_viscous * |speed|

acceleration = (motor + gravity - friction) / (arm inertia + armature)
```

Friction opposes the motion, and at most stops it. `target` is the commanded angle, `latency` late
and shifted by `offset`. The motor current is also limited to 1.75 A, because BAM's XL330 class does that.

| Fitted | Meaning |
|---|---|
| `kt` | Torque per amp, and back-EMF per rad/s, at the output shaft |
| `R` | Motor resistance |
| `armature` | Inertia of the rotor and gears, as felt at the output shaft |
| `gain` | How hard it pushes per radian of error. Full power at 1 / `gain` |
| `friction_base`, `friction_stribeck` | Constant friction, and the extra to get moving |
| `load_friction_motor`, `load_friction_external` | Friction that grows with the torque on the gears |
| `friction_viscous` | Friction that grows with speed |
| `latency` | From pulse start to the motor reacting |
| `offset` | Error of the rig's zero. Not part of the servo, so only reported |

BAM m6 has seven more constants that these tests cannot tell apart. They are held fixed (`FIXED` in `fit.py`).

## How the fit works

1. Cut the recordings into one-second pieces (up to 160), dropping any near the hard stops.
2. Set every fourth piece aside.
3. Simulate each remaining piece from its measured starting angle and speed, with the measured supply
   voltage and the pulses that were really sent.
4. Compare with the recording: the angle every 2 ms, and the mean supply current of the piece.
5. Adjust the constants to shrink the difference (nonlinear least squares, `scipy.optimize.least_squares`),
   and repeat 3 to 5. Outliers count for less.
6. Do this from three starting points and keep the best, in case one gets stuck.
7. Refit on four random halves of the data, to see how well each constant is pinned down.
8. Measure the error on the pieces set aside.

**Why the current matters:** back-EMF and viscous friction slow the arm in the same way. Motion alone
cannot separate them; the supply current can.

**Why several weights:** they separate friction that depends on load from friction that does not, and
the servo's own inertia from the arm's.

## Limits

- **Dead band** is not in the model. It shows up as extra friction.
- **Gear play, heating and wear** are not in it either. Fit recordings made at working temperature.
- **The controller is assumed to be proportional only.** A servo that also damps or integrates would
  fit poorly, which shows in `error_on_unused_data_deg`.
- **Training limits the torque to stall torque**, and this model does not. They differ when the motor
  brakes hard from speed.
- So far it has only been tried on the simulated servo in `simulated.py`, which follows the same equations.

## Files

| File | Does |
|---|---|
| `cli.py` | The `servo-rig` command |
| `protocol.py` | Messages to and from the Uno, and matching its clock to the computer's |
| `bench.py` | Serial connection, recording, safety stops |
| `tests.py` | The test sequences |
| `config.py` | `rig.toml`, calibration, raw counts to units |
| `video.py` | Marker angle from locbench recordings |
| `analyze.py` | Numbers and plots of each test |
| `fit.py` | The servo model |
| `simulated.py` | A stand-in for the Uno and servo, for `--simulate` and the tests |

`tests/test_servo_fit.py` in the main repo checks that `fit.py` moves exactly like BAM.
