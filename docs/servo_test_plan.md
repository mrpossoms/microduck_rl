# Servo bench test plan

Goal: decide whether the Feetech FS9225M can drive DINO's six leg joints, and replace the guesses
in its simulation model (`src/mjlab_microduck/robot/fs9225m_estimate_m6.json`) with measurements.
Test at least two servos.

The host software that runs and analyzes these tests is in `bench/servo_test/host`.

## Rig

- **Mount:** servo clamped to the bench, output shaft horizontal, weight on a light rigid arm.
- **Torque:** `(m_load * L_load + m_arm * L_arm_com) * 9.81 * cos(angle from horizontal)`.
  200 g at 10 cm, arm level, is 0.196 N·m plus the arm.
- **Marker:** a locbench ArUco marker (`marker generate 0 --size 4 --out marker.png`), centred on
  the shaft axis and facing the camera.
- **Camera:** calibrated, 120 fps, global shutter, viewing along the shaft. Exposure under 1 ms, bright light.
- **Sync LED:** in view, switched by the Uno at the moment it changes the servo command.
- **Power:** separate 6.0 V regulated supply (the servo's maximum), at least 2 A. Common ground
  with the Uno; never power the servo from the Uno's 5 V pin.
- **Current and voltage:** INA226 or similar in the servo's supply line. It sees supply current,
  which is lower than motor current except at full power, because the servo switches the motor on
  and off quickly. Compare power, not current: with the arm still, all of it becomes heat.
- **Temperature:** thermistor on the case at the motor end, and one for the room.
- **Safety:** hard stops on the arm, something soft under the weight, automatic cutoff at 60 °C case.

## Arduino Uno

- **Position feedback:** external 12-bit ADC (e.g. MCP3208). The Uno's own is 10-bit, 4.9 mV per
  step at 5 V. Check the feedback voltage range with a meter before connecting it.
- **Servo signal:** Timer1 hardware PWM on pin 9 or 10 (0.5 µs steps). The `Servo` library is fixed
  at 50 Hz and its pulses jitter when other interrupts run.
- **Sampling:** 500 Hz, streamed; 2 KB of RAM is too small to buffer a test.
- **Packet (binary, about 17 bytes):** `micros()` time, command, position, current, voltage,
  temperature, LED state, checksum. About 8.5 kB/s, against the 11.5 kB/s that 115200 baud carries.
- **More headroom:** 500000 baud, which the Uno's 16 MHz clock produces exactly.

## Timing

- Uno time is the reference. The LED places each video frame on it.
- Host round trip is worth logging, but no result should depend on it.
- One frame is 8.3 ms: get latency from the 500 Hz feedback, and use the video to check the
  feedback's angle and lag.
- The pulse itself takes 1-2 ms, and a new command waits for the next PWM period. Log when the
  pulse starts, and report latency both from the command and from the pulse.

## Tests

| # | Test | Method | Result |
|---|---|---|---|
| 1 | Calibration | Unloaded, slow sweep both ways, video as truth | Feedback volts to angle, linearity, pulse width to angle, dead band |
| 2 | Noise | Hold 30 s: unloaded, 0.2 N·m, and while moving | Position noise, and speed noise after differentiating |
| 3 | Stiffness | Arm near level; 0, 0.1, 0.2, 0.35 N·m, both directions | Sag per N·m |
| 4 | Friction and play | Raise and lower a weight slowly; then reverse the load | Friction from the power difference, backlash |
| 5 | Steps | 5, 15, 45°, unloaded and 0.2 N·m, at least 50 each at random times | Latency, speed, acceleration |
| 6 | Command rate | Repeat the 45° step at 50, 100, 200, 333 Hz; stop if it buzzes or heats | Fastest usable rate, lag saved |
| 7 | Torque limit | Raise the load in steps to 0.45 N·m, holds under 2 s, cool between | Usable peak torque, power against torque |
| 8 | Heat, hold | 0.2 N·m, arm level, until the temperature is flat or 60 °C | Temperature curve, continuous torque |
| 9 | Heat, walking | Loop the recorded knee motion (below) for 20 min | Heating in real use |
| 10 | Model data | Swing 2-3 weights through sines and steps, log everything | Data to fit the BAM model (`servo-rig fit`) |

Do 8 and 9 last, since they may damage the servo. Repeat 1 and 2 afterwards to see what changed.

## What to compare against

Simulated loads are from the finished 6 × FS9225M walk, commands up to 0.2 m/s and 0.5 rad/s,
without shoves.

| Quantity | Assumed in simulation | Needed |
|---|---|---|
| Knee torque, average (RMS) | - | 0.19 N·m, continuous |
| Hip torque, average (RMS) | - | 0.13 N·m, continuous |
| Peak torque | 0.51 N·m stall (listed) | 0.45 N·m, briefly; single 5 ms spikes reach the limit |
| Speed | 8.7 rad/s unloaded (listed) | 7 rad/s, 8 at most (walking back) |
| Stiffness | about 2.7 N·m/rad, so 4° of sag at 0.2 N·m (guess) | measure, then retrain |
| Friction | 0.02 N·m (guess) | measure, then retrain |
| Command delay | 15-30 ms | within that range, or retrain |

## Recorded knee motion (test 9)

`docs/fs9225m_knee_motion.csv`: 60 s at 100 Hz of a left knee, from iteration 2999 of the
6 × FS9225M run (`2026-12-24_15-26-15_velocity_fs9225m_6j_walk2`). The hardest-working knee of 8
simulated robots, no shoves.

| Segment | Length | Torque RMS |
|---|---|---|
| `stand` | 5 s | 0.09 N·m |
| `forward` 0.2 m/s | 20 s | 0.20 N·m |
| `turn_left` 0.5 rad/s | 10 s | 0.15 N·m |
| `back` 0.2 m/s | 10 s | 0.18 N·m |
| `turn_right` 0.5 rad/s | 10 s | 0.15 N·m |
| `stand` | 5 s | 0.11 N·m |
| All | 60 s | 0.17 N·m |

- Angles are relative to the robot's home pose, so add your own centre. They span -10° to +27°.
- **Replay `angle_deg`**, streamed from the host. `target_deg` is what the policy asked for; it
  relies on the guessed stiffness.
- A weight cannot copy `torque_nm` moment by moment. Choose one that draws the same average power
  as holding still at the RMS torque (test 7 gives power against torque): that heats the motor
  about equally. For the worst case, loop only `forward`.
- `torque_nm` comes from the estimated servo model.

## Decision

- **Go:** settles below 60 °C at 0.2 N·m, reaches 0.45 N·m, and both servos behave alike.
- **Knees only fail on heat:** keep FS9225M on the hips and use a stronger servo on the knees.
- **Stiffness, friction, delay or noise differ from the table:** not a failure. Update the
  simulation, retrain, and check that it still walks before starting CAD.
