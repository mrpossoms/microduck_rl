# Servo rig host software

Runs the tests of [docs/servo_test_plan.md](../../../docs/servo_test_plan.md), records everything
the Uno sends, and turns recordings into numbers. Video comes from
[locbench](https://github.com/mrpossoms/locbench).

[servo_rig/README.md](servo_rig/README.md) explains how it works and what kind of model it fits.

`uv run servo-rig tests` lists the tests. Add `--simulate` before `record` to try one without hardware.

## Use

1. Fill in `rig.toml`: arm, shunt resistor, thermistor, pulse limits.
2. Calibrate without a weight:

   ```bash
   uv run servo-rig record calibrate
   # From video, recorded with locbench during the test:
   uv run servo-rig analyze recordings/<calibrate> --video <dir>/cam/0/video.ring \
     --led X,Y,W,H --level-pulse 1500 --intrinsics cam_0_intrinsics.bin
   # Or from two positions measured by hand:
   uv run servo-rig analyze recordings/<calibrate> --ref 1200:-27 --ref 1800:27
   ```

   `--level-pulse` is the pulse at which a spirit level says the arm is level. Add `--flip` if
   raising the arm turns the marker clockwise in the picture. Angles are 0 at level, positive up.
3. Run a test, then analyze it:

   ```bash
   uv run servo-rig record steps --load-g 200 --servo 1
   uv run servo-rig analyze recordings/<steps>
   uv run servo-rig analyze recordings/<stiffness-50g> recordings/<stiffness-200g> ...
   ```

`--load-g` is the weight alone; the arm is added from `rig.toml`. Ctrl-C stops a test, releases the
servo and keeps the recording. **Releasing lets the arm drop.**

### Making a simulation model

Record sweeps with at least three weights, plus some large steps, all of one servo. Set `idle_a` in
`rig.toml` first: the fit uses the supply current.

```bash
uv run servo-rig record sweep --load-g 0 --servo 1       # and 150, 350
uv run servo-rig record steps --sizes 45 --load-g 200 --servo 1
uv run servo-rig fit recordings/<sweeps and steps> --out ../../../src/mjlab_microduck/robot/fs9225m_servo1_m6.json
```

- Writes a BAM m6 file that training loads as it is, and a plot of measured against simulated motion.
- Prints the settings that belong in `tasks/fs9225m_velocity_env_cfg.py` with it: gain, action scale and delay.
- A quarter of the data is kept out of the fit. `error_on_unused_data_deg` is the number to judge it by.
- `from_half_the_data` is the range each value takes when refitted on random halves. Wide means the
  data does not pin it down.
- Read the `warnings`. A dead band gets no warning of its own: it shows up as extra friction.
- Repeat for each servo: the spread between them is what training should randomize over.

### Recording video with locbench

```bash
cam config 0 --width 640 --height 400 --framerate 120 --format grey
cam capture start 0
ring record -o <dir> /cam/0/video     # Ctrl-C when the test is done
```

Grey 640 x 400 at 120 fps is about 30 MB/s. Lost frames are detected and allowed for. Use `bgr` for
locbench's `cal`, which expects colour.

Only calibration uses the video. The other tests rely on the servo's feedback, once calibrated.

## Protocol 2: what the sketch must do

Frame: `0xA5`, type, payload, CRC-8 of type + payload. Little-endian. The CRC is
`_crc8_ccitt_update` from `<util/crc16.h>`, starting at 0. No text on the line; it would be skipped.
Example, `Set` with seq 1 and 1500 us: `a5 10 01 dc 05 51`

| Type | Uno sends | Payload |
|---|---|---|
| 0x01 | Sample, 500 a second | `u32 t_us, u16 pulse_us, i16 position, i16 shunt, u16 bus, i16 temperature, u8 flags` |
| 0x02 | Pulse: the first pulse of a new width has started | `u8 seq, u32 t_us, u16 pulse_us` |
| 0x03 | Pong, at once | `u8 seq, u32 t_us` |
| 0x04 | Fault: 1 too hot, 2 host quiet, 3 sensor missing, 4 pulse outside limits | `u8 code` |
| 0x05 | Hello, once at startup | `u8 version` (2) |

| Type | Host sends | Payload |
|---|---|---|
| 0x10 | Set the pulse, from the next period on | `u8 seq, u16 pulse_us` |
| 0x11 | Config | `u16 min_us, u16 max_us, i16 temperature_min, i16 temperature_max, u16 pulses_per_second` |
| 0x12 | Ping, 10 a second | `u8 seq` |
| 0x13 | Release: stop the pulses | none |

- **All readings are raw register values:** ADC counts, and INA226 shunt (0x01) and bus (0x02)
  registers. The host converts them. `pulse_us` in a sample is 0 when released.
- **`t_us` in Pulse** is `micros()` at the pulse's rising edge, best taken in the Timer1 interrupt.
- **Sync LED:** on at that same moment, for about 25 ms. Skip it if the last flash started less than
  100 ms ago. `flags` bit 0 is the LED.
- **No pulses until Config and Set have arrived.** Then the servo does not jump at power-up.
- **Release and send Fault** when the temperature reading leaves its limits, when nothing valid has
  arrived for 500 ms, when a sensor stops answering, or when a pulse is outside the limits.
- **Temperature** can be read once a second. Repeat the last value in between.

This is 9.5 of the 11.5 kB/s that 115200 baud carries at 50 commands a second.

## Tests

`uv run pytest` runs every test on a simulated servo and checks that the analysis finds the
latency, stiffness, friction, noise and heating it was given.
