# DINO: research notes for a lower-cost robot

Notes on deriving a new, cheaper biped from Microduck: custom CAD (Onshape),
different actuators and a different set of joints.

Status: simulation only, updated 2026-12-24. Nothing has been bought, designed or
measured on hardware. Prices and specs come from store listings unless stated otherwise,
so check them before ordering.

## Summary

- The policy needs measured joint positions and velocities, so servos must report
  position. That means **serial bus servos**, not ordinary hobby (PWM) servos.
- **Fewer joints saves more than cheaper servos.** Six XL330s cost about $165,
  against about $412 for the current fifteen.
- If more joints or a bigger robot are needed, the **Feetech STS3215-C046** is the
  best low-cost leg servo found. It weighs about three times as much as an XL330.
- The Futaba S-U300 is not recommended: no documented position feedback.

- **A 350 g robot walks on 8 simulated SCS0009 servos**, but slowly: about 0.15 m/s when
  asked for 0.4 m/s.
- **Its knees and hip roll are overloaded**, at about 1.6 and 1.5 times the servo's listed
  continuous torque.
- **Cutting mass alone barely helps.** The same policy at 150 g needs only about 10% less
  knee torque. How hard the policy drives the servos seems to matter more than weight.

**Next decision:** can 6 servos, less mass and a torque penalty in training bring every
joint under 0.074 N·m? See [SCS0009 feasibility study](#scs0009-feasibility-study).

## Joint reduction experiment

Freezes joints by masking the policy's output
(`src/mjlab_microduck/masked_gaussian.py`). A masked action is exactly 0, which
holds the joint at its HOME angle. The simulated robot is unchanged.

Both XL330 runs keep the full 0.82 kg robot. Ankles, neck, head and mouth are frozen in
both; the 6-joint run also freezes hip roll.

| Run on thinker (`logs/rsl_rl/velocity/`) | Active joints, each leg |
|---|---|
| `2026-12-23_06-10-17_velocity` (8 joints) | hip yaw, hip roll, hip pitch, knee |
| `2026-12-23_13-46-46_velocity` (6 joints) | hip yaw, hip pitch, knee |

**Both walk early in training, then get worse.** Average forward speed when asked for
0.4 m/s:

| Iteration | 6 joints | 8 joints |
|---|---|---|
| 500 | 0.13 m/s | 0.16 m/s |
| 1,000 | 0.15 m/s | not tested |
| 2,000 | 0.10 m/s | 0.14 m/s |
| 6,500 | 0.01 m/s | not tested |
| 10,500 | not tested | 0.09 m/s |

(16 robots per command for 8 s, with mjlab's default shoves active.)

- By iteration 6,500 the 6-joint policy mostly stands still, though it still turns.
- Locked ankles do not prevent stepping, but no checkpoint tested passed about 0.16 m/s.
- The likely cause is the rewards; see [Training lessons](#training-lessons).

Motor torque of the 6-joint `model_2000.pt` (left/right average). It was barely walking,
so these are not the loads of a good gait:

| Joint | RMS (N·m) | 95th percentile (N·m) | 95th percentile speed (rad/s) |
|---|---|---|---|
| Knee | 0.18 | 0.38 | 5.2 |
| Hip pitch | 0.12 | 0.27 | 4.5 |
| Hip yaw | 0.08 | 0.16 | 2.6 |

Limits of the experiment:

- Frozen joints still flex under load and keep their servo mass. A robot without
  those servos would be lighter and stiffer.
- The mask is not saved in the checkpoint. Playing a checkpoint with a different
  `frozen_joints` list loads without warning and gives wrong behavior.
- Masking can only test removing joints. Added joints need a new model.

## Servo requirements

- **Position feedback:** 30 of the policy's 65 inputs are measured joint positions
  (15) and velocities (15).
- **Torque and speed:** measured in simulation for a 350 g stand-in (see
  [SCS0009 feasibility study](#scs0009-feasibility-study)). Repeat for the real design.
- **Bus speed:** the policy runs at 50 Hz, so every servo must be read and written
  within 20 ms.
- **A simulation model:** see [Servo modeling](#servo-modeling).

## Servo comparison

| Servo | Price (USD) | Weight | Stall torque | No-load speed | Position step |
|---|---|---|---|---|---|
| Dynamixel XL330-M288 (current) | $27.49 | 18 g | 0.60 N·m at 6 V | 12.9 rad/s at 6 V | 0.088° |
| Feetech STS3215-C046 | $17–24 | ~55 g | 1.41 N·m at 7.4 V | 11 rad/s | 0.088° |
| Feetech STS3215-C001 | $23–27 | ~55 g | 1.9 N·m at 7.4 V | 5.4 rad/s | 0.088° |
| Feetech STS3032 | $24–49 | ~20 g | 0.44 N·m at 6 V | not found | 0.088° |
| Feetech SCS0009 | $9–19 | ~13 g | 0.23 N·m at 6 V | 10.5 rad/s | 0.29° |
| Futaba S-U300 | $13.99 | 36 g | 0.40 N·m at 6 V | 5.5 rad/s | none documented |

Assessment:

- **STS3215-C046:** candidate for legs. Nearly as fast as the XL330 with over twice
  the torque, but the weight calls for a bigger robot.
- **STS3215-C001:** too slow for legs, at less than half the XL330's speed.
- **STS3032:** close to the XL330 in weight, but weaker and not reliably cheaper.
- **SCS0009:** walks a 350 g robot in simulation, but overloaded (see below). Listed continuous torque is only 0.074 N·m. Its 6 V rating means a 2-cell
  battery (up to 8.4 V) would need a regulator.
- **S-U300:** S.BUS2 can carry telemetry, but no listing mentions position readback.
  Not confirmed with Futaba. It is also slower, weaker and heavier than the XL330.
- **Hiwonder LX-16A / HTD-45H:** also report position. Not evaluated in detail; the
  HTD-45H was listed at $29.99 and 64 g.

## SCS0009 feasibility study

**Question:** how light must the robot be to walk on SCS0009 servos?

**Setup:** `src/mjlab_microduck/tasks/dino_velocity_env_cfg.py` uses Microduck's
geometry with all masses and inertias scaled, SCS0009 servos on every joint, and
the policy driving only the joints in `ACTIVE_JOINTS`. The others hold HOME. The results
below use 8: left/right hip yaw, hip roll, hip pitch, knee. One task per mass:
`Mjlab-Velocity-Flat-Dino-SCS0009-{350,450,550}g`.

Branch `experiment/dof-reduction-6-SCS0009` now drives 6 joints (no hip roll), so play the
8-joint checkpoints on `experiment/dof-reduction-8-SCS0009`. New runs on the 6-joint branch
are saved as `dino_scs0009_6j_<mass>g`; the 8-joint run has no joint count in its name.

**Holding still, no policy:** knee RMS is 0.04 N·m at 350 g and 0.07 N·m at 550 g. So
at 550 g, standing alone uses nearly all the listed continuous torque.

### Results at 350 g, 8 joints

Run `dino_scs0009_350g/2026-12-23_19-49-14_dino_scs0009_350g`: 4,000 iterations with
randomization on. On the Mac, its checkpoints are in `dino/8/scs0009/` (not in git).

**It walks, slowly.** Average speed of the final checkpoint for fixed commands:

| Command | Actual |
|---|---|
| Forward 0.4 m/s | 0.15 m/s |
| Backward 0.3 m/s | 0.11 m/s |
| Sideways 0.25 m/s | 0.07 m/s |
| Turn 1.0 rad/s | 0.80 rad/s |

(8 robots per command for 8 s, with mjlab's default shoves active.) Forward speed did not
improve after iteration 750; later training improved turning and smoothness. Without
shoves the robot did not fall in 4.3 robot-minutes of forward walking.

**Knees and hip roll are overloaded.** Final checkpoint, asked for 0.4 m/s forward, no
shoves or randomization, left/right:

| Joint | RMS (N·m) | Compared with 0.074 N·m |
|---|---|---|
| Knee | 0.12 / 0.12 | 1.6–1.7× |
| Hip roll | 0.12 / 0.11 | 1.4–1.6× |
| Hip pitch | 0.07 / 0.05 | 0.7–1.0× |
| Hip yaw | 0.06 / 0.06 | 0.8× |

The knees are at full power about 3% of the time. With shoves, hip pitch and hip yaw also
reach or slightly pass the limit. Held ankles, neck and head stay at or below about
0.03 N·m.

**Some of the load was avoidable.** From iteration 750 to 1,500, knee RMS fell from 0.17 to
0.12 N·m while walking improved. After that it barely changed (0.11 at the end). These
three were measured with mixed commands and frequent shoves.

### Effect of mass

The same 8-joint policy on lighter robots, without retraining (0.4 m/s forward, no shoves):

| Mass | Knee RMS (N·m) | Hip roll RMS (N·m) | Speed |
|---|---|---|---|
| 350 g | 0.12 / 0.12 | 0.12 / 0.11 | 0.16 m/s |
| 250 g | 0.12 / 0.11 | 0.10 / 0.10 | 0.13 m/s |
| 200 g | 0.11 / 0.11 | 0.10 / 0.09 | 0.12 m/s |
| 150 g | 0.11 / 0.11 | 0.09 / 0.09 | 0.12 m/s |

- Torque does not scale with mass here. An earlier estimate that assumed so, giving a
  0.33 kg limit, was too optimistic.
- A policy trained at the lower mass could behave differently, but no current reward
  favors using less torque.
- **6 joints on SCS0009s is still open.** The 6-joint XL330 policy (iteration 1,000), moved
  to SCS0009s without retraining, barely walked and fell often. That says little about a
  policy trained for them.

### Measuring

Measure a trained checkpoint with:

```bash
uv run scripts/joint_load_bench.py <TASK_ID> --checkpoint-file <model.pt>
```

This runs in play mode, so shoves are included. Its velocity error cannot tell walking from
standing still; also measure distance covered at a fixed command.

Suggested pass marks: at least 0.3 m/s when asked for 0.4, few falls, every joint's RMS
under 0.074 N·m, and 95th percentile torque comfortably under 0.226 N·m.

**Limits:**

- The servo model (`robot/scs0009_estimate_m1.json`) is an estimate. It matches the
  listed stall torque and no-load speed; friction, inertia and position gain are guesses.
- It does not model heating, gear wear, backlash or the coarser 0.29° position steps.
- Even a good result only justifies buying a few servos to measure.

**Mass budget** (about 13 g per servo). What is left covers structure, battery, computer,
wiring and sensors:

| Servos | Servo mass | Left at 350 g | Left at 250 g |
|---|---|---|---|
| 11 (8 legs + 3 head or tail) | 143 g | 207 g | 107 g |
| 8 | 104 g | 246 g | 146 g |
| 6 | 78 g | 272 g | 172 g |

## Training lessons

- **Standing still pays too well.** A motionless robot that never falls would score about
  1.33 for following speed commands; DINO scored 1.11 while walking. Lifting a foot also
  pays the same whether or not the robot moves.
- **The decline follows two schedules:** the jerky-motion penalty rises tenfold between
  iterations 500 and 1,500, and "stand still" commands grow from 2% to 25% by 2,000. The
  timing fits, but the cause is not proven.
- **Turning randomization off makes the shoves stronger.** With `ENABLE_VELOCITY_PUSHES`
  off (`ENABLE_RANDOMIZATION = False` on the 8-servo branch), the project's shove event is
  not added, so mjlab's default stays: up to ±0.5 m/s plus rotation every 1–3 s, instead of
  ±0.3 m/s every 3–6 s. To remove shoves, delete `cfg.events["push_robot"]`. Not fixed yet.
- **Match the task and joint list to the checkpoint.** A mismatch loads without warning
  and plays the policy on the wrong robot:

| Checkpoint | Task | Joint list |
|---|---|---|
| DINO SCS0009 | `Mjlab-Velocity-Flat-Dino-SCS0009-<mass>g` | `ACTIVE_JOINTS` in `dino_velocity_env_cfg.py` |
| XL330, 6 or 8 joints | `Mjlab-Velocity-Flat-MicroDuck` | `frozen_joints` in `microduck_velocity_env_cfg.py` |

- The actuators and joint list a run used are saved in its `params/env.yaml` and
  `params/agent.yaml`.

## Cost scenarios

Servos only, excluding electronics, battery, printing and spares.

| Setup | Servo cost |
|---|---|
| 15 × XL330 (Microduck today) | ~$412 |
| 10 × XL330 | ~$275 |
| 10 × STS3215-C046 | ~$170–240 |
| 6 × XL330 | ~$165 |
| 11 × SCS0009 (8 legs + 3 head or tail) | ~$99–209 |
| 8 × SCS0009 | ~$72–152 |
| 6 × SCS0009 | ~$54–114 |

The 6 × XL330 option also keeps the existing servo model and the robot's small size.

## Servo modeling

Training uses BAM, a servo model fitted to measurements of the real hardware.
Changing gains in the robot XML has no effect, because BAM replaces them.

Models bundled with the installed BAM package:

| Servo | Models | Notes |
|---|---|---|
| XL330 (plastic gears) | m1–m6 | m6 is used on 10 joints today |
| XL330 (metal gears) | m6 | Used on hip pitches, knees, neck pitch; 1 A current limit |
| STS3215, 7.4 V | m1 only | Simplest friction model |
| XL320, MX-64, MX-106, eRob 80 | m1–m6 | |

- **The STS3215 model probably does not represent the C046.** Its fitted constants
  imply a no-load speed of about 6 rad/s at 7.4 V, close to the C001 (5.4) and far
  from the C046 (11). This is an inference; the package does not name the version.
- A servo without a suitable model has to be recorded on a pendulum rig, fitted with
  `bam.fit`, and loaded through `json_path`.
- Mixing servo families needs code: per-joint motors currently work only for closely
  related BAM actuator classes.

When changing servo, update:

- `_BAM_ACTUATOR_KWARGS` in `src/mjlab_microduck/robot/microduck_constants.py`: motor,
  `kp_fw`, the `vin_*` settings and the command delay
- `per_joint_motors`, or some joints will remain XL330s
- `scripts/infer_policy.py`, which has its own copy of the servo setup

## New robot model

A different joint set makes this a new robot. It needs its own layout, robot config,
tasks and runtime. Microduck checkpoints and the Microduck daemon will not carry over.

What the training code expects from the MJCF:

- Joint names and order matching the layout (`src/mjlab_microduck/layout.py` today)
- Unactuated joints prefixed `passive_`
- Body `trunk_base`; sites `imu`, `left_foot`, `right_foot`
- Geoms `left_foot_collision`, `right_foot_collision`
- The sensors in `src/mjlab_microduck/robot/microduck/sensors.xml`
- The bodies in `HEAD_BODY_NAMES` (velocity config), or an updated list

For the Onshape design:

- Name joint mates `dof_<joint_name>` for `onshape-to-robot`.
- Give every part a material or a measured mass.
- Add mate connectors for the IMU and both feet.
- After export, check total mass, center of mass, and every joint's axis sign and range.

Size-dependent settings to retune: HOME pose, foot clearance (2 cm today), air time
(0.125–0.3 s), command speeds, pushes, and center-of-mass randomization.

For reference, the simulated Microduck weighs 0.82 kg.

## Plan

1. Train 6 joints on SCS0009s at about 250 g with a torque penalty, and with the shove
   problem fixed. Check walking speed and torque at every checkpoint. If speed declines
   again, change the rewards so that standing still pays less.
2. If it walks within the torque limits, buy two or three SCS0009s. Check bus speed and
   fit a BAM model from measurements, then retrain with it.
3. If it does not, try shorter legs or feet closer together, then compare 8 × XL330 with a larger STS3215-C046 robot.
4. Choose the head or tail joints, and set the height and mass budget.
5. Build a rough MJCF from simple shapes with those joints and masses. Train on it.
6. Do the detailed Onshape design and export it.
7. Find a stable HOME pose (3 s hold in simulation), then retrain.

## Open questions

- Can a torque penalty bring the knees under 0.074 N·m without stopping the walk?
- Would driven ankles raise the walking speed?
- Which head or tail joints will be added?
- What height should the robot be, and can it be built within the mass the servos allow?
- Which servo will be used, and can one type cover every joint?
- What will run the policy on the robot in place of the Microduck daemon?

## Sources

- XL330-M288: [specs](https://docs.robotis.com/docs/dxl/model_reference/x_series/xl_series/xl330-m288/),
  [price](https://robotis.us/products/dynamixel-xl330-m288-t)
- STS3215: [C046](https://openelab.com/products/feetech-sts3215-c046-servo),
  [C001](https://www.robotshop.com/products/feetech-74v-19kg-magnetic-encoding-servo-sts3215-c001),
  [$17 listing](https://rcdrone.top/products/feetech-sts3215-20kg-servo),
  [datasheet](https://www.mantech.co.za/datasheets/products/sts3215-200620a-1.pdf),
  [weight](https://core-electronics.com.au/feetech-sts3215-smart-servo.html.md),
  [encoder](https://www.dfrobot.com/product-2961.html)
- STS3032: [retail](https://aifitlab.com/products/feetech-sts3032-servo-motor),
  [wholesale](https://www.alibaba.com/product-detail/STS3032-6V-4-5kg-magnetically-coded_1600982512336.html)
- SCS0009: [specs](https://www.xirkit.io/products/feetech-scs0009-2-3-kg-cm-micro-servo-cdf9),
  [price](https://rcdrone.top/products/feetech-scs0009-ultra-compact-servo-6v-2-3kg-for-amazing-hand-and-hopejr).
  The $9 low end was a Seeed Studio price seen in search results.
- S-U300: [Futaba USA](https://futabausa.com/product/s-u300-standard-servo/)
- HTD-45H: [RobotShop](https://www.robotshop.com/products/hiwonder-hiwonder-htd-45h-high-voltage-serial-bus-servo-w-45kg-torque-three-connectors-data-feedback)
- BAM models, joint lists and robot mass: read from this repo and its installed packages
