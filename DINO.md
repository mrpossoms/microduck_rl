# DINO: research notes for a lower-cost robot

Notes on deriving a new, cheaper biped from Microduck: custom CAD (Onshape),
different actuators and a different set of joints.

The SCS0009 servo study is in `DINO.md` on `experiment/dof-reduction-6-SCS0009`.

Status, 2026-12-26: a 6-servo robot walks in simulation. FS9225M servos and parts for a test rig
are on order. Nothing has been measured on hardware yet. Prices and specs come from store listings
unless stated otherwise.

## Summary

- **Goal:** the lowest-cost robot that moves reliably. Speed does not matter much, and forward,
  back and turning are enough.
- **Six leg servos can do it in simulation:** hip yaw, hip pitch and knee on each side. No ankles, no hip roll.
- **Leading servo: Feetech FS9225M**, about $25-60 for all six, against $165 for six XL330s and
  about $412 for Microduck's fifteen. It is an ordinary PWM servo with its position on a fourth wire,
  so the robot must generate six pulses and read six analog inputs. That hardware is not designed or priced yet.
- **The main risk is the knees.** They need about 0.2 N·m on average, 40% of the servo's listed
  stall torque. Whether it can do that without overheating is unknown.
- **The simulated FS9225M is a guess**, from listed specs. The bench test replaces it with measurements.

## Next steps

Walk training is paused until there are measurements: more tuning on a guessed servo could be wasted.

| Step | Status |
|---|---|
| Servos and rig parts | on order |
| Rig design and build | to do |
| Update the Arduino sketch to protocol 2 ([spec](bench/servo_test/host/README.md)) | to do |
| Bench tests, at least two servos ([plan](docs/servo_test_plan.md)) | waits for the above |
| Host software: record, analyze, fit a model ([how it works](bench/servo_test/host/servo_rig/README.md)) | works on a simulated servo |
| Decide on lifting training's braking torque limit (below) | open |
| Put the measured servo in the simulation and retrain | waits for measurements |
| Robot CAD | after the servo passes |

- **Go or no-go:** settles below 60 °C at 0.2 N·m, reaches 0.45 N·m briefly, and both servos behave alike.
- **If only the knees overheat:** keep the FS9225M on the hips and use a stronger servo on the knees.
- **Braking torque:** training limits each motor to its stall torque, but a motor reversing at speed
  brakes harder than that. On hard reversals of a test arm the difference reached 21°. Walking rarely
  gets near the limit. Lifting it makes training match the fitted model, but new runs would not be
  strictly comparable with old ones.

## Six-joint results

Final checkpoints (iteration 2,999), one training run each, simulated without shoves. Percentages are
robots moving the right way. None fell on these commands, and all stand still when told to.

| | 6 × XL330 | 2 × XL330 (knees) + 4 × SCS0009 | 6 × FS9225M | 6 × FS9225M, newer rewards |
|---|---|---|---|---|
| Leg servo cost | $165 | $91 | $25-60 | $25-60 |
| Forward 0.1 m/s | 58% | 75% | 58% | **83%** |
| Forward 0.2 m/s | 100% | 100% | 100% | 100% |
| Back 0.2 m/s | 92% | 92% | 100% | 100% |
| Turn left / right, 0.5 rad/s | 100% / 100% | 100% / 100% | 92% / 100% | 100% / 100% |
| Leans on an end stop | no | right hip yaw | no | no |
| Run on thinker, 2026-12-24 or 25 | `velocity_xl330_6j_walk2` | `velocity_xl330_scs0009_6j_walk2` | `velocity_fs9225m_6j_walk2` | `velocity_fs9225m_6j_walk3` |

- **The newer rewards** and that run's code are on `experiment/6dof-fs9225m`.
- **The newest FS9225M robot is the best so far.** Asked for 0.2 m/s it does 0.16 forward and 0.13
  back. Its weak spot is 0.1 m/s, where about 1 robot in 6 barely moves.
- **Without hip roll they rock about twice as much** as the 8-joint robots.
- **FS9225M loads:** knees about 0.20 N·m RMS, hips up to 0.15.
- **The $91 mix is not worth pursuing:** it costs more than the FS9225M and overloads its SCS0009s.
- **An 8-joint mix with XL330 hip roll and knees ($146)** also walked, with its SCS0009s within
  their rating at iteration 1,500, but was weak going backward (58%).
- **Slow commands get worse around iteration 2,000, then mostly recover.** The likely cause is
  standing practice, which grows to 25% of robots by then. Capping it at 10% is the next thing to
  try if the slow walk needs work.

## Joint reduction experiment

The first runs, with the original rewards. The newer ones above replace their conclusions.

Freezes joints by masking the policy's output
(`src/mjlab_microduck/masked_gaussian.py`). A masked action is exactly 0, which
holds the joint at its HOME angle. The simulated robot is unchanged.

Both XL330 runs keep the full 0.82 kg robot. Ankles, neck, head and mouth are frozen in
both; the 6-joint run also freezes hip roll. `frozen_joints` on this branch is the 6-joint
set.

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
- Locked ankles do not prevent stepping, but no checkpoint passed about 0.16 m/s in this
  test. Without shoves, the best was 0.20 m/s (8 joints, iteration 500).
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
- **Torque and speed:** depend on the robot's mass and gait. Measure them in simulation for
  the real design.
- **Position can come over a serial bus or an analog wire.** An ordinary hobby servo has neither.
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
| Unitree S288 (plastic gears) | $25–89 | 19.5 g | ~0.6 N·m claimed, 0.2 also quoted | 16.5 rad/s at 12 V | 15-bit |
| Hiwonder LX-16A | $17–25 | 54 g | 1.7 N·m at 6 V | 7.5 rad/s at 7.4 V | not checked |
| Feetech SCS0009 (Waveshare SC09) | $9–19 | ~13 g | 0.23 N·m at 6 V | 10.5 rad/s | 0.29° |
| Futaba S-U300 | $13.99 | 36 g | 0.40 N·m at 6 V | 5.5 rad/s | none documented |

Assessment:

- **STS3215-C046:** candidate for legs. Nearly as fast as the XL330 with over twice
  the torque, but the weight calls for a bigger robot.
- **STS3215-C001:** too slow for legs, at less than half the XL330's speed.
- **STS3032:** close to the XL330 in weight, but weaker and not reliably cheaper.
- **SCS0009:** walks a 350 g robot in simulation, but with overloaded knees and hip roll
  (see the study on the servo branch). Listed continuous torque is only 0.074 N·m. Its 6 V rating means a 2-cell
  battery (up to 8.4 V) would need a regulator.
- **S-U300:** S.BUS2 can carry telemetry, but no listing mentions position readback.
  Not confirmed with Futaba. It is also slower, weaker and heavier than the XL330.
- **Unitree S288:** same size as the XL330, but sellers disagree on its torque and price, and
  the plastic version's $12 student price is one site's claim. Needs a bench test first.
- **Hiwonder LX-16A:** cheap and strong, but 54 g and slower than the knees need in the fastest gait.
- **HTD-45H:** $29.99 and 64 g. No cheaper than the XL330.

## Servo per joint

What each driven leg joint needs, from `scripts/joint_requirements.py`: slow commands (0.1–0.2 m/s
and turning), no shoves, 0.82 kg robot, 8 driven joints, ankles locked. Ranges span the 8-joint
baseline's checkpoints at iterations 500, 1,000 and 2,000, from liveliest to calmest gait. RMS is
for the worst command; it is what heats a servo.

| Joint | RMS torque | Peak (p99) | Speed (p99) | SCS0009 (0.074 N·m rated, 0.23 stall, 10.5 rad/s) |
|---|---|---|---|---|
| Hip yaw | 0.04–0.12 N·m | 0.09–0.31 N·m | 1.5–3.5 rad/s | fits a calm gait |
| Hip pitch | 0.05–0.15 N·m | 0.14–0.51 N·m | 1.6–7.1 rad/s | fits a calm gait, no margin at 1,000 |
| Hip roll | 0.11–0.15 N·m | 0.22–0.44 N·m | 2.8–4.6 rad/s | too weak (1.5–2×) |
| Knee | 0.18–0.23 N·m | 0.38–0.51 N·m | 4.4–8.1 rad/s | too weak (2.5–3×) |

- **Torque is the limit, not speed.** Hip roll and knee carry over 0.1 N·m even standing still.
- The iteration-2,000 policy only really walks when asked for 0.2 m/s forward, so the low ends
  are optimistic. Repeat with a policy that follows every command.
- The torques are from XL330s. A weaker servo changes the gait, so a mix must be trained.

| Leg servos | Cost | Status |
|---|---|---|
| 8 × XL330 | ~$220 | baseline |
| 4 × XL330 (knee, hip roll) + 4 × SCS0009 (hip yaw, hip pitch) | ~$146 | walks |
| 2 × XL330 (knee) + 4 × SCS0009, no hip roll | ~$91 | walks, SCS0009s overloaded |
| 6 × XL330, no hip roll | ~$165 | walks |
| **6 × FS9225M, no hip roll** | **~$25-60** | **walks; bench test next** |
| 8 × SCS0009 | ~$72 | knees and hip roll overloaded |

### More candidates (2026-12-24)

Knees need about 0.2 N·m RMS, 0.5 N·m peak and 8 rad/s.

| Servo | Price | Weight | Rated / stall at 6 V | No-load speed | Position | Fit |
|---|---|---|---|---|---|---|
| Feetech FS9225M | $4–6 marketplace, €9.90 retail | 29 g | not listed / 0.51 N·m | 8.7 rad/s | analog wire | leading choice; unproven |
| Feetech ST-3036 | $11–32 | 17.7 g | 0.15 / 0.44 N·m | 11.6 rad/s | 12-bit magnetic, bus | hips; knees overloaded |
| Feetech HL-3604 | no price found | 12.5 g | 0.14 / 0.39–0.43 N·m | 18.8 rad/s | 12-bit magnetic, bus | hips; an SCS0009-sized upgrade |
| Feetech HD-1910 | $19–37 | 21 g | 0.29 / 0.98–1.18 N·m | 9.6–11.6 rad/s | 12-bit magnetic, bus | every joint, but saves little |

- **FS9225M:** an ordinary PWM servo with its potentiometer on a fourth wire. Needs one analog
  input per servo, gives no control over the position gain, and its continuous torque is unknown.
  Bench-test it before designing around it ([plan](docs/servo_test_plan.md)).
- **HD-1910:** made for Microduck copies. Seller claims of 2.5 times the XL330's torque are not
  supported by the measured BAM model in LuwuDynamics/xgoduck_rl (Apache-2.0), which gives about
  the XL330's stall torque. Its output horn protrudes, so XL330 brackets do not fit.

Costs use $27.49 and $8.99. The two servo families speak different protocols, so plan for one
serial bus each.

## Torque penalty experiment

Branch `experiment/dof-reduction+torque_penalty` adds a penalty on (torque / rated
torque)², stepped up at iterations 500 (−0.03), 1,000 (−0.06) and 1,500 (−0.1). Everything
else matches the 8-joint run above, which is the baseline. Asked for 0.4 m/s forward, no
shoves, 32 robots, average of two tests:

| Iteration | Knee RMS, baseline | Knee RMS, penalty | Speed, baseline | Speed, penalty |
|---|---|---|---|---|
| 750 | 0.23 N·m | 0.20 N·m | 0.16 m/s | 0.14 m/s |
| 1,000 | 0.21 N·m | 0.20 N·m | 0.15 m/s | 0.13 m/s |
| 1,500 | 0.17 N·m | 0.16 N·m | 0.13 m/s | 0.11 m/s |
| 2,000 | 0.19 N·m | 0.17 N·m | 0.14 m/s | 0.11 m/s |

- At full strength the knees used 13% less torque, but the robot was 25% slower. The hips
  saved more (17–36%).
- **Shelved, not ruled out.** These rewards already favor standing still, and a torque
  penalty adds to that. A mild one (about −0.03) may be worth retrying once the robot
  follows the commanded speed.
- One run of each kind, so small differences could be chance.

## Training lessons

- **Standing still pays too well.** A motionless robot that never falls would score about
  1.33 for following speed commands. The 6-joint run scored 1.24 while barely moving.
  Lifting a foot also pays the same whether or not the robot moves.
- **Rewards that fixed it:** speed is judged on an average over about a stride and relative to the
  speed asked for, turning likewise, and steps pay only when they make progress. Resting a leg
  joint on its end stop now costs points.
- **The decline follows two schedules:** the jerky-motion penalty rises tenfold between
  iterations 500 and 1,500, and "stand still" commands grow from 2% to 25% by 2,000. The
  timing fits, but the cause is not proven.
- **Turning the shoves off makes them stronger.** With `ENABLE_VELOCITY_PUSHES = False`, the
  project's shove event is not added, so mjlab's default stays: up to ±0.5 m/s plus rotation
  every 1–3 s, instead of ±0.3 m/s every 3–6 s. To remove shoves, delete
  `cfg.events["push_robot"]`. Not fixed yet.
- **Match the joint list to the checkpoint.** `play` uses the checkout's `frozen_joints`, and a
  mismatch loads without warning. `scripts/thinker_runs.py play` takes the list from the run's
  saved settings instead.
- **Reward plots cannot tell walking from standing still.** Measure the speed at a fixed
  command as well.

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
| **6 × FS9225M** | **~$25–60** |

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
- A servo without a suitable model has to be measured on a rig. For the FS9225M, `servo-rig fit`
  does this and writes a file for `per_joint_motors`.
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

## Later

After the servo passes its bench test and the robot walks with the measured model:

1. Design the electronics: six pulse outputs, six analog inputs, a 6 V supply, and an IMU.
2. Choose the head or tail joints, if any, and set the height and mass budget.
3. Build a rough MJCF from simple shapes with those joints and masses. Train on it.
4. Do the detailed Onshape design and export it.
5. Find a stable HOME pose (3 s hold in simulation), then retrain.

## Open questions

- Can the FS9225M hold 0.2 N·m without overheating, and how alike are two of them?
- Which head or tail joints will be added?
- What height should the robot be, and can it be built within the mass the servos allow?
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
  [SC09 at $8.99](https://www.waveshare.com/sc09-servo.htm). Sellers disagree on its sensor
  (magnetic or potentiometer) and weight (11–21 g, the high figure possibly packaged).
- S288: [price and specs](https://physicalailab.io/en/unitree-s288-vs-j288-brushless-servo-price-specs/),
  [torque doubts](https://github.com/fanhao375/microduck-replica/blob/master/docs/actuator-selection.en.md),
  [$89 listing](https://www.4gltemall.com/unitree-ys-342026-s288.html)
- FS9225M: [retail and specs](https://www.premium-modellbau.de/en/feetech-fs9225m-digital-servo-29g-5-2kg-0-12sec-4-8v-6v-robotik-2700-feedback),
  [marketplace](https://feixiang668.en.made-in-china.com/product/NCKmLWuhywkv/China-2020-New-Servo-Feetech-5kg-Digital-Metal-Gear-with-Feedback-Servo-Fs9225m.html)
- [ST-3036](https://ftservo.github.io/ftservo-wiki/en/products/models/st-3036-c001/main/),
  [HL-3604](https://ftservo.github.io/ftservo-wiki/en/products/models/hl-3604-c001/main/),
  [HD-1910](https://ftservo.github.io/ftservo-wiki/en/products/models/hd-1910-c001/main/): Feetech wiki.
  HD-1910 [5-pack price](https://www.aliexpress.us/item/3256813293770552.html),
  [measured model](https://github.com/LuwuDynamics/xgoduck_rl)
- LX-16A: [Hiwonder](https://www.hiwonder.com/products/lx-16a), from search results; the page could not be opened
- S-U300: [Futaba USA](https://futabausa.com/product/s-u300-standard-servo/)
- HTD-45H: [RobotShop](https://www.robotshop.com/products/hiwonder-hiwonder-htd-45h-high-voltage-serial-bus-servo-w-45kg-torque-three-connectors-data-feedback)
- BAM models, joint lists and robot mass: read from this repo and its installed packages
