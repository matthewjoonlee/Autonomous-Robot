# Robotics Studio final demonstration

**Tuesday, December 15, 2026 · 4:15–6:15 PM · E720 Corbett Family Hall.** Week 14 invites students to arrive at 3:45 PM if able. Bring your four-digit robot ID. [Week 10](course-materials/Class%20Presentations/RS_Week10.pdf) · [Week 14](course-materials/Class%20Presentations/RS_Week14.pdf)

Use the **360-point Canvas judge sheets** for practice scoring. They supersede the 310-point breakdown in the earlier requirements. Check each item when you can demonstrate it on the assembled robot. [Official station sheets](course-materials/Final%20Score%20Sheets/Robotics_Studio_Final_Scoring_Sheets.pdf)

## 1. Robot build review · 80 points

The judge inspects the robot. There is no driving. Do this checklist with the robot **powered off and the chassis open**, and fix anything that fails before Tuesday. The sheet has four categories of 20 points.

### Electrical, wiring and safety · 20

- [ ] **Circuit correct · 5.** Trace the power path out loud, start to finish: battery → fuse → switch → Sabertooth (motors) and the 5 V supply (Pi, screen, USB). Every part is powered from where it should be, with nothing hanging loose or unused.
- [ ] **Fuse · 4.**
  - [ ] There is a fuse within a few inches of the battery's positive lead, before everything else.
  - [ ] You know its rating and why: just above the motors' combined running current, and below what the thinnest wire on that circuit can carry. Write it here: ___ A.
  - [ ] The fuse holder is closed, easy to reach and easy to point at.
  - [ ] There is a main power switch, and you can show it cuts everything.
  - [ ] No bare metal is exposed on the battery side. Battery terminals are covered.
- [ ] **Routing · 4.** Wires run in deliberate paths, not across the middle. Power and signal wires are kept apart where possible. Nothing crosses a wheel, the battery opening or a camera's view.
- [ ] **Securing · 3.** Every bundle is held with zip ties, adhesive anchors or channels every few inches. Pull gently on bundles: nothing shifts. Trim zip-tie tails flush.
- [ ] **Crimps and connectors · 3.**
  - [ ] Tug each crimp: none pulls out, and there is no bare copper outside the terminal.
  - [ ] Screw terminals (Sabertooth, fuse) are tight.
  - [ ] Plugs are fully seated (USB, camera ribbons, IMU, speaker).
  - [ ] Standoff and mount screws are tight.
- [ ] **Colors and labels · 1.** Red is + and black is −, consistently. Label the main runs (battery, motor L/R, 5 V, IMU, speaker) with tape flags or a label maker.

### Structure and mounting · 20

- [ ] **Rigid and durable · 8.** Lift the robot by the chassis and twist it gently: no flex or creak. Press each camera mount: neither one wobbles. This also protects the calibration.
- [ ] **Everything secured · 8.** Tilt the robot about 30° each way: nothing slides. Check the battery, Pi, Sabertooth, IMU (Velcro holding firmly), screen, speaker, both cameras and the center wheel. Wheels and motors have no play.
- [ ] **Layout and service · 4.**
  - [ ] Be ready to show that the battery comes out without unplugging other parts.
  - [ ] Be ready to show that the Pi's SD card and USB ports can be reached.
  - [ ] Electronics sit away from the wheels and the floor.
  - [ ] You can say one sentence about why the parts are where they are.

### 3D-printed and fabricated parts · 20

Bring the custom parts you'll talk about: camera mounts (65° bumper bridge, front mount), center wheel and CPU support if they're yours, and anything else you designed.

- [ ] **Finish · 5.** No stringing, blobs or loose support material on visible parts. Sand or trim them now.
- [ ] **Fit and alignment · 5.** Parts sit flush, holes line up and screws go in straight. The cameras point straight ahead (the session check reports this in degrees, which makes good evidence).
- [ ] **Function · 5.** For each part, one sentence on what it does: "the 65° bridge holds the near camera down at the road, so it sees the cross road right up to the bumper."
- [ ] **Design · 5.** Show the iterations. The repo has the 25°/30° mounts, the 65° trial, side-screw and tall variants. Say what changed between versions and why: the measured view, the calibration.

### Character · 20

- [ ] **Concept · 5.** Rehearse a 20-second pitch: who the character is, its name and personality, and why it fits the robot.
- [ ] **Execution and integration · 15.** Most of the category's points are here. Show how the character is part of the build itself, not a sticker on top: shell or decorations, colors, the voice and announcements, the screen. Check that decorations are attached firmly, don't block cameras, wheels or the speaker, and survive a full run.

**Before the judge:** wipe both camera lenses, charge the battery, coil and secure the charger cable, and close the chassis.

## 2. Manual course · 40 points

- [ ] **Tape accuracy · 16.** Drive the course with the PS5 controller while a spotter watches whether the **center wheel** stays on or very near the tape.
- [ ] **Smoothness · 13.** Make small steering corrections through straights and turns without jerking.
- [ ] **Pace · 11.** Maintain steady forward progress through the whole route, including turns.
- [ ] **Ambient sound (Final Requirements 5.6, Week 9; 5 points in that document, not on the score sheet).** Run `python robot_controller.py`: a different robot sound every 1–5 s, chosen at random, the whole time you drive. **Triangle** pauses/restarts it, **D-pad up/down** changes the volume. The sounds are in `sounds/ambient/`; put your character's own `.wav` files there to replace them (keep at least 5).

## 3. Lane centering and endpoint · 80 points

- [ ] **Centered start · 20.** Hold center at a steady pace with small, smooth corrections. Watch for repeated side-to-side oscillation.
- [ ] **Left offset · 10.** Regain center **before the next intersection** and settle without overshooting.
- [ ] **Right offset · 10.** Repeat from the opposite side. Record where the robot settles in each direction.
- [ ] **Disruption · 10.** During centered travel, apply the test disruption. Verify prompt, smooth recovery without repeated corrections.
- [ ] **Endpoint · 10.** Start on the road near the black exit mat. Detect the designated endpoint, stop on the mat and indicate completion. The sheet anchors correct detection at 10, nearby early/late detection at 5 and missing/incorrect detection at 0.
- [ ] **Final Requirements 6.3–6.6 (exact test setup).** Centered start: hold the center for **at least 15 ft**. Left/right offset: start with **about half the robot off the road** and be centered **within 5 ft**. Disruption: a push left or right during centered travel, recovered without manual input.
- [ ] **Audio · 10.** Across the lane and endpoint tests, listen for timely, accurate announcements of current behavior, recovery and endpoint detection.
- [ ] **Live vision · 10.** Keep the live view readable across all tests. Show lane center and tracking during recovery, then the mat evidence and detection phase on approach to the endpoint.

## 4. Integrated intersection · 80 points

Run one sign at a time. Line up before the intersection, let the robot approach and identify the sign, execute the action, exit and **continue traveling**. Reset between signs. The judge awards **4 for recognition on approach, 6 for execution and 5 for location/lane per run**. Rehearse at driving speed.

| Sign | Recognize /4 | Execute /6 | Location and lane /5 | Practice /15 |
| --- | --- | --- | --- | --- |
| Left | ☐ Left | ☐ Controlled 90° left | ☐ Report phases, begin in turn zone, finish aligned with outgoing lane | ___ |
| Right | ☐ Right | ☐ Controlled 90° right | ☐ Report phases, begin in turn zone, finish aligned with outgoing lane | ___ |
| Straight | ☐ Straight | ☐ Continue straight without pausing | ☐ Stay centered on approach, through intersection and on exit | ___ |
| Pause | ☐ Pause | ☐ Stop completely for **3–5 s**, then proceed straight. Measured ___ s | ☐ Report phases, stop in pause zone and stay centered through exit | ___ |

- [ ] **Final Requirements 7.4: pause at the turn location.** The robot stops for 1 s at the turn point inside the intersection ("Turning right"), then turns. Pause stops 4 s in the pause zone.
- [ ] **Audio across all four runs · 10.** Announce the sign, relevant location, intended action and completion. On Straight, announce while moving.
- [ ] **Live vision across all four runs · 10.** Show the sign box and correct label. Keep lane, location and action visible during execution. Relevant phases include approach, pause zone, entry, turn/action zone, exit and continued travel. Transitions can be shown while moving.

## 5. Full autonomous course · 80 points

- [ ] **Completion · 50.** Run the whole course autonomously. Multiply percent completed by 0.50 (e.g., 80% earns 40/50). For equally weighted checkpoints record ___ passed / ___ total.
- [ ] **Smoothness · 10.** Watch steering, turns and transitions between lane following and sign execution.
- [ ] **Speed · 10.** Sustain effective, steady progress throughout.
- [ ] **Visual and audio indicators · 10 combined.** Verify that a judge following the full run can read the indicators and understand the announcements.

Elapsed time ___ · Interventions/resets ___ · First missed checkpoint ___ · Practice score ___ / 360

## Plan (Dec 12–15)

**Starting point.** Nothing from the quizzes is assumed to work. The cameras moved (front camera tilted down, top camera aimed straight down on the bumper bridge), so every camera-based feature is rebuilt on the **ground calibration**, with lane, cross road and black mat all measured in inches in a top-down view. Old pixel calibrations ([lane_center.json](lane_center.json), the sign-size distance fit, recorded location references) are retired. Stations 1 and 2 don't use the cameras and are checked as they are.

**Course facts (user, Dec 12).** The layout and the number of intersections are unknown. Every intersection has a sign. The course continues until the black mat. So the full course is one loop: *follow lane → sign + intersection → action → follow lane → … → black mat → stop.*

### New program: one app for Stations 3, 4 and 5

| Part | Job | Input | Output |
| --- | --- | --- | --- |
| Road view | Lane offset (in) and heading (°) from road edges and dashes | Both cameras, top-down | lane, confidence |
| Location | Distance from the robot's front to the cross road's center line, from its measured near and far edges. Phase = approach, read sign, pause zone, entering, turn, exiting, continue | Both cameras, top-down | distance, phase |
| Sign | LEFT / RIGHT / STRAIGHT / PAUSE from the front camera, voted over several frames | Front camera | label, box |
| End detection | Large, dark, full-width region (the black mat) ahead, over several frames | Top camera (front camera for early warning) | detected, distance, ROI |
| Controller (only one commanding motors) | Lane following; at the intersection: IMU turn ±90° starting in the turn zone, then lock onto the outgoing lane; Straight keeps moving; Pause stops for 4.0 s in the pause zone, then goes straight; stop on the mat | All of the above + IMU | motor command, phase, announcements, display |

Modes on the touchscreen: **Lane** (Station 3 lane tests), **Endpoint** (Station 3B), **One intersection** (Station 4, reset between signs), **Full course** (Station 5).

### Schedule

| When | Work | Done when |
| --- | --- | --- |
| **Sat Dec 12 (lab)** | Session check. Station 1 checklist. Station 2 manual baseline. Record both cameras over straight road, each intersection, offsets and the black mat (frames for development). | Check passes. Station 1/2 practice scores written below. Recordings pushed |
| Sat–Sun | Road view + lane following on recordings, then on the robot. Station 3 lane tests scored like the sheet | Center/left/right/disruption each settle before the next intersection, no weaving |
| Sun | Location + sign + end detection on recordings; IMU turn, Straight and Pause on the robot | Each of the 4 signs passes recognize / execute / location on the sheet, 3 runs in a row |
| Mon | Full-course mode; display and audio pass; full rehearsals with a spotter scoring all 360 | Two clean full runs. **Code freeze Monday night** |
| Tue | Charge, session check, one practice run from 3:45 | — |

**If time runs short,** keep Stations 3 and 4 solid before polishing Station 5. Station 5 completion is graded as a percentage, so a run that clears most checkpoints still earns most of the 50.

### Practice log

| Date | Station / test | Observed failure or measurement | Next change | Retest |
| --- | --- | --- | --- | --- |
| Dec 13 | Station 3 lane (center, edges, pushes, mat) | Hard push: one-edge readings taken for the wrong side, steering flipped, 60° off. Mat missed in brighter light; jerky last 16 in. Robot ~0.6 in left of center | IMU/odometry check of lane readings; blue-grey = mat; IMU hold within 20 in of mat; trim 0.6 in; gain 8 + smoother steering | Aligned, pushes recover; "a little jerky" (later smoothed) |
| Dec 13 | Station 4 one intersection (R, L, S, P) | False intersections from lone yellow blobs; turns ~3 in late; Turn zone call late/early; swinging on approach | 2+ dashes (24+ in) or 4+ dashes to lock; capture-time odometry; turn at −11 in; Turn zone at −4 in; IMU hold from 20 in | Better, less jerky. Turns 88–92°, ±2.5 in spread around center, lane fixes it after |
| Dec 13 | Station 5 full course (P, R, R, L, R, mat) | **Clean run**, 131 s. Pause 4.0 s; all signs read ~40 in; 4 turns 89–92°; worst exit 4.8 in off (2nd right), back under 1 in within ~2 s; stopped 18 in onto mat | — | Repeat for consistency |
| Dec 13 | Station 5 full course (unknown layout, corners) | Corner (no sign, dashes one side) taken as an intersection: waited for a sign, drove straight off. Top camera dropped out (frame 2755); next run on the front camera alone. All 5 turns ended ~1.7 in early | Corner = no sign + dashes 80%+ on one side: says "Curve ahead", drives a 12 in quarter-circle arc without stopping. Turn at −12.5 in. START refused without the top camera. `--smooth-turns` (arc for signed turns, no stop) optional | Test corners both ways; check top camera cable |
| Dec 14 | Station 5 full course (S, P, R, R, L, R, mat), new screen, after camera check | Run before the check: ghost intersections on screen (front camera read 10% high after a crooked check placement). Re-checked with the robot centered: both cameras within 0.2 deg / 0.1 in | — | **Clean run**, 153 s, no interventions. Pause 4.1 s; signs read 31–40 in out; turns start −12.6 to −12.8 in, 89–91°; lane mean 0.33 in off (95% within 1.1 in); 2 of 4 turns exit ~1.7 in off, centered again in 1.5–4 s; stopped 18 in onto mat; vision 89 ms |
