"""Final course controller logic: lane, intersections, signs, end mat. No hardware.

The controller owns every decision and the only motor command (Week 13/14). It is
fed, many times a second:
  - the IMU heading (degrees, + = right),
  - the motor command actually applied since the last update (for odometry),
  - the newest road perception result (road_worker) and steady sign label (sign_service).
It returns the motor command, the phase to show, and phrases to say.

Distances: everything in inches along the road, from measured geometry.
  D  = cross-road center line distance ahead of the FRONT BUMPER (+ = still ahead),
       from the cross road's dashes (48 in down to ~2 in), then odometry.
  The drive wheels (turning point) are AXLE_IN behind the bumper (measured 13+ in,
  Dec 12); a 90 deg turn started with them over the center line lands centered.

Intersection stages (front bumper D unless noted; Week 10 zones, spaced so each
can be announced):
  Read the sign          cross road locked within READ_IN (~40 in)
  Pause zone             D <= PAUSE_ZONE_IN (the corner curves begin); a PAUSE sign
                         stops at PAUSE_STOP_IN for PAUSE_S, then goes straight
  Entering intersection  D <= CROSS_HALF_IN (front at the cross road's near edge)
  Turn zone              robot middle over the center line (D = -BODY/2)
  turn (left/right)      drive wheels over the center line (D = -AXLE_IN): IMU turn
  Exiting intersection   straight: robot middle past the far edge;
                         turn: turn finished, driving out
  Continue travel        straight: rear past the far edge; turn: EXIT_AFTER_TURN_IN driven
Inside the intersection the lane edges mislead (no grass beside the road), so the
robot holds the road direction on the IMU from Entering to Continue.
"""

from dataclasses import dataclass, field
import math

from motion import RateTurn, hold_turn, lane_turn

AXLE_IN = 13.25            # front bumper to drive-wheel axle (user, Dec 12: "13, a little over")
BODY_IN = 14.2             # front bumper to rear (36 cm body)
CROSS_HALF_IN = 6.3        # cross road 32 cm wide

PHASE_TEXT = {
    "idle": "Ready", "lane": "Lane following", "read": "Read the sign", "pause_zone": "Pause zone",
    "pausing": "Pausing", "entering": "Entering intersection", "turn_zone": "Turn zone",
    "turning": "Turning", "exiting": "Exiting intersection", "continue": "Continue travel",
    "end_ahead": "End mat ahead", "complete": "Course complete", "stopped": "Stopped",
    "wait_sign": "Reading sign", "curving": "Following the curve",
}
SIGN_WORDS = {"LEFT": "Left", "RIGHT": "Right", "STRAIGHT": "Straight", "PAUSE": "Pause"}
ACTION_WORDS = {"LEFT": "Turning left", "RIGHT": "Turning right", "STRAIGHT": "Going straight",
                "PAUSE": "Pausing"}
# Said with the sign: what the robot will do at this intersection.
PLAN_WORDS = {"LEFT": "will turn left", "RIGHT": "will turn right", "STRAIGHT": "will go straight",
              "PAUSE": "will pause"}


@dataclass
class Settings:
    lane_speed: int = 24          # forward command on open road
    slow_speed: int = 22          # forward command from "Read the sign" to "Continue travel"
    max_turn: int = 20            # steering limit while driving (raw; ~12 deg/s of turning at 20)
    lane_gain: float = 8.0        # degrees of aim per inch off center (10 on Dec 13 was quick
                                  # but steered near full lock at 0.5 in off). Dec 13 runs at 5: edge
                                  # start within 1 in after 1.5 ft but 0.5 in only after ~3 ft
                                  # (slow last inch); model: 10 reaches 0.5 in ~40% sooner
    lane_max_target: float = 25.0
    steer_step: int = 3           # steering command change per update, at most (0 -> 20 in ~0.3 s)
    lane_min_command: int = 7     # small corrections at least this (motor dead zone ~5)
    center_trim_in: float = -0.1  # the robot holds the road center this far LEFT of itself:
                                  # HIGHER = robot sits further RIGHT. (Dec 13 lab: robot sat
                                  # left -> 0.6. Dec 15 demo room: the morning check was placed
                                  # ~0.5 in off; its video, read with the Dec 14 calibration,
                                  # shows the robot 0.7 in right of the Dec 14 runs -> -0.1.)
    read_in: float = 40.0
    cross_first_in: float = 24.0  # a cross road is first locked this far out or more (real ones are
                                  # seen from 40-48 in; Dec 13 false locks came from 12-16 in)
    cross_first_dashes: int = 2   # ... and only from readings with 2+ dashes in a row
    turn_zone_in: float = -4.0    # "Turn zone": bumper this far past the cross road's center line
                                  # (Dec 13: -7 sounded late, 0 early)
    turn_at_in: float = -14.0     # start a left/right turn with the bumper this far past the center
                                  # line. Geometry says -13.25 (drive wheels over it), but Dec 13
                                  # turns ended ~3 in past the outgoing road's center (1 in was
                                  # vision lag, since fixed): the robot rolls on and pivots ahead
                                  # of the axle. With the 1 s stop (Dec 13 full runs) all five
                                  # turns ended early, 1.7 in on average: -11 -> -12.5. Dec 15 demo
                                  # room: 15 turns ended 1.3 in early on average (latest run 2.5)
                                  # -> -14.0 (the axle still pivots inside the intersection)
    turn_pause_s: float = 0.5     # stop this long at the turn point, then turn (Dec 15: 1.0 felt long)
    curve_radius_in: float = 12.0 # corners (and --smooth-turns): drive a quarter circle this
                                  # big around the corner, ending on the new road's center line
    curve_feedforward: int = 28   # steering for that arc's ~22 deg/s at slow speed (Dec 12:
                                  # ~0.85 deg/s per command unit above the dead zone of 5)
    curve_max_turn: int = 45
    corner_one_side: float = 0.8  # no sign + dashes on one side this often = a corner, not an
                                  # intersection (Dec 13: corner 53/53 left, 7/53 right; real
                                  # intersections both sides or a sign)
    smooth_turns: bool = False    # signed LEFT/RIGHT as an arc too (no stop at the turn point)
    cross_hold_in: float = 20.0   # cross road this close: stop reading the lane, hold the heading
                                  # (its edges break the road edges: lane jumps ~1 in, full-lock
                                  # steering on the approach)
    cross_close_dashes: int = 4   # closer than that (robot started near it): 4+ dashes
    pause_zone_in: float = 16.0
    pause_stop_in: float = 11.0
    pause_s: float = 4.0
    sign_wait_s: float = 3.0      # no sign yet at the pause line: wait this long, then straight
    exit_after_turn_in: float = 8.0
    continue_margin_in: float = 2.0
    mat_hold_in: float = 20.0     # mat this close: stop reading the lane, hold the heading
    mat_stop_in: float = 18.0     # drive this far past the mat's near edge (robot 14 in long)
    after_intersection_in: float = 24.0   # one-intersection mode: drive on, then stop
    lane_lost_s: float = 2.5      # no good lane reading this long: stop
    stale_s: float = 1.0          # perception older than this: stop
    max_off_road_deg: float = 50.0
    speed_table: dict = field(default_factory=lambda: {22: 4.6})   # in/s, Dec 12 lab


# ------------------------------------------------------------------ odometry

class Odometer:
    """Distance driven forward (inches), from the applied speed command.

    Speed per command comes from measurements (cross-road and mat edges approaching
    at a known rate), starting from the table; commands not measured yet scale the
    nearest known one.
    """

    def __init__(self, table):
        self.speeds = dict(table)
        self.distance = 0.0

    def speed(self, command):
        if command <= 0:
            return 0.0
        if command in self.speeds:
            return self.speeds[command]
        nearest = min(self.speeds, key=lambda c: abs(c - command))
        return self.speeds[nearest] * command / nearest

    def advance(self, command, dt):
        self.distance += self.speed(command) * dt

    def learn(self, command, rate):
        if command > 0 and 1.5 < rate < 20.0:
            old = self.speeds.get(command)
            self.speeds[command] = rate if old is None else 0.7 * old + 0.3 * rate


class EdgeTracker:
    """A fixed ground line ahead (cross-road center line, mat edge) as distance ahead.

    Position = anchor - odometer distance. Locks after `confirm` readings that agree
    with the motion; then a reading more than `gate` in off the prediction is ignored
    (a stray dash, a far second intersection). Readings while driving at one steady
    command also measure that command's speed.
    """

    def __init__(self, confirm=3, gate=3.0, min_x=None, max_x=None, nearer_ok=False):
        self.confirm, self.gate, self.min_x, self.max_x = confirm, gate, min_x, max_x
        self.nearer_ok = nearer_ok   # follow agreeing readings that put the line nearer, however far off
        self.reset()

    def reset(self):
        self.anchor = None
        self.candidates = []
        self.rejects = []
        self.samples = []       # (time, reading + odometer) for the speed estimate

    @property
    def locked(self):
        return self.anchor is not None

    def distance(self, odometer):
        return None if self.anchor is None else self.anchor - odometer.distance

    def observe(self, x, odometer, t, command, at_distance=None):
        """x: reading taken when the odometer read at_distance (default: now)."""
        if x is None:
            return
        if self.min_x is not None and x < self.min_x and not self.locked:
            return
        if self.max_x is not None and x > self.max_x:
            return
        # Constant for a fixed line if odometry is right. Dec 13: with the odometer at
        # arrival (~0.2 s after the photo) the line was tracked ~1 in too far ahead.
        value = x + (odometer.distance if at_distance is None else at_distance)
        if not self.locked:
            self.candidates = [c for c in self.candidates if t - c[0] <= 1.5] + [(t, value)]
            values = sorted(v for _, v in self.candidates)
            if len(values) >= self.confirm:
                mid = values[len(values) // 2]
                agree = [v for v in values if abs(v - mid) <= 2.0]
                if len(agree) >= self.confirm:
                    self.anchor = sum(agree) / len(agree)
                    self.candidates = []
            return
        error = value - self.anchor
        if abs(error) > self.gate:
            self.rejects = [r for r in self.rejects if t - r[0] <= 1.0] + [(t, value)]
            # Five agreeing readings a little off: the odometry drifted, follow them. Far
            # off (> 10 in) is another line (the next intersection), never this one.
            if (len(self.rejects) >= 5 and (abs(error) < 10.0 or (self.nearer_ok and error < 0))
                    and max(v for _, v in self.rejects) - min(v for _, v in self.rejects) < 2.0):
                self.anchor = sum(v for _, v in self.rejects) / len(self.rejects)   # odometry was off
                self.rejects = []
            return
        self.rejects = []
        self.anchor += 0.4 * error
        # Speed: readings x at times t while the command stayed the same.
        self.samples = [s for s in self.samples if s[2] == command and t - s[0] <= 2.0] + [(t, x, command)]
        if command > 0 and len(self.samples) >= 6 and self.samples[-1][0] - self.samples[0][0] >= 1.0:
            ts = [s[0] for s in self.samples]
            xs = [s[1] for s in self.samples]
            mt, mx = sum(ts) / len(ts), sum(xs) / len(xs)
            var = sum((a - mt) ** 2 for a in ts)
            if var > 0:
                slope = sum((a - mt) * (b - mx) for a, b in zip(ts, xs)) / var
                odometer.learn(command, -slope)
            self.samples = self.samples[-3:]


# ------------------------------------------------------------------ lane

def fuse_lane(usb, front, max_disagree_in=2.0):
    """One lane reading from the two cameras: the top camera first (closest, never fooled
    by far geometry); the front camera alone only when the top camera has nothing;
    averaged when they agree."""
    if usb and front:
        if abs(usb["center_in"] - front["center_in"]) <= max_disagree_in:
            return {"center_in": (usb["center_in"] + front["center_in"]) / 2,
                    "heading_deg": (usb["heading_deg"] + front["heading_deg"]) / 2, "source": "both"}
        return dict(usb, source="usb")
    if usb:
        return dict(usb, source="usb")
    if front:
        return dict(front, source="front")
    return None


class Lane:
    """Road direction in IMU terms, and where the lane center is.

    Each camera's reading is checked against what the IMU and odometer predict before
    it is used. Dec 13 push tests: rotated 25+ deg the cameras see one edge only, and
    it was sometimes taken for the wrong side (center off by a road width) or was the
    edge of the floor; those readings made the steering flip from full left to full
    right. Accepted: both edges (their width already checked), or one edge whose
    center (read as the left, or as the right edge) is within GATE_IN of the
    prediction. The road direction must agree within GATE_DEG. Rejected one-edge
    readings that agree with each other REANCHOR times in a row are accepted (the
    robot was shoved sideways). Between readings, and to cover the ~0.1 s vision
    delay, the center is dead-reckoned: the robot pivots on its drive axle AXLE_IN
    behind the bumper, where the offset is measured.
    """

    GATE_DEG = 12.0
    GATE_IN = 3.0
    REANCHOR = 4

    def __init__(self, width_in=12.0, trim_in=0.0):
        self.width = width_in
        self.trim = trim_in      # subtracted from every reading (camera zero vs robot middle)
        self.road_dir = None     # IMU heading that points along the road
        self.center_in = None    # last accepted reading: road center left of the bumper
        self.axle_in = None      # road center left of the drive axle (dead-reckoned)
        self.distance = None
        self.seen_t = None
        self.pending = []        # recent rejected one-edge centers

    def heading_rel(self, heading):
        if self.road_dir is None or heading is None:
            return None
        return (heading - self.road_dir + 180) % 360 - 180

    def reset_center(self):
        """Forget where the center was (after a turn: a new road)."""
        self.center_in = self.axle_in = None
        self.pending = []

    def advance(self, distance, heading):
        """Dead reckoning: driving forward at heading_rel moves the robot sideways."""
        rel = self.heading_rel(heading)
        if self.distance is not None and self.axle_in is not None and rel is not None:
            self.axle_in += (distance - self.distance) * math.sin(math.radians(rel))
        self.distance = distance

    def predict(self, heading):
        """Road center left of the bumper now, or None."""
        rel = self.heading_rel(heading)
        if self.axle_in is None or rel is None:
            return None
        return self.axle_in + AXLE_IN * math.sin(math.radians(rel))

    def observe(self, usb, front, heading, t):
        """Readings from both cameras taken at time t, with the heading at that time."""
        if heading is None or (usb is None and front is None):
            return
        if self.road_dir is None:                    # the first reading: nothing to check against
            first = fuse_lane(usb, front)
            self.road_dir = heading - first["heading_deg"]
            self._accept(first["center_in"] - self.trim, heading, t)
            return
        accepted, candidates = [], []
        pred = self.predict(heading)
        for reading in (usb, front):
            if reading is None:
                continue
            road_dir = heading - reading["heading_deg"]   # road_view: + = road turns off left
            if abs((road_dir - self.road_dir + 180) % 360 - 180) > self.GATE_DEG:
                continue                                  # not this road's direction
            c = reading["center_in"] - self.trim
            if pred is None or reading.get("edges") == "both":
                accepted.append((c, road_dir))
                continue
            best = min((c, c + self.width, c - self.width), key=lambda v: abs(v - pred))
            (accepted if abs(best - pred) <= self.GATE_IN else candidates).append((best, road_dir))
        if not accepted and candidates:
            self.pending = (self.pending + [candidates[0]])[-self.REANCHOR:]
            values = [c for c, _ in self.pending]
            if len(values) == self.REANCHOR and max(values) - min(values) <= 2.0:
                accepted = [self.pending[-1]]
        if not accepted:
            return
        self.pending = []
        if len(accepted) == 2 and abs(accepted[0][0] - accepted[1][0]) <= 2.0:
            center = (accepted[0][0] + accepted[1][0]) / 2
            road_dir = (accepted[0][1] + accepted[1][1]) / 2
        else:
            center, road_dir = accepted[0]                # the top camera first
        self.road_dir += 0.3 * ((road_dir - self.road_dir + 180) % 360 - 180)
        self._accept(center, heading, t)

    def _accept(self, center, heading, t):
        self.center_in = center
        self.axle_in = center - AXLE_IN * math.sin(math.radians(self.heading_rel(heading)))
        self.seen_t = t


# ------------------------------------------------------------------ the controller

class Course:
    """modes: "lane" (Station 3: lane + end mat), "one" (Station 4: one intersection),
    "full" (Station 5: until the end mat)."""

    def __init__(self, mode="full", settings=None):
        self.mode = mode
        self.s = settings or Settings()
        self.odo = Odometer(self.s.speed_table)
        self.state = "idle"
        self.phase = "idle"
        self.say = []
        self.message = ""
        self.lane = Lane(trim_in=self.s.center_trim_in)
        # First lock only from cross_first_in: real cross roads are first seen 40-48 in
        # out; stray readings near the cameras' seam (~12 in) must not start one.
        self.cross = EdgeTracker(confirm=3, gate=3.0, min_x=10.0)
        self.mat = EdgeTracker(confirm=3, gate=4.0, min_x=5.0, nearer_ok=True)   # nearer: stop sooner, never later
        self.mat_seen = 0
        self.headings = []         # (time, heading), recent
        self.distances = []        # (time, odometer distance), recent
        self.last_t = None
        self.last_frame = None
        self.perception_t = None
        self.command = (0, 0)
        self.turn = None
        self.curve = None
        self.until = None
        self.action = None
        self.sign_label = None
        self.sign_label_t = None
        self.sign_announced = False
        self.inter = None          # per-intersection progress
        self.done_at = None        # odometer distance for a delayed stop
        self.correcting = None     # lane recovery announcements
        self.centered_since = None
        self.log = []
        self.branches = None
        self.start_t = None

    # ---------------------------------------------------------- helpers
    def _say(self, phrase):
        self.say.append(phrase)

    def _phase(self, phase, phrase=True):
        if phase != self.phase:
            self.phase = phase
            self.log.append((self.last_t, phase, self.D))
            if phrase:
                self._say(phrase if isinstance(phrase, str) else PHASE_TEXT[phase])

    @property
    def D(self):
        return self.cross.distance(self.odo)

    def start(self, t, heading):
        self.state, self.last_t = "driving", t
        self.start_t = self.perception_t = t
        self.lane = Lane(trim_in=self.s.center_trim_in)
        self.cross.reset()
        self.mat.reset()
        self.inter = None
        self.action = None
        self.phase = None
        self._phase("lane", "Lane following" if self.mode == "lane" else "Starting")

    def stop(self, reason="Stopped"):
        if self.state not in ("idle", "stopped", "complete"):
            self.state = "stopped"
            self.message = reason
            self.phase = "stopped"
            self._say(reason)
        self.command = (0, 0)
        self.turn = None
        self.curve = None

    # ---------------------------------------------------------- perception
    def _heading_at(self, t):
        """IMU heading when a frame was taken (vision results arrive ~0.1 s later; a
        pushed robot turns 60 deg/s, so the heading on arrival can be 6+ deg off)."""
        before = [h for ht, h in self.headings if ht <= t]
        if before:
            return before[-1]
        return self.headings[0][1] if self.headings else None

    def _could_start(self, cross):
        """Can this reading help lock a NEW cross road? Dec 13: lone yellow blobs 12-16 in
        out (the cameras' seam, a mark on the mat) locked false intersections; real ones
        show 2+ dashes from 40-48 in, and 6-8 dashes when the robot starts close."""
        if cross["dashes"] >= self.s.cross_close_dashes:
            return True
        return cross["dashes"] >= self.s.cross_first_dashes and cross["x_in"] >= self.s.cross_first_in

    def _distance_at(self, t):
        """Odometer distance when a frame was taken."""
        before = [d for dt, d in self.distances if dt <= t]
        if before:
            return before[-1]
        return self.distances[0][1] if self.distances else self.odo.distance

    def _perceive(self, road, heading, t, command):
        if not road or road.get("frame_id") == self.last_frame or "error" in road:
            return
        self.last_frame = road["frame_id"]
        self.perception_t = t
        rt = road.get("timestamp", t)
        if not self._lane_suspended():
            self.lane.observe(road.get("lane_usb"), road.get("lane_front"), self._heading_at(rt), rt)
        cross = road.get("cross")
        if cross and not self.cross.locked and not self._could_start(cross):
            cross = None
        self.cross.observe(cross["x_in"] if cross else None, self.odo, rt, command, self._distance_at(rt))
        if cross and self.cross.locked:
            self.branches = (cross["left"], cross["right"])
            if self.inter is not None and cross["dashes"] >= 2:
                sides = self.inter.setdefault("sides", [0, 0, 0])   # readings, left, right
                sides[0] += 1
                sides[1] += bool(cross["left"])
                sides[2] += bool(cross["right"])
        mat = road.get("mat")
        if mat:
            self.mat_seen += 1
            if mat["near_in"] >= 5.0:
                self.mat.observe(mat["near_in"], self.odo, rt, command, self._distance_at(rt))
            elif not self.mat.locked and self.mat_seen >= 3:
                self.mat.anchor = self.odo.distance        # already at the edge
        else:
            self.mat_seen = 0

    def _lane_suspended(self):
        if self.inter and self.inter.get("entered") and not self.inter.get("continued"):
            return True
        D = self.D
        if D is not None and D <= self.s.cross_hold_in and not (self.inter and self.inter.get("turned_at") is not None):
            return True
        # The mat enters the top camera's view at ~16 in and its edge spoils the lane
        # readings (Dec 13: jumps of ~1 in, full-lock steering). Drive the last part
        # straight on the IMU.
        E = self.mat.distance(self.odo)
        return E is not None and E < self.s.mat_hold_in

    # ---------------------------------------------------------- sign
    def _sign(self, label, t):
        if label:
            self.sign_label, self.sign_label_t = label, t

    def _recent_sign(self, t):
        if self.sign_label and t - self.sign_label_t <= 3.0:
            return self.sign_label
        return None

    # ---------------------------------------------------------- main update
    def update(self, t, heading, applied, road=None, sign_label=None):
        """One control step. applied = (speed, turn) sent since the previous update."""
        if self.last_t is not None:
            self.odo.advance(applied[0], max(0.0, t - self.last_t))
        self.last_t = t
        if heading is not None:
            self.headings = (self.headings + [(t, heading)])[-40:]
        self.distances = (self.distances + [(t, self.odo.distance)])[-40:]
        self.lane.advance(self.odo.distance, heading)
        self._perceive(road, heading, t, applied[0])
        self._sign(sign_label, t)
        if self.state in ("idle", "stopped", "complete"):
            self.command = (0, 0)
            return self.command
        if heading is None:
            self.stop("No heading. Stopping.")
            return self.command
        if self.perception_t is not None and t - self.perception_t > self.s.stale_s and self.state == "driving":
            self.stop("Camera lost. Stopping.")
            return self.command

        if self.state == "curving":
            return self._curve_step(t, heading)
        if self.state == "turning":
            if self.turn is None:                        # stopped at the turn point first
                if t < self.until:
                    self.command = (0, 0)
                    return self.command
                self.turn = RateTurn(self.turn_target, t)
            raw, done, _ = self.turn.update(heading, t)
            if done:
                self.lane.road_dir = self.turn.target
                self.lane.reset_center()
                self.turn = None
                self.state = "driving"
                self.inter["turned_at"] = self.odo.distance
                self._say("Turn complete")
                self._phase("exiting")
                self.command = (0, 0)
            else:
                self.command = (0, raw)
            return self.command
        if self.state == "pausing":
            if t >= self.until:
                self.state = "driving"
                self._say("Continuing straight")
                self.action = "STRAIGHT_AFTER_PAUSE"
            self.command = (0, 0)
            return self.command
        if self.state == "wait_sign":
            label = self._recent_sign(t)
            if label or t >= self.until:
                self.state = "driving"
                if label:
                    self.sign_announced = True
                    self._say(f"{SIGN_WORDS[label]} sign, {PLAN_WORDS[label]}")
                self._take_action(label or "STRAIGHT", t, read=bool(label))
            self.command = (0, 0)
            return self.command

        # ----- driving
        if self.lane.road_dir is None:                 # not seen the road yet: wait for it
            if t - self.start_t > 3.0:
                self.stop("No lane found. Stopping.")
            self.command = (0, 0)
            return self.command
        speed = self._intersection(t, heading)
        if self.state != "driving":
            return self.command
        if self._end_mat(t):
            return self.command
        if self.done_at is not None and self.odo.distance >= self.done_at:
            self.state = "complete"
            self._phase("complete", "Run complete")
            self.command = (0, 0)
            return self.command
        turn = self._steer(t, heading)
        if self.state == "driving":
            # Steering changes at most steer_step per update (25/s): no full-lock jerks
            # from one reading to the next.
            previous = self.command[1] if self.command[0] else 0
            turn = max(previous - self.s.steer_step, min(previous + self.s.steer_step, turn))
        self.command = (speed, turn)
        return self.command

    def _steer(self, t, heading):
        rel = self.lane.heading_rel(heading)
        if rel is None:
            return 0
        if abs(rel) > self.s.max_off_road_deg and not self._lane_suspended():
            self.stop("Off course. Stopping.")
            return 0
        if self._lane_suspended():
            return hold_turn(rel, self.s.max_turn)      # hold the road direction
        if self.lane.seen_t is not None and t - self.lane.seen_t > self.s.lane_lost_s:
            self.stop("Lane lost. Stopping.")
            return 0
        # Where the center is NOW: the last good reading, carried forward by heading
        # and distance (covers the vision delay and readings rejected after a push).
        center = self.lane.predict(heading)
        if center is None:
            return hold_turn(rel, self.s.max_turn)
        turn, _ = lane_turn(center, rel, self.s.max_turn, self.s.lane_gain, self.s.lane_max_target,
                            self.s.lane_min_command)
        self._recovery_words(t)
        return turn

    def _recovery_words(self, t):
        """Lane mode: say when recovering and when centered again (Station 3 audio)."""
        if self.mode != "lane" or self.inter:
            return
        c = self.lane.center_in
        if abs(c) > 2.0:
            side = "left" if c > 0 else "right"
            if self.correcting != side:
                self.correcting = side
                self.centered_since = None
                self._say(f"Correcting {side}")
        elif abs(c) < 0.75 and self.correcting:
            if self.centered_since is None:
                self.centered_since = t
            elif t - self.centered_since > 1.0:
                self.correcting = None
                self._say("Centered")

    # ---------------------------------------------------------- intersection
    def _intersection(self, t, heading):
        s = self.s
        D = self.D
        if self.inter is None:
            if self.mode == "one" and self.done_at is not None:
                return s.lane_speed                    # one intersection done: just drive on
            if self.mode != "one" and self.mat.distance(self.odo) is not None:
                # Driving onto the end mat: nothing past it is an intersection. Dec 15 demo:
                # the mat's far edge was read as a cross road 27 in ahead while on the mat,
                # and the robot stopped 3 s to "read the sign" before completing.
                return s.lane_speed
            if D is None or D > s.read_in:
                if self.phase not in ("lane", "end_ahead"):
                    self._phase("lane", False)
                return s.lane_speed
            self.inter = {"road_dir": self.lane.road_dir}
            self.sign_announced = False
            self.action = None
            if self.mode != "lane":
                self._phase("read")
        inter = self.inter
        silent = self.mode == "lane"
        label = self._recent_sign(t)
        if self.mode != "lane" and label and not self.sign_announced and not inter.get("entered"):
            self.sign_announced = True
            self.action = label
            inter["corner"] = False                      # a sign after all: an intersection
            self._say(f"{SIGN_WORDS[label]} sign, {PLAN_WORDS[label]}")
        action = "STRAIGHT" if self.mode == "lane" else self.action

        if inter.get("turned_at") is not None:          # left/right: driving out
            driven = self.odo.distance - inter["turned_at"]
            if driven >= s.exit_after_turn_in:
                return self._finish_intersection()
            return s.slow_speed

        if D is None:
            return s.slow_speed
        if (not silent and self.action is None and not inter.get("corner_checked")
                and D <= s.pause_zone_in):
            inter["corner_checked"] = True
            side = self._corner_side(inter)
            if side:                                     # a corner: one way to go, no sign
                inter["corner"] = True
                self.action = "CURVE_" + side.upper()
                self._say(f"Curve ahead, turning {side}")
        corner = inter.get("corner")
        quiet = silent or corner                         # no intersection phases for a corner
        if D <= s.pause_zone_in and not inter.get("pause_zone"):
            inter["pause_zone"] = True
            if not quiet:
                self._phase("pause_zone")
        if not inter.get("decided") and D <= s.pause_stop_in:
            inter["decided"] = True
            if silent:                                   # lane mode: just drive through
                action = None
                inter["silent"] = True
        if (not inter.get("decided_action") and inter.get("decided") and not inter.get("silent")
                and not corner):
            inter["decided_action"] = True
            if action is None:                           # nothing read yet: stop and look
                self.state, self.until = "wait_sign", t + s.sign_wait_s
                self.command = (0, 0)
                self._phase("wait_sign")
                return 0
            self._take_action(action, t, read=True)
            if self.state != "driving":
                return 0
        if D <= CROSS_HALF_IN and not inter.get("entered"):
            inter["entered"] = True
            if self.lane.road_dir is not None:
                inter["road_dir"] = self.lane.road_dir
            if not quiet:
                self._phase("entering")
        arc = corner or (s.smooth_turns and self.action in ("LEFT", "RIGHT") and not silent)
        if arc and inter.get("turned_at") is None and D <= s.curve_radius_in - AXLE_IN:
            # Quarter circle: starts with the drive axle curve_radius_in before the new
            # road's center line (the cross line), ends on it.
            right = self.action in ("RIGHT", "CURVE_RIGHT")
            road_dir = inter.get("road_dir", self.lane.road_dir)
            self.curve = {"start": road_dir, "sign": 1.0 if right else -1.0, "s0": self.odo.distance}
            self.state = "curving"
            self._phase("curving", True if corner else ACTION_WORDS[self.action])
            return self._curve_step(t, self._last_heading())
        if D <= self.s.turn_zone_in and not inter.get("turn_zone"):
            inter["turn_zone"] = True
            if not quiet:
                self._phase("turn_zone")
        if self.action in ("LEFT", "RIGHT") and not silent and not arc and D <= self.s.turn_at_in:
            # Final Requirements 7.4: "pause at the TURN location inside the intersection".
            # Stopping fully also makes the pivot start the same way every time.
            self.turn_target = inter["road_dir"] + (90.0 if self.action == "RIGHT" else -90.0)
            self.turn, self.until = None, t + self.s.turn_pause_s
            self.state = "turning"
            self.command = (0, 0)
            self._phase("turning", ACTION_WORDS[self.action])
            return 0
        if self.action in ("LEFT", "RIGHT") and not silent and not arc:
            return s.slow_speed          # the pivot comes first; "Exiting" is said after it
        if D <= -(BODY_IN / 2 + CROSS_HALF_IN) and not inter.get("exiting"):
            inter["exiting"] = True
            if not quiet:
                self._phase("exiting")
        if D <= -(BODY_IN + CROSS_HALF_IN + s.continue_margin_in):
            return self._finish_intersection()
        return s.slow_speed

    def _take_action(self, action, t, read):
        self.action = action
        if action == "PAUSE":
            self.state, self.until = "pausing", t + self.s.pause_s
            self.command = (0, 0)
            self._phase("pausing", "Pausing")
        elif action == "STRAIGHT":
            self._say("Going straight" if read else "No sign. Going straight")
        # LEFT / RIGHT: already said with the sign; "Turning ..." when the turn starts.

    def _corner_side(self, inter):
        """"left"/"right" if the cross dashes were (almost) only on that side, else None."""
        n, left, right = inter.get("sides", (0, 0, 0))
        if n < 5:
            return None
        if left >= self.s.corner_one_side * n and right <= (1 - self.s.corner_one_side) * n:
            return "left"
        if right >= self.s.corner_one_side * n and left <= (1 - self.s.corner_one_side) * n:
            return "right"
        return None

    def _last_heading(self):
        return self.headings[-1][1] if self.headings else None

    def _curve_step(self, t, heading):
        """Quarter-circle arc at slow speed: the heading follows the distance driven
        (90 deg over a quarter of the circle); feedforward steering + heading hold."""
        c, s = self.curve, self.s
        if heading is None:
            self.stop("No heading. Stopping.")
            return self.command
        arc_len = math.pi / 2 * s.curve_radius_in
        driven = self.odo.distance - c["s0"]
        target = c["start"] + c["sign"] * 90.0 * min(1.0, driven / arc_len)
        final = c["start"] + c["sign"] * 90.0
        error_final = (heading - final + 180) % 360 - 180
        if (driven >= arc_len and abs(error_final) < 6.0) or driven >= arc_len + 12.0:
            self.lane.road_dir = final
            self.lane.reset_center()
            self.curve = None
            self.state = "driving"
            self.inter["turned_at"] = self.odo.distance
            if not self.inter.get("corner"):
                self._say("Turn complete")
                self._phase("exiting")
            self.command = (s.slow_speed, 0)
            return self.command
        error = (heading - target + 180) % 360 - 180
        feedforward = -c["sign"] * s.curve_feedforward if driven < arc_len else 0   # right = negative raw
        turn = feedforward + hold_turn(error, s.curve_max_turn)
        turn = int(max(-s.curve_max_turn, min(s.curve_max_turn, turn)))
        self.command = (s.slow_speed, turn)
        return self.command

    def _finish_intersection(self):
        self.inter["continued"] = True
        self.lane.seen_t = self.last_t      # lane readings resume now: restart the lost timer
        if self.mode != "lane" and not self.inter.get("corner"):
            self._phase("continue")
        self.inter = None
        self.cross.reset()
        self.sign_label = None
        if self.mode == "one" and self.done_at is None:
            self.done_at = self.odo.distance + self.s.after_intersection_in
        return self.s.lane_speed

    # ---------------------------------------------------------- end mat
    def _end_mat(self, t):
        E = self.mat.distance(self.odo)
        if E is None or self.mode == "one":
            return False
        if self.phase != "end_ahead" and self.phase != "complete":
            # said once: right after a turn "Continue travel" comes in between
            self._phase("end_ahead", not getattr(self, "mat_announced", False))
            self.mat_announced = True
        if E <= -self.s.mat_stop_in:
            self.state = "complete"
            self.command = (0, 0)
            self._phase("complete")
            return True
        return False


def describe(course):
    """One status line for the display and the log."""
    D = course.D
    parts = [PHASE_TEXT.get(course.phase, course.phase or "")]
    if course.action:
        parts.append(f"action {course.action.split('_')[0].lower()}")
    if D is not None:
        parts.append(f"cross {D:+.1f} in")
    E = course.mat.distance(course.odo)
    if E is not None:
        parts.append(f"mat {E:+.1f} in")
    if course.lane.center_in is not None:
        parts.append(f"lane {course.lane.center_in:+.1f} in")
    return "  ".join(parts)


def finite(x):
    return x is not None and math.isfinite(x)
