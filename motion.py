"""Motion helpers shared by the recorder and the final course program (no hardware).

Conventions (as in quiz3_autonomous.py): headings in degrees, + = right (IMU).
The Sabertooth turn command is reversed: a right turn is a NEGATIVE raw command.
"""

import math

# Heading hold while creeping, with quiz3_autonomous.py's conventions: physical turn =
# gain * (held - heading), lifted past the ~4-unit motor dead zone, sent negated
# (Sabertooth turn is reversed). Without it the robot drifted ~4 deg left in 11 s.
HOLD_GAIN, HOLD_DEADZONE = 3.0, 4.0
# IMU 90-degree turn in place (L2 / R2), controlled by ROTATION SPEED, not power.
# Dec 12 turn_test: power 45 spun ~55 deg/s, but 32 crawled at 5-15 deg/s and stuck
# (the mats need ~27+ just to keep turning), so a fixed power curve was jerky. Instead:
# wanted speed = TURN_RATE_GAIN x degrees to go, between TURN_RATE_MIN and
# TURN_RATE_MAX (deg/s); power starts at TURN_POWER_START and is nudged each update
# by TURN_POWER_GAIN x (wanted - measured speed), within TURN_POWER_MIN..MAX.
# Done within TURN_DONE_DEG; a small overshoot (<= TURN_OVERSHOOT_OK_DEG) also ends it.
TURN_RATE_MAX, TURN_RATE_MIN, TURN_RATE_GAIN = 45.0, 15.0, 2.2
TURN_POWER_START, TURN_POWER_MIN, TURN_POWER_MAX, TURN_POWER_GAIN = 38.0, 26.0, 60.0, 0.12
TURN_DONE_DEG, TURN_OVERSHOOT_OK_DEG, TURN_TIMEOUT_S = 2.0, 6.0, 12.0
TURN_RATE_WINDOW_S = 0.15


class RateTurn:
    """In-place turn to a heading target by rotation speed (headings in degrees, + = right)."""

    def __init__(self, target, now):
        self.target, self.start = target, now
        self.power = TURN_POWER_START
        self.history = []          # (time, heading)
        self.sign = None

    def to_go(self, heading):
        return (self.target - heading + 180) % 360 - 180

    def update(self, heading, now):
        """(raw Sabertooth turn, done, to_go). Sabertooth turn is reversed: right = negative."""
        to_go = self.to_go(heading)
        if self.sign is None:
            self.sign = 1 if to_go > 0 else -1
        overshot = to_go * self.sign < 0 and abs(to_go) <= TURN_OVERSHOOT_OK_DEG
        if abs(to_go) <= TURN_DONE_DEG or overshot or now - self.start > TURN_TIMEOUT_S:
            return 0, True, to_go
        self.history = [(t, h) for t, h in self.history if now - t <= TURN_RATE_WINDOW_S] + [(now, heading)]
        wanted = max(TURN_RATE_MIN, min(TURN_RATE_MAX, TURN_RATE_GAIN * abs(to_go)))
        if len(self.history) >= 2 and self.history[-1][0] - self.history[0][0] > 0.03:
            (t0, h0), (t1, h1) = self.history[0], self.history[-1]
            turned = ((h1 - h0 + 180) % 360 - 180) * (1 if to_go > 0 else -1)   # toward the target
            rate = turned / (t1 - t0)
            self.power = max(TURN_POWER_MIN, min(TURN_POWER_MAX,
                                                 self.power + TURN_POWER_GAIN * (wanted - rate)))
        return -round(math.copysign(self.power, to_go)), False, to_go


def hold_turn(error_deg, max_turn):
    """Raw Sabertooth turn that steers back toward the held heading.

    error_deg = heading - held heading (IMU: right positive). Turned left (negative
    error) asks for a physical right turn, which is a negative raw command.
    """
    physical = max(-max_turn, min(max_turn, HOLD_GAIN * -error_deg))
    if abs(physical) < 0.5:
        return 0
    span = max_turn - HOLD_DEADZONE
    physical = math.copysign(HOLD_DEADZONE + abs(physical) * span / max_turn, physical)
    return -round(physical)


# ------------------------------------------------------------------ lane steering

CENTER_DEADBAND_IN = 0.25
MIN_COMMAND_FROM_DEG = 2.0    # heading error that gets at least min_command

def lane_turn(center_in, heading_rel_deg, max_turn, gain_deg_per_in=2.5, max_target_deg=15.0, min_command=0):
    """Raw Sabertooth turn that steers toward the lane center.

    center_in: road center, inches LEFT of the robot at the bumper (road_view).
    heading_rel_deg: robot heading relative to the road (+ = pointing right of it).
    The robot aims for a heading of -gain x center_in (toward the center, at most
    max_target_deg), and hold_turn steers to that heading. Measured at the bumper,
    13 in ahead of the turning point, so the offset already includes where the
    robot is heading (a built-in look-ahead).
    min_command: a correction of 1+ deg is sent at least this strong (Dec 13 lane runs:
    the last inch was corrected with raw 5, inside the motors' dead zone, so slowly).
    """
    # Within CENTER_DEADBAND_IN of center: just run parallel to the road. Dec 13: reading
    # noise of +/-0.1 in (x gain 10) flipped the aim +/-1 deg and, with min_command,
    # the steering between -7 and +7 every frame (jerky on straight road).
    if abs(center_in) < CENTER_DEADBAND_IN:
        center_in = 0.0
    target = max(-max_target_deg, min(max_target_deg, -gain_deg_per_in * center_in))
    error = heading_rel_deg - target
    turn = hold_turn(error, max_turn)
    if turn and abs(error) >= MIN_COMMAND_FROM_DEG and abs(turn) < min_command:
        turn = int(math.copysign(min_command, turn))
    return turn, target
