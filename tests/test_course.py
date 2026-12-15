"""Course controller decisions on synthetic perception (no cameras, no motors)."""

import unittest

import math

from course import AXLE_IN, Course, Lane, Settings


class Robot:
    """Straight-line kinematics: forward speed per command, in-place turns at 45 deg/s."""

    def __init__(self, cross_at=46.0, mat_at=None, sides=(True, True)):
        self.x = 0.0                 # bumper distance driven
        self.heading = 0.0
        self.cross_at, self.mat_at = cross_at, mat_at
        self.sides = sides           # cross dashes seen (left, right); one side = a corner
        self.arcs = False            # steering while driving turns the robot: only while the
                                     # course drives an arc (the synthetic lane readings don't
                                     # follow the heading)

    def step(self, command, dt):
        speed, turn = command
        self.x += (4.6 * speed / 22 if speed > 0 else 0.0) * dt
        if speed == 0 and turn:
            self.heading += (-1 if turn > 0 else 1) * 45.0 * dt
        elif turn and self.arcs:     # steering while driving: ~0.85 deg/s per unit above 5
            self.heading += (-1 if turn > 0 else 1) * 0.85 * max(0, abs(turn) - 5) * dt

    def perception(self, frame_id, t):
        lane = {"center_in": 0.0, "heading_deg": 0.0, "edges": "both"}
        cross = None
        D = None if self.cross_at is None else self.cross_at - self.x
        if D is not None and 2.0 < D < 48.0:
            cross = {"x_in": D, "dashes": 3, "left": self.sides[0], "right": self.sides[1]}
        mat = None
        if self.mat_at is not None:
            E = self.mat_at - self.x
            if E < 32:
                mat = {"near_in": max(0.0, E) if E > 4.5 else 0.0, "depth_in": 30.0}
        return {"frame_id": frame_id, "timestamp": t, "lane_usb": lane, "lane_front": lane,
                "cross": cross, "mat": mat}


def run(mode, sign, robot, seconds=40.0, settings=None):
    course = Course(mode, settings)
    t, dt, frame, said, applied = 0.0, 0.04, 0, [], (0, 0)
    course.start(t, robot.heading)
    while t < seconds and course.state not in ("complete", "stopped"):
        if round(t / dt) % 3 == 0:
            frame += 1
        command = course.update(t, robot.heading, applied, robot.perception(frame, t), sign)
        said += [(round(t, 1), p, course.D) for p in course.say]
        course.say.clear()
        robot.arcs = course.state == "curving"
        robot.step(command, dt)
        applied = command
        t += dt
    return course, said


class CourseTest(unittest.TestCase):
    def test_right_turn_sequence_and_turn_point(self):
        robot = Robot()
        course, said = run("one", "RIGHT", robot)
        phrases = [p for _, p, _ in said]
        order = ["Read the sign", "Right sign, will turn right", "Pause zone", "Entering intersection",
                 "Turn zone", "Turning right", "Turn complete", "Exiting intersection", "Continue travel",
                 "Run complete"]
        self.assertEqual([p for p in phrases if p in order], order)
        turn_D = next(D for _, p, D in said if p == "Turning right")
        self.assertAlmostEqual(turn_D, Settings().turn_at_in, delta=0.6)
        self.assertAlmostEqual(robot.heading, 90.0, delta=3.0)
        self.assertEqual(course.state, "complete")

    def test_pause_stops_four_seconds_in_pause_zone(self):
        robot = Robot()
        course, said = run("one", "PAUSE", robot)
        times = {p: (t, D) for t, p, D in said}
        stop_t, stop_D = times["Pausing"]
        go_t, _ = times["Continuing straight"]
        self.assertAlmostEqual(go_t - stop_t, 4.0, delta=0.15)
        self.assertTrue(6.3 < stop_D < 16.0)       # stopped in the pause zone, before entering
        self.assertAlmostEqual(robot.heading, 0.0, delta=0.5)
        self.assertIn("Exiting intersection", times)

    def test_straight_never_stops(self):
        robot = Robot()
        speeds = []
        course = Course("one")
        t, frame, applied = 0.0, 0, (0, 0)
        course.start(0.0, 0.0)
        while t < 30 and course.state == "driving":
            frame += 1
            command = course.update(t, robot.heading, applied, robot.perception(frame, t), "STRAIGHT")
            if course.state == "driving" and course.D is not None and -20 < course.D < 40:
                speeds.append(command[0])
            course.say.clear()
            robot.step(command, 0.04)
            applied = command
            t += 0.04
        self.assertTrue(speeds and min(speeds) > 0)

    def test_no_sign_waits_then_goes_straight(self):
        robot = Robot()
        course, said = run("one", None, robot)
        phrases = [p for _, p, _ in said]
        self.assertIn("Reading sign", phrases)
        self.assertIn("No sign. Going straight", phrases)

    def test_corner_follows_the_curve(self):
        for sides, side, final in (((True, False), "left", -90.0), ((False, True), "right", 90.0)):
            robot = Robot(sides=sides)
            course, said = run("one", None, robot)
            phrases = [p for _, p, _ in said]
            self.assertIn(f"Curve ahead, turning {side}", phrases)
            self.assertIn("Following the curve", phrases)
            for p in ("Reading sign", "Pause zone", "Entering intersection", "Turn zone", "Turn complete"):
                self.assertNotIn(p, phrases)
            self.assertAlmostEqual(robot.heading, final, delta=6.0)
            self.assertEqual(course.state, "complete")

    def test_one_sided_with_a_sign_is_an_intersection(self):
        robot = Robot(sides=(True, False))
        course, said = run("one", "LEFT", robot)
        phrases = [p for _, p, _ in said]
        self.assertNotIn("Following the curve", phrases)
        self.assertIn("Turning left", phrases)
        self.assertAlmostEqual(robot.heading, -90.0, delta=3.0)

    def test_smooth_turns_arc_for_signed_turn(self):
        robot = Robot()
        course, said = run("one", "RIGHT", robot, settings=Settings(smooth_turns=True))
        phrases = [p for _, p, _ in said]
        self.assertIn("Turning right", phrases)
        self.assertIn("Turn complete", phrases)
        self.assertAlmostEqual(robot.heading, 90.0, delta=6.0)
        self.assertEqual(course.state, "complete")

    def test_no_intersection_once_the_end_mat_is_seen(self):
        # Dec 15 demo: a cross road read past the mat made the robot stop to read a sign
        robot = Robot(cross_at=62.0, mat_at=40.0)
        course, said = run("full", None, robot)
        phrases = [p for _, p, _ in said]
        self.assertNotIn("Read the sign", phrases)
        self.assertNotIn("Reading sign", phrases)
        self.assertIn("Course complete", phrases)
        self.assertEqual(course.state, "complete")

    def test_lane_mode_stops_on_mat(self):
        robot = Robot(cross_at=None, mat_at=40.0)
        course, said = run("lane", None, robot)
        self.assertEqual(course.state, "complete")
        self.assertIn("Course complete", [p for _, p, _ in said])
        self.assertGreater(robot.x - 40.0, 15.0)        # whole robot (14 in) on the mat

    def test_stale_perception_stops(self):
        course = Course("lane")
        course.start(0.0, 0.0)
        lane = {"center_in": 0.0, "heading_deg": 0.0}
        course.update(0.1, 0.0, (0, 0), {"frame_id": 1, "timestamp": 0.1, "lane_usb": lane})
        course.update(0.2, 0.0, (24, 0), None)
        course.update(1.5, 0.0, (24, 0), None)
        self.assertEqual(course.state, "stopped")


class LaneTest(unittest.TestCase):
    """Dec 13 push test: rotated 30 deg, one edge seen, taken for the wrong side."""

    def setUp(self):
        self.lane = Lane()
        self.lane.observe({"center_in": 0.0, "heading_deg": 0.0, "edges": "both"}, None, 0.0, 0.0)
        self.true_center = AXLE_IN * math.sin(math.radians(-30))   # pushed 30 deg left about the axle

    def test_prediction_follows_rotation(self):
        self.assertAlmostEqual(self.lane.predict(-30.0), self.true_center, places=6)

    def test_wrong_side_edge_is_corrected(self):
        wrong = {"center_in": self.true_center + 12.0, "heading_deg": -30.0, "edges": "left"}
        self.lane.observe(wrong, None, -30.0, 0.1)
        self.assertAlmostEqual(self.lane.center_in, self.true_center, places=6)

    def test_floor_edge_is_rejected(self):
        self.lane.observe({"center_in": 15.7, "heading_deg": -30.0, "edges": "right"}, None, -30.0, 0.1)
        self.assertEqual(self.lane.seen_t, 0.0)

    def test_wrong_direction_is_rejected(self):
        self.lane.observe({"center_in": self.true_center, "heading_deg": 2.7, "edges": "right"}, None, -30.0, 0.1)
        self.assertEqual(self.lane.seen_t, 0.0)

    def test_driving_at_an_angle_moves_the_center(self):
        self.lane.advance(0.0, -30.0)
        self.lane.advance(10.0, -30.0)      # 10 in forward, pointing 30 deg left of the road
        self.assertAlmostEqual(self.lane.predict(-30.0), self.true_center - 5.0, places=6)


class CrossLockTest(unittest.TestCase):
    """Dec 13 Station 4: lone yellow blobs 12-16 in out locked false intersections."""

    def test_which_readings_can_start_an_intersection(self):
        course = Course("one")
        self.assertFalse(course._could_start({"x_in": 14.5, "dashes": 1}))   # stray blob near the robot
        self.assertFalse(course._could_start({"x_in": 45.0, "dashes": 1}))   # far, one dash
        self.assertTrue(course._could_start({"x_in": 44.0, "dashes": 2}))    # real, first seen far out
        self.assertFalse(course._could_start({"x_in": 18.0, "dashes": 2}))
        self.assertTrue(course._could_start({"x_in": 20.0, "dashes": 7}))    # started close to a real one


if __name__ == "__main__":
    unittest.main()
