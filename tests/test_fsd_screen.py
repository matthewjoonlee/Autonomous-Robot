"""The driver-assist screen draws every controller state without errors."""

import unittest

import numpy as np

import fsd_screen
from course import Course
from test_course import Robot


class FsdScreenTest(unittest.TestCase):
    def test_draws_a_whole_corner_and_a_turn(self):
        for sides, sign in (((True, False), None), ((True, True), "RIGHT"), ((True, True), "PAUSE")):
            robot, course = Robot(sides=sides), Course("one")
            t, applied, k = 0.0, (0, 0), 0
            course.start(0.0, 0.0)
            front = np.zeros((360, 640, 3), np.uint8)
            while t < 25 and course.state not in ("complete", "stopped"):
                road = robot.perception(k, t)
                command = course.update(t, robot.heading, applied, road, sign)
                course.say.clear()
                img = fsd_screen.render(front, road, {"label": sign} if sign else None, course,
                                        "TEST", robot.heading, command, lost=["TOP"] if k == 5 else ())
                self.assertEqual(img.shape, (400, 800, 3))
                robot.arcs = course.state == "curving"
                robot.step(command, 0.04)
                applied, t, k = command, t + 0.04, k + 1
            self.assertEqual(course.state, "complete")

    def test_idle_and_no_images(self):
        img = fsd_screen.render(None, None, None, Course("full"), "FULL COURSE", None, (0, 0),
                                "Choose a mode, then START")
        self.assertEqual(img.shape, (400, 800, 3))


if __name__ == "__main__":
    unittest.main()
