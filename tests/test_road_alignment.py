import unittest

import numpy as np

try:
    import cv2
except ImportError:          # pragma: no cover
    cv2 = None

import camera_calibration as cc
import road_alignment as ra

ROAD_IN = 11.0


def true_calibration(height_in, pitch_deg, cam_x_in, size=(640, 480), hfov_deg=70.0):
    """Exact calibration of a simulated camera (no distortion), looking straight ahead."""
    width, height = size
    f = (width / 2) / np.tan(np.radians(hfov_deg / 2))
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    th = np.radians(pitch_deg)
    fwd_w = np.array([np.cos(th), 0, -np.sin(th)])            # camera z in world
    right_w = np.array([0.0, -1.0, 0.0])
    down_w = np.cross(fwd_w, right_w)
    R = np.stack([right_w, down_w, fwd_w])                     # world -> camera
    n, forward, left = R @ [0, 0, 1.0], R @ [1.0, 0, 0], R @ [0, 1.0, 0]
    lens = {"size": list(size), "camera_matrix": K.tolist(), "distortion": [0.0] * 5}
    return {"lens": lens, "ground": ra.ground_from_pose(n, forward, left, height_in, cam_x_in, 0.0)}


def render_road(calibration, road_in=ROAD_IN, center_y=0.0, seed=0):
    """Camera image of a straight road (dark, yellow center dashes) in green grass."""
    width, height = calibration["lens"]["size"]
    u, v = np.meshgrid(np.arange(width) + 0.0, np.arange(height) + 0.0)
    pixels = np.stack([u.ravel(), v.ravel()], 1)
    norm = cc.undistort_points(pixels, calibration["lens"])
    H = np.array(calibration["ground"]["homography"])
    p = np.hstack([norm, np.ones((len(norm), 1))]) @ H.T
    ahead = np.sign(p[:, 2]) == calibration["ground"]["front_sign"]
    g = p[:, :2] / p[:, 2:3]
    x, y = g[:, 0], g[:, 1] - center_y
    rng = np.random.default_rng(seed)
    img = np.empty((len(x), 3))
    img[:] = (60, 150, 70)                                     # grass (BGR)
    on_road = np.abs(y) < road_in / 2
    img[on_road] = (55, 50, 45)
    dash = on_road & (np.abs(y) < 0.4) & (np.mod(x, 6.0) < 3.0)
    img[dash] = (40, 200, 230)
    img[~ahead] = (200, 200, 200)                              # wall above the horizon
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8).reshape(height, width, 3)


@unittest.skipIf(cv2 is None, "needs OpenCV")
class RoadAlignmentTest(unittest.TestCase):
    def check_recovers(self, truth, x_range, probes):
        moved = {"lens": truth["lens"],
                 "ground": ra.adjusted(truth["ground"], yaw_deg=3.0, tilt_deg=1.5,
                                       height_in=truth["ground"]["height_in"] * 1.05, cam_y_in=0.4)}
        frame = render_road(truth)
        left, right, _ = ra.road_edges(frame, moved, x_range)
        self.assertGreater(len(left), 30)
        self.assertGreater(len(right), 30)
        fixed, report = ra.align_camera(moved, left, right, ROAD_IN)
        self.assertAlmostEqual(report["yaw_deg"], -3.0, delta=0.4)
        self.assertAlmostEqual(report["tilt_deg"], -1.5, delta=0.4)
        self.assertAlmostEqual(fixed["ground"]["height_in"], truth["ground"]["height_in"],
                               delta=0.04 * truth["ground"]["height_in"])
        self.assertLess(report["edge_rms_in"], 0.25)
        self.assertEqual(report["moved_a_lot"], [])
        pixels = cc.ground_to_image(probes, truth)
        np.testing.assert_allclose(cc.image_to_ground(pixels, fixed), probes, atol=0.4)
        before = np.abs(cc.image_to_ground(pixels, moved) - probes).max()
        self.assertGreater(before, 0.3)              # it really was off

    def test_near_camera(self):
        self.check_recovers(true_calibration(12.3, 56.0, 1.0), ra.X_RANGE["usb"],
                            np.array([[4.0, 0.0], [10.0, 4.0], [14.0, -4.0]]))

    def test_forward_camera(self):
        self.check_recovers(true_calibration(11.0, 11.0, -5.3, size=(640, 360), hfov_deg=68.0),
                            ra.X_RANGE["front"], np.array([[14.0, 0.0], [24.0, 4.0], [32.0, -4.0]]))

    def test_unmoved_camera_changes_nothing(self):
        truth = true_calibration(12.3, 56.0, 1.0)
        left, right, _ = ra.road_edges(render_road(truth), truth, ra.X_RANGE["usb"])
        _, report = ra.align_camera(truth, left, right, ROAD_IN)
        self.assertLess(abs(report["yaw_deg"]), 0.3)
        self.assertLess(abs(report["tilt_deg"]), 0.3)
        self.assertLess(abs(report["height_pct"]), 2.0)
        self.assertLess(abs(report["cam_y_in"]), 0.15)

    def test_adjusted_round_trip(self):
        g = true_calibration(12.3, 56.0, 1.0)["ground"]
        back = ra.adjusted(ra.adjusted(g, yaw_deg=2.0), yaw_deg=-2.0)
        np.testing.assert_allclose(back["homography"], g["homography"], atol=1e-9)
        self.assertAlmostEqual(ra.adjusted(g, tilt_deg=2.0)["tilt_deg"], 58.0, delta=1e-6)


@unittest.skipIf(cv2 is None, "needs OpenCV")
class CheckToolTest(unittest.TestCase):
    """calibrate_cameras.py check on saved frames."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        import calibrate_cameras as tool
        self.tool, self.saved = tool, cc.ROOT
        self.tmp = cc.ROOT = Path(tempfile.mkdtemp())

    def tearDown(self):
        cc.ROOT = self.saved

    def test_check_corrects_and_remembers_road_width(self):
        truths = {"usb": true_calibration(12.3, 56.0, 1.0),
                  "front": true_calibration(11.0, 11.0, -5.3, size=(640, 360), hfov_deg=68.0)}
        files = []
        for name in ("usb", "front"):
            moved = {"lens": truths[name]["lens"],
                     "ground": ra.adjusted(truths[name]["ground"], yaw_deg=2.0, tilt_deg=-1.0)}
            cc.save(name, moved)
            path = self.tmp / f"{name}.png"
            cv2.imwrite(str(path), render_road(truths[name]))
            files.append(str(path))
        self.assertEqual(self.tool.run_check(files, ROAD_IN), 0)
        self.assertEqual(self.tool.road_width(), ROAD_IN)
        for name in ("usb", "front"):
            saved = cc.load(name)
            self.assertLess(abs(saved["last_check"]["yaw_deg"] + 2.0), 0.4)
            probe = np.array([[8.0, 3.0], [12.0, -3.0]] if name == "usb" else [[16.0, 3.0], [24.0, -3.0]])
            pixels = cc.ground_to_image(probe, truths[name])
            np.testing.assert_allclose(cc.image_to_ground(pixels, saved), probe, atol=0.3)
        self.assertTrue(list((self.tmp / "checks").glob("check_*.png")))
        # Run again: already right, nearly nothing to change.
        self.assertEqual(self.tool.run_check(files), 0)
        self.assertLess(abs(cc.load("usb")["last_check"]["yaw_deg"]), 0.3)

    def test_big_move_is_not_saved(self):
        truth = true_calibration(12.3, 56.0, 1.0)
        moved = {"lens": truth["lens"], "ground": ra.adjusted(truth["ground"], yaw_deg=10.0)}
        cc.save("usb", moved)
        path = self.tmp / "usb.png"
        cv2.imwrite(str(path), render_road(truth))
        self.assertEqual(self.tool.run_check([str(path)], ROAD_IN), 1)
        self.assertNotIn("last_check", cc.load("usb"))


@unittest.skipIf(cv2 is None, "needs OpenCV")
class AimTest(unittest.TestCase):
    def advice_for(self, **move):
        stored = true_calibration(12.3, 56.0, 1.0)
        actual = {"lens": stored["lens"], "ground": ra.adjusted(stored["ground"], **move)}
        left, right, _ = ra.road_edges(render_road(actual, 12.0), stored, ra.X_RANGE["usb"])
        return ra.aim_advice(ra.align_camera(stored, left, right, 12.0)[1])

    def test_advice_says_which_way(self):
        # Camera now points right of its calibrated aim (scene shifts left): turn it LEFT.
        text, ok = self.advice_for(yaw_deg=3.0)
        self.assertIn("turn LEFT", text)
        self.assertFalse(ok)
        text, ok = self.advice_for(yaw_deg=-2.0)
        self.assertIn("turn RIGHT", text)
        # Camera now points lower: tilt it UP.
        text, _ = self.advice_for(tilt_deg=2.0)
        self.assertIn("tilt UP", text)
        text, ok = self.advice_for(yaw_deg=0.3)
        self.assertTrue(ok)
        self.assertIn("LINED UP", text)

    def test_overlay_draws(self):
        cal = true_calibration(12.3, 56.0, 1.0)
        frame = render_road(cal, 12.0)
        lines = ra.target_lines(cal, 12.0, ra.X_RANGE["usb"])
        self.assertEqual([k for _, k in lines][:3], ["edge", "edge", "center"])
        out = ra.aim_frame(frame, lines, reference=frame, left_px=[(10, 10)], right_px=[(20, 20)])
        self.assertEqual(out.shape, frame.shape)
        self.assertFalse(np.array_equal(out, frame))
        # The target edge lines lie on the road's real edges in a camera that hasn't moved.
        edge = lines[0][0][~np.isnan(lines[0][0][:, 0])]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2]
        x, y = np.round(edge[len(edge) // 2]).astype(int)
        self.assertGreater(int(hsv[y, x + 4]) - int(hsv[y, x - 4]), 0) if x > 320 else \
            self.assertGreater(int(hsv[y, x - 4]) - int(hsv[y, x + 4]), 0)


@unittest.skipIf(cv2 is None, "needs OpenCV")
class AimToolTest(unittest.TestCase):
    """calibrate_cameras.py aim with fake cameras and a fake robot screen."""

    def setUp(self):
        import sys
        import tempfile
        import types
        from pathlib import Path
        import calibrate_cameras as tool
        self.tool, self.saved = tool, (cc.ROOT, tool.open_camera_pair, tool.snap, tool.close_cameras)
        self.tmp = cc.ROOT = Path(tempfile.mkdtemp())
        truth = true_calibration(12.3, 56.0, 1.0)
        cc.save("usb", {"lens": truth["lens"], "ground": ra.adjusted(truth["ground"], yaw_deg=2.5)})
        frame = render_road(truth, 12.0)
        tool.open_camera_pair = lambda names: {n: (None, None) for n in names}
        tool.snap = lambda camera, convert: frame
        tool.close_cameras = lambda opened: None
        test = self

        class FakeDisplay:
            def __init__(self, **kw):
                self.calls, self.status = 0, []

            def set_buttons(self, *a, **k):
                pass

            def set_frame(self, frame):
                test.shown = frame

            def set_status(self, text, **k):
                self.status.append(text)
                test.status = self.status

            def poll_events(self):
                self.calls += 1
                return {3: ["check"], 6: ["quit"]}.get(self.calls, [])

            def close(self):
                pass

        self.saved_display = sys.modules.get("display")
        sys.modules["display"] = types.SimpleNamespace(RobotDisplay=FakeDisplay)

    def tearDown(self):
        import sys
        cc.ROOT, self.tool.open_camera_pair, self.tool.snap, self.tool.close_cameras = self.saved
        if self.saved_display is None:
            sys.modules.pop("display", None)
        else:
            sys.modules["display"] = self.saved_display

    def test_aim_then_check(self):
        self.tool.road_width(12.0)
        self.assertEqual(self.tool.run_aim(windowed=True), 0)
        self.assertTrue(any(s.startswith("USB: turn RIGHT") for s in self.status))      # before Check+save
        self.assertTrue(any("LINED UP" in s for s in self.status))  # after it
        self.assertTrue((self.tmp / "aim" / "usb_reference.png").exists())
        self.assertLess(abs(cc.load("usb")["last_check"]["yaw_deg"] + 2.5), 0.4)


class RemountTest(unittest.TestCase):
    def test_set_aside_only_that_camera(self):
        import tempfile
        from pathlib import Path
        import calibrate_cameras as tool
        saved = cc.ROOT
        cc.ROOT = Path(tempfile.mkdtemp())
        try:
            floor = cc.ROOT / "floor"
            floor.mkdir()
            for f in ("a_usb_big_r4cm.png", "a_front_big_r4cm.png", "b_usb.png"):
                (floor / f).write_bytes(b"x")
            self.assertEqual(tool.set_aside_photos("usb"), 2)
            self.assertEqual(sorted(p.name for p in floor.glob("*.png")), ["a_front_big_r4cm.png"])
            self.assertEqual(len(list(floor.glob("old_*/*_usb*.png"))), 2)
        finally:
            cc.ROOT = saved


if __name__ == "__main__":
    unittest.main()
