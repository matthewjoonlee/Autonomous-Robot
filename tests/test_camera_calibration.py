"""camera_calibration: a simulated camera above a simulated floor checkerboard."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera_calibration as cc  # noqa: E402

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

K = np.array([[420.0, 0, 320], [0, 420.0, 240], [0, 0, 1]])
SIZE = (640, 480)
SQUARE_IN = cc.SQUARE_MM / cc.MM_PER_IN


def camera_pose(height_in=14.0, pitch_deg=60.0, x_in=-1.0):
    """World: x forward (from the bumper), y left, z up. Returns R (world->camera), t."""
    th = np.radians(pitch_deg)
    forward = np.array([np.cos(th), 0, -np.sin(th)])
    right = np.array([0.0, -1.0, 0.0])
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    centre = np.array([x_in, 0.0, height_in])
    return R, -R @ centre


def project(ground_xy, R, t, dist=None):
    pts = np.hstack([np.asarray(ground_xy, np.float64), np.zeros((len(ground_xy), 1))])
    rvec, _ = cv2.Rodrigues(R)
    pixels, _ = cv2.projectPoints(pts, rvec, t, K, np.zeros(8) if dist is None else dist)
    return pixels.reshape(-1, 2)


def render_floor_board(near_in, left_in=0.0, lengthwise=False, R_t=None):
    """Image of a 9x6-square board lying on the floor, nearest inner-corner row at near_in."""
    R, t = R_t or camera_pose()
    px_per_sq = 40
    cols_sq, rows_sq = 9, 6        # squares across x rows along
    board = np.full(((rows_sq + 2) * px_per_sq, (cols_sq + 2) * px_per_sq), 255, np.uint8)
    for r in range(rows_sq):
        for c in range(cols_sq):
            if (r + c) % 2 == 0:
                y0, x0 = (r + 1) * px_per_sq, (c + 1) * px_per_sq
                board[y0:y0 + px_per_sq, x0:x0 + px_per_sq] = 0
    # Board pixel (u right, v down) -> ground. Board laid with its long side ACROSS
    # the road (u -> robot's right) unless lengthwise (u -> forward).
    s = SQUARE_IN / px_per_sq
    first_inner = 2 * px_per_sq            # inner corners start one square into the pattern
    if not lengthwise:
        # v down the board image = toward the robot; nearest inner row at v = (rows_sq) * px
        def to_ground(u, v):
            x = near_in + ((rows_sq) * px_per_sq - v) * s
            y = left_in - (u - (cols_sq + 2) * px_per_sq / 2) * s
            return x, y
    else:
        def to_ground(u, v):
            x = near_in + (u - first_inner) * s
            y = left_in + (v - (rows_sq + 2) * px_per_sq / 2) * s
            return x, y
    h, w = board.shape
    corners_b = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    ground = np.array([to_ground(u, v) for u, v in corners_b])
    corners_i = project(ground, R, t).astype(np.float32)
    H = cv2.getPerspectiveTransform(corners_b, corners_i)
    image = np.full((SIZE[1], SIZE[0]), 128, np.uint8)
    warped = cv2.warpPerspective(board, H, SIZE, borderValue=128)
    mask = cv2.warpPerspective(np.ones_like(board), H, SIZE) > 0
    image[mask] = warped[mask]
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


LENS = {"size": list(SIZE), "camera_matrix": K.tolist(), "distortion": [0.0] * 8}


@unittest.skipIf(cv2 is None, "needs OpenCV")
class GroundTest(unittest.TestCase):
    def collect(self, placements, **kw):
        image_pts, ground = [], []
        for near, left, lengthwise in placements:
            frame = render_floor_board(near, left, lengthwise, **kw)
            corners = cc.find_board(frame)
            self.assertIsNotNone(corners, f"board at {near} in not found")
            pts, g = cc.ground_points(corners, near_in=near, left_in=left)
            image_pts.append(pts)
            ground.append(g)
        return np.vstack(image_pts), np.vstack(ground)

    def test_ground_fit_recovers_inches(self):
        pts, ground = self.collect([(3.0, 0.0, False), (7.0, 2.0, False), (11.0, -2.0, False)])
        fit = cc.fit_ground(pts, ground, LENS)
        self.assertLess(fit["error_in_max"], 0.1)
        calibration = {"lens": LENS, "ground": fit}
        # Any floor point: projected with the true camera, read back in inches.
        R, t = camera_pose()
        truth = np.array([[4.0, 0.0], [10.0, 3.0], [15.0, -4.0]])
        back = cc.image_to_ground(project(truth, R, t), calibration)
        np.testing.assert_allclose(back, truth, atol=0.1)
        pixels = cc.ground_to_image(truth, calibration)
        np.testing.assert_allclose(pixels, project(truth, R, t), atol=1.0)

    def test_board_lengthwise_gives_same_ground(self):
        pts, ground = self.collect([(4.0, 0.0, True)])
        fit = cc.fit_ground(pts, ground, LENS)
        self.assertLess(fit["error_in_max"], 0.1)

    def test_points_behind_camera_or_off_image_are_nan(self):
        pts, ground = self.collect([(3.0, 0.0, False), (9.0, 0.0, False)])
        calibration = {"lens": LENS, "ground": cc.fit_ground(pts, ground, LENS)}
        pixels = cc.ground_to_image(np.array([[-30.0, 0.0], [5.0, 0.0], [200.0, 0.0]]), calibration)
        self.assertTrue(np.isnan(pixels[0, 0]))
        self.assertFalse(np.isnan(pixels[1, 0]))
        self.assertTrue(np.isnan(pixels[2, 0]))

    def test_bird_eye_puts_board_where_it_is(self):
        pts, ground = self.collect([(3.0, 0.0, False), (9.0, 0.0, False)])
        calibration = {"lens": LENS, "ground": cc.fit_ground(pts, ground, LENS)}
        view = cc.BirdEye([calibration], x_range=(0, 20), y_range=(-10, 10), px_per_in=10)
        frame = render_floor_board(6.0, 0.0)
        top = view.render([frame], grid_in=0)
        # The checkerboard's inner corners are found again in the top-down image,
        # one square apart.
        corners = cc.find_board(top)
        self.assertIsNotNone(corners)
        _, g = cc.ground_points(corners)
        spacing = np.median(np.abs(np.diff(np.sort(np.unique(np.round(g[:, 0], 3))))))
        self.assertAlmostEqual(spacing, SQUARE_IN, delta=0.05)


@unittest.skipIf(cv2 is None, "needs OpenCV")
class LensTest(unittest.TestCase):
    def test_recovers_camera_matrix_and_distortion(self):
        rng = np.random.default_rng(0)
        dist = np.array([-0.25, 0.08, 0.0, 0.0, -0.01, 0, 0, 0])
        obj = cc.board_object_points()
        views = []
        for _ in range(18):
            rvec = rng.normal(0, 0.35, 3)
            tvec = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(250, 450)])
            pixels, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
            pixels = pixels.reshape(-1, 2) + rng.normal(0, 0.2, (len(obj), 2))
            if pixels.min() > 0 and pixels[:, 0].max() < SIZE[0] and pixels[:, 1].max() < SIZE[1]:
                views.append(pixels.astype(np.float32))
        lens = cc.calibrate_lens(views, SIZE)
        self.assertLess(lens["rms_px"], 0.5)
        Kf = np.array(lens["camera_matrix"])
        self.assertAlmostEqual(Kf[0, 0], 420, delta=10)
        # Undistort then distort returns the same pixel.
        pts = np.array([[50.0, 60.0], [320.0, 240.0], [600.0, 420.0]])
        np.testing.assert_allclose(cc.distort_points(cc.undistort_points(pts, lens), lens), pts, atol=0.5)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(cv2 is None, "needs OpenCV")
class ToolTest(unittest.TestCase):
    """calibrate_cameras.py fit + view on simulated saved photos."""

    def setUp(self):
        import tempfile
        import calibrate_cameras as tool
        self.tool = tool
        self.tmp = Path(tempfile.mkdtemp())
        self.saved = (cc.ROOT, tool.GROUND_CSV)
        cc.ROOT = self.tmp
        tool.GROUND_CSV = self.tmp / "ground" / "placements.csv"

    def tearDown(self):
        cc.ROOT, self.tool.GROUND_CSV = self.saved

    def lens_photos(self, name, count=16):
        folder = self.tmp / f"lens_{name}"
        folder.mkdir(parents=True)
        rng = np.random.default_rng(1)
        px = 30
        board = np.full((8 * px, 11 * px), 255, np.uint8)
        for r in range(6):
            for c in range(9):
                if (r + c) % 2 == 0:
                    board[(r + 1) * px:(r + 2) * px, (c + 1) * px:(c + 2) * px] = 0
        s = cc.SQUARE_MM / px
        h, w = board.shape
        corners_mm = np.float64([[0, 0, 0], [w * s, 0, 0], [w * s, h * s, 0], [0, h * s, 0]]) - [s * px, s * px, 0]
        made = 0
        while made < count:
            rvec = rng.normal(0, 0.3, 3)
            tvec = np.array([rng.uniform(-90, 0), rng.uniform(-70, -10), rng.uniform(300, 420)])
            pix, _ = cv2.projectPoints(corners_mm, rvec, tvec, K, np.zeros(5))
            pix = pix.reshape(-1, 2).astype(np.float32)
            if pix.min() < 0 or pix[:, 0].max() > SIZE[0] or pix[:, 1].max() > SIZE[1]:
                continue
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), pix)
            img = cv2.warpPerspective(board, H, SIZE, borderValue=120)
            cv2.imwrite(str(folder / f"{made:02d}.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
            made += 1

    def test_fit_and_view(self):
        self.lens_photos("usb")
        folder = self.tmp / "ground"
        folder.mkdir()
        with self.tool.GROUND_CSV.open("w") as f:
            f.write("file,camera,near_edge_in,left_in,time\n")
            for k, near_edge in enumerate((1.0, 5.0, 9.0)):
                frame = render_floor_board(near_edge + SQUARE_IN)
                name = f"g{k}.png"
                cv2.imwrite(str(folder / name), frame)
                f.write(f"{name},usb,{near_edge},0,t\n")
        lens = self.tool.lens_from_saved("usb")
        self.assertLess(lens["rms_px"], 0.5)
        fit = self.tool.ground_from_saved("usb")
        self.assertLess(fit["error_in_max"], 0.15)
        frame_path = folder / "g1.png"
        self.assertEqual(self.tool.run_view([str(frame_path)]), 0)
        self.assertTrue(list(self.tmp.glob("bird_eye_*.png")))

    def test_board_pdf(self):
        path = self.tool.write_board_pdf(self.tmp / "board.pdf")
        data = path.read_bytes()
        self.assertTrue(data.startswith(b"%PDF-1.4"))
        xref = int(data.rsplit(b"startxref\n", 1)[1].split(b"\n")[0])
        self.assertTrue(data[xref:].startswith(b"xref"))
        # every object offset in the xref table points at "N 0 obj"
        table = data[xref:].split(b"\n")[3:8]
        for number, line in enumerate(table, 1):
            offset = int(line[:10])
            self.assertTrue(data[offset:].startswith(f"{number} 0 obj".encode()))


@unittest.skipIf(cv2 is None, "needs OpenCV")
class GroundOnlyLensTest(unittest.TestCase):
    def test_lens_estimated_from_floor_points(self):
        dist = np.array([-0.2, 0.05, 0, 0, 0])
        R, t = camera_pose(height_in=14.0, pitch_deg=60.0)
        # Several board placements: corners every inch, 2-14 in ahead, +-6 in across.
        xs, ys = np.meshgrid(np.arange(2.0, 14.5, 1.0), np.arange(-6.0, 6.5, 1.0))
        ground = np.stack([xs.ravel(), ys.ravel()], 1)
        pixels = project(ground, R, t, dist)
        keep = (pixels[:, 0] > 0) & (pixels[:, 0] < SIZE[0]) & (pixels[:, 1] > 0) & (pixels[:, 1] < SIZE[1])
        lens = cc.lens_from_ground(pixels[keep], ground[keep], SIZE, hfov_deg=70)
        fit = cc.fit_ground(pixels[keep], ground[keep], lens)
        self.assertLess(fit["error_in_max"], 0.1)
        calibration = {"lens": lens, "ground": fit}
        probe = np.array([[5.5, 1.5], [11.2, -3.3]])
        np.testing.assert_allclose(cc.image_to_ground(project(probe, R, t, dist), calibration), probe, atol=0.1)


@unittest.skipIf(cv2 is None, "needs OpenCV")
class FloorCalibrationTest(unittest.TestCase):
    def test_board_anywhere_gives_height_tilt_and_inches(self):
        R_t = camera_pose(height_in=14.0, pitch_deg=60.0, x_in=-1.0)
        corner_sets = []
        for near, left, lengthwise in [(1.5, 0, False), (3, 2.5, False), (4, -2.5, True), (6, 0, False),
                                       (2, -2, False), (5, 2, True), (8, 1, False), (3.5, -1, False)]:
            frame = render_floor_board(near, left, lengthwise, R_t=R_t)
            corners = cc.find_board(frame)
            if corners is not None:
                corner_sets.append(corners)
        self.assertGreaterEqual(len(corner_sets), 6)
        calibration = cc.floor_calibration(corner_sets, SIZE, cam_x_in=-1.0, hfov_deg=70)
        g = calibration["ground"]
        self.assertAlmostEqual(g["height_in"], 14.0, delta=0.3)
        self.assertAlmostEqual(g["tilt_deg"], 60.0, delta=1.0)
        self.assertLess(g["square_error_in_max"], 0.1)
        R, t = R_t
        probe = np.array([[3.0, 0.0], [7.5, 2.0], [10.0, -3.0]])
        np.testing.assert_allclose(cc.image_to_ground(project(probe, R, t), calibration), probe, atol=0.2)
        np.testing.assert_allclose(cc.ground_to_image(probe, calibration), project(probe, R, t), atol=1.5)
        self.assertTrue(np.isnan(cc.ground_to_image(np.array([[-40.0, 0.0]]), calibration)[0, 0]))

    def test_board_raised_off_the_floor(self):
        # Board taped on a 4 cm block: the camera is 4 cm closer to the board than to the floor.
        raise_in = 4 / 2.54
        on_block = camera_pose(height_in=14.0 - raise_in, pitch_deg=60.0, x_in=-1.0)
        on_floor = camera_pose(height_in=14.0, pitch_deg=60.0, x_in=-1.0)
        corner_sets = []
        for k, (near, left, lengthwise) in enumerate(
                [(1.5, 0, False), (3, 2.5, False), (4, -2.5, True), (6, 0, False),
                 (2, -2, False), (5, 2, True), (8, 1, False), (3.5, -1, False)]):
            raised = k % 2 == 0          # mixed: half on the block, half on the floor
            corners = cc.find_board(render_floor_board(near, left, lengthwise,
                                                       R_t=on_block if raised else on_floor))
            if corners is not None:
                corner_sets.append((corners, "standard", raise_in if raised else 0.0))
        self.assertGreaterEqual(len(corner_sets), 6)
        calibration = cc.floor_calibration(corner_sets, SIZE, cam_x_in=-1.0, hfov_deg=70)
        g = calibration["ground"]
        self.assertAlmostEqual(g["height_in"], 14.0, delta=0.3)
        self.assertLess(g["height_spread_in"], 0.5)
        self.assertLess(g["square_error_in_max"], 0.1)
        R, t = on_floor
        probe = np.array([[3.0, 0.0], [7.5, 2.0], [10.0, -3.0]])
        np.testing.assert_allclose(cc.image_to_ground(project(probe, R, t), calibration), probe, atol=0.2)


@unittest.skipIf(cv2 is None, "needs OpenCV")
class FloorToolTest(ToolTest):
    def test_floor_fit_and_view(self):
        folder = self.tmp / "floor"
        folder.mkdir()
        R_t = camera_pose(height_in=14.0, pitch_deg=60.0, x_in=0.0)
        for k, (near, left, lengthwise) in enumerate([(1.5, 0, False), (3, 2.5, False), (4, -2.5, True),
                                                      (6, 0, False), (2, -2, False), (5, 2, True),
                                                      (8, 1, False), (3.5, -1, False)]):
            cv2.imwrite(str(folder / f"t{k:02d}_usb.png"), render_floor_board(near, left, lengthwise, R_t=R_t))
        calibration = self.tool.floor_from_saved("usb", 0.0)
        self.assertAlmostEqual(calibration["ground"]["height_in"], 14.0, delta=0.3)
        # Photos of the board on a 4 cm block, named …_r4cm, mix in without moving the result.
        on_block = camera_pose(height_in=14.0 - 4 / 2.54, pitch_deg=60.0, x_in=0.0)
        for k, (near, left) in enumerate([(2.5, 1), (4.5, -1), (6.5, 0), (3, -2)]):
            cv2.imwrite(str(folder / f"u{k:02d}_usb_r4cm.png"), render_floor_board(near, left, R_t=on_block))
        calibration = self.tool.floor_from_saved("usb", 0.0)
        self.assertEqual(calibration["ground"]["raised_views"], 4)
        self.assertAlmostEqual(calibration["ground"]["height_in"], 14.0, delta=0.3)
        self.assertLess(calibration["ground"]["height_spread_in"], 0.5)
        self.assertEqual(self.tool.run_view([str(folder / "t03_usb.png")]), 0)
        self.assertTrue(list(self.tmp.glob("bird_eye_*.png")))

    test_fit_and_view = None
    test_board_pdf = None


@unittest.skipIf(cv2 is None, "needs OpenCV")
class FarBoardTest(unittest.TestCase):
    def test_small_far_board_found_by_enlarging(self):
        # Front-camera-like view: 640x360, ~102 deg wide, 9.65 in up, 17 deg tilt.
        global K, SIZE
        saved = K, SIZE
        try:
            f = 320 / np.tan(np.radians(51))
            K, SIZE = np.array([[f, 0, 320], [0, f, 180], [0, 0, 1]]), (640, 360)
            R, t = camera_pose(9.65, 17, -5.3)
            frame = render_floor_board(18.0, 0, False, R_t=(R, t))
            corners = cc.find_board(frame)
            self.assertIsNotNone(corners)
            pts, g = cc.ground_points(corners, near_in=18.0)
            self.assertLess(np.median(np.linalg.norm(pts - project(g, R, t), axis=1)), 0.6)
        finally:
            K, SIZE = saved


@unittest.skipIf(cv2 is None, "needs OpenCV")
class BigBoardTest(unittest.TestCase):
    def test_big_board_is_recognized(self):
        px = 40
        cols_sq, rows_sq = cc.BOARDS["big"][2]
        board = np.full(((rows_sq + 2) * px, (cols_sq + 2) * px), 255, np.uint8)
        for r in range(rows_sq):
            for c in range(cols_sq):
                if (r + c) % 2 == 0:
                    board[(r + 1) * px:(r + 2) * px, (c + 1) * px:(c + 2) * px] = 0
        corners = cc.find_board(cv2.cvtColor(board, cv2.COLOR_GRAY2BGR), cc.BOARDS["big"][0])
        self.assertEqual(len(corners), 12)
        self.assertIsNone(cc.find_board(cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)))

    def test_only_real_checkerboards_pass(self):
        px = 40
        cols_sq, rows_sq = cc.BOARDS["big"][2]
        pattern = cc.BOARDS["big"][0]
        board = np.full(((rows_sq + 2) * px, (cols_sq + 2) * px), 255, np.uint8)
        for r in range(rows_sq):
            for c in range(cols_sq):
                if (r + c) % 2 == 0:
                    board[(r + 1) * px:(r + 2) * px, (c + 1) * px:(c + 2) * px] = 0
        corners = cc.find_board(cv2.cvtColor(board, cv2.COLOR_GRAY2BGR), pattern)
        self.assertTrue(cc.is_checkerboard(board, corners, pattern))
        # Dec 7: grid shifted one row onto black tape along the board's edge.
        taped = board.copy()
        taped[(rows_sq + 1) * px:(rows_sq + 2) * px, :] = 0
        self.assertFalse(cc.is_checkerboard(taped, corners + [0, px], pattern))
        # Dec 7: "board" found in plain wood grain.
        wood = np.tile(np.linspace(150, 200, board.shape[1]).astype(np.uint8), (board.shape[0], 1))
        self.assertFalse(cc.is_checkerboard(wood, corners, pattern))
