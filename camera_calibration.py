"""Camera calibration: lens distortion and the ground plane, for the bird's-eye view.

Robot ground coordinates (inches), shared by every camera:
    x  forward from the FRONT BUMPER (0 = bumper face, + = ahead of the robot)
    y  sideways from the robot's centerline (+ = LEFT)

Two steps per camera (calibrate_cameras.py runs them on the Pi):
1. Lens: ~20 photos of a checkerboard held at different angles and places in
   the view -> camera matrix + distortion (cv2.calibrateCamera, rational model,
   which handles the Pi Wide lens's ~102 degree view).
2. Ground: the checkerboard lying flat on the floor at measured distances ahead
   of the bumper -> a homography from undistorted (normalized) image points to
   ground inches. The floor is flat, so this one 3x3 matrix is the whole
   camera-to-ground geometry; it holds as long as the mount does not move.

Results: camera_calibration/<camera>.json (lens + ground). bird_eye() turns a
frame into a top-down image in ground inches; image_to_ground() converts pixels.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "camera_calibration"
PATTERN = (8, 5)          # inner corners (9 x 6 squares)
# Square sizes are AS PRINTED. Both boards came out at 96% (their 100 mm check lines
# measured 96 mm; squares 24-24.5 mm and 4.35 cm; Dec 7). Reprinted at actual size: 1.0.
PRINT_SCALE = 0.96
SQUARE_MM = 25.0 * PRINT_SCALE
# Printable boards: name -> (inner corners, square mm, squares). The big one is for
# the front camera farther out, where 25 mm squares are only a few pixels tall.
BIG_SQUARE_MM = 45.0 * PRINT_SCALE
BOARDS = {"standard": (PATTERN, SQUARE_MM, (9, 6)), "big": ((4, 3), BIG_SQUARE_MM, (5, 4))}
MM_PER_IN = 25.4


# ------------------------------------------------------------------ board

def find_board(frame, pattern=PATTERN, max_width=2000):
    """Checkerboard inner corners (N x 2, float32) refined to sub-pixel, or None.

    A board far out on the floor is small, squashed, a bit blurred and often low in
    contrast (glare), so several attempts are made, cheapest first:
    the picture as it is and with local contrast boosted (CLAHE), each at 1x, then
    enlarged 2x and 3x (while under `max_width` pixels wide).

    Tested Dec 4 on simulated front-camera views (9.7 in up, 11 deg tilt, blur,
    glare, noise): enlarging 2x took detection from ~22 to ~26-30 in; photos at
    full 1920x1080 resolution did no better than that, and the classic
    adaptive-threshold detector found nothing extra while taking ~6 s. Beyond
    ~30 in the board is seen at ~15 degrees and squashed ~4:1 - use the big board.
    """
    import cv2
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    boosted = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    width = gray.shape[1]
    for scale in (1, 2, 3):
        if scale > 1 and width * scale > max_width:
            break
        for source, detect in ((gray, _find_sector), (boosted, _find_sector), (gray, _find_classic)):
            image = source if scale == 1 else cv2.resize(source, None, fx=scale, fy=scale,
                                                         interpolation=cv2.INTER_CUBIC)
            corners = detect(image, pattern)
            if corners is None:
                continue
            # Pixel centres: (x + 0.5) * scale - 0.5 in the enlarged picture.
            corners = ((corners + 0.5) / scale - 0.5).astype(np.float32)
            if is_checkerboard(gray, corners, pattern):
                return corners
    return None


def is_checkerboard(gray, corners, pattern, min_contrast=40.0, max_residual=0.35):
    """True if the found corners really sit on a checkerboard.

    Dec 7: the detector "found" boards in wood grain with no board in view, and
    shifted the grid one row onto black tape along the board's edge. A real board
    is a flat grid (corners on one perspective grid, within `max_residual` of a
    square) whose squares, including the outer ring, alternate dark/light with
    clear contrast. Dec 4 good photos: alternation 100%, contrast >= 126, residual
    <= 0.18; the false ones: alternation <= 85% or contrast <= 32.
    """
    import cv2
    cols, rows = pattern
    pts = np.asarray(corners, np.float32).reshape(-1, 2)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32)
    H, _ = cv2.findHomography(grid, pts, 0)
    if H is None:
        return False
    back = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), H).reshape(-1, 2)
    step = np.median(np.linalg.norm(np.diff(pts.reshape(rows, cols, 2), axis=1), axis=2))
    if step < 1 or np.max(np.linalg.norm(back - pts, axis=1)) > max_residual * step:
        return False
    offsets = np.array([[0, 0], [.2, .2], [-.2, .2], [.2, -.2], [-.2, -.2]], np.float32)
    values, parity = [], []
    for r in range(-1, rows):
        for c in range(-1, cols):
            p = cv2.perspectiveTransform((offsets + [c + .5, r + .5]).reshape(-1, 1, 2), H).reshape(-1, 2)
            x = np.clip(np.round(p[:, 0]).astype(int), 0, gray.shape[1] - 1)
            y = np.clip(np.round(p[:, 1]).astype(int), 0, gray.shape[0] - 1)
            values.append(np.median(gray[y, x].astype(float)))
            parity.append((c + r) % 2)
    values, parity = np.array(values), np.array(parity)
    light = values[parity == 0].mean() > values[parity == 1].mean()
    a, b = values[parity == 0].mean(), values[parity == 1].mean()
    if abs(a - b) < min_contrast:
        return False
    threshold = (a + b) / 2
    right = np.where(parity == 0, values > threshold, values < threshold) if light else \
        np.where(parity == 0, values < threshold, values > threshold)
    return right.mean() >= 0.95


def _find_classic(gray, pattern):
    """The classic detector. Dec 7: it found the foam-mounted big board (white margin,
    black tape frame) in every front photo where findChessboardCornersSB returned
    only wrong grids. FAST_CHECK keeps it quick when no board is in view."""
    import cv2
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
    if not found:
        return None
    corners = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    return corners.reshape(-1, 2).astype(np.float32)


def _find_sector(gray, pattern):
    import cv2
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
        return corners.reshape(-1, 2).astype(np.float32) if found else None
    found, corners = cv2.findChessboardCorners(gray, pattern)     # very old OpenCV
    if not found:
        return None
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    return corners.reshape(-1, 2).astype(np.float32)


def board_object_points(pattern=PATTERN, square_mm=SQUARE_MM):
    """Board corner positions in mm on the board plane (z = 0), detection order."""
    cols, rows = pattern
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


def ground_points(corners, pattern=PATTERN, near_in=0.0, left_in=0.0, square_mm=SQUARE_MM):
    """Ground (x forward, y left) inches for each detected corner of a board lying flat.

    `near_in`: distance from the bumper to the board's NEAREST row of inner corners.
    `left_in`: how far the board's middle is left of the robot's centerline.
    The board may lie either way round (long side across or along the road); the
    corner rows nearest the bottom of the image are taken as nearest the robot,
    and image right as the robot's right. Returns (corners, ground), both N x 2,
    with corners reordered to match.
    """
    cols, rows = pattern
    grid = np.asarray(corners, np.float32).reshape(rows, cols, 2)
    along_cols = grid[:, -1] - grid[:, 0]       # moving along a row
    along_rows = grid[-1] - grid[0]             # moving down the rows
    # The axis that moves more up/down in the image is the forward axis: make it axis 0.
    if abs(along_cols[:, 1].mean()) > abs(along_rows[:, 1].mean()):
        grid = grid.transpose(1, 0, 2)
    # Forward index 0 = nearest the robot = lowest in the image (largest y).
    if grid[0, :, 1].mean() < grid[-1, :, 1].mean():
        grid = grid[::-1]
    # Lateral index increasing to the image's right.
    if grid[:, 0, 0].mean() > grid[:, -1, 0].mean():
        grid = grid[:, ::-1]
    n_forward, n_side = grid.shape[:2]
    square_in = square_mm / MM_PER_IN
    i, j = np.mgrid[0:n_forward, 0:n_side]
    x = near_in + i * square_in
    y = left_in + ((n_side - 1) / 2 - j) * square_in   # image right = robot right = -y
    return grid.reshape(-1, 2), np.stack([x.ravel(), y.ravel()], axis=1).astype(np.float32)


# ------------------------------------------------------------------ lens

def calibrate_lens(corner_sets, size, pattern=PATTERN, square_mm=SQUARE_MM):
    """Camera matrix and distortion from several board views. Returns a dict."""
    import cv2
    objects = [board_object_points(pattern, square_mm)] * len(corner_sets)
    images = [np.asarray(c, np.float32).reshape(-1, 1, 2) for c in corner_sets]
    flags = cv2.CALIB_RATIONAL_MODEL
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objects, images, size, None, None, flags=flags)
    per_view = []
    for obj, img, r, t in zip(objects, images, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, r, t, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=2)))))
    return {"size": list(size), "camera_matrix": K.tolist(), "distortion": dist.ravel().tolist(),
            "rms_px": float(rms), "per_view_px": per_view, "views": len(corner_sets)}


def lens_from_ground(image_points, ground_in, size, hfov_deg=90.0):
    """Lens estimate from floor-board photos alone (no hand-held lens photos).

    All placements lie on the one floor plane seen from one fixed camera, so
    together they are a single large flat target: fit the focal length and two
    radial distortion terms (principal point at the image middle). Less exact
    than calibrate_lens far outside the board positions, fine where they cover.
    """
    import cv2
    width, height = size
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float64)
    ground = np.asarray(ground_in, np.float64) * MM_PER_IN
    obj = np.hstack([ground, np.zeros((len(ground), 1))]).astype(np.float32)
    img = np.asarray(image_points, np.float32).reshape(-1, 1, 2)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    rms, K, dist, _, _ = cv2.calibrateCamera([obj], [img], size, K, np.zeros(5), flags=flags)
    return {"size": list(size), "camera_matrix": K.tolist(), "distortion": dist.ravel().tolist(),
            "rms_px": float(rms), "views": 1, "source": "ground"}


def floor_calibration(corner_sets, size, cam_x_in=0.0, cam_y_in=0.0, hfov_deg=90.0,
                      pattern=PATTERN, square_mm=SQUARE_MM):
    """Lens AND ground from photos of the board lying flat ANYWHERE on the floor.

    Nothing is measured: every photo shows the same floor plane from the same fixed
    camera, so the board poses give the camera's height above the floor and its
    tilt and roll. The only things photos cannot give are where the lens sits on
    the robot: `cam_x_in` (lens ahead of the bumper, inches; negative = behind)
    and `cam_y_in` (left of the centerline). The camera is taken to face straight
    ahead (yaw 0).

    Each view is corners, (corners, board name) or (corners, board name, raise_in),
    where raise_in is how far the board's surface sat above the floor (e.g. taped
    on a 4 cm block). A board pose measures the camera's height above the BOARD, so
    the raise is added back; floor and raised photos can be mixed.

    Robot x is the camera's viewing direction projected on the floor.
    """
    import cv2
    width, height = size
    views = [(tuple(c) + (None, 0.0))[:3] if isinstance(c, tuple) else (c, None, 0.0) for c in corner_sets]
    boards = [(pattern, square_mm) if b is None else BOARDS[b][:2] for _, b, _ in views]
    raises = [float(r or 0.0) for _, _, r in views]
    objects = [board_object_points(pat, sq) for pat, sq in boards]
    images = [np.asarray(c, np.float32).reshape(-1, 1, 2) for c, _, _ in views]
    # All views share one plane orientation, so fix the principal point and aspect
    # ratio (the focal length is then still determined) and fit k1, k2.
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    # The solver can settle on a wrong focal length from a poor starting guess (Dec 4:
    # the usb photos fit 0.49 px on the Pi but 3.4 px from another start), so try
    # several starting fields of view and keep the best fit.
    best = None
    for guess in sorted({hfov_deg, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0}):
        f = (width / 2) / np.tan(np.radians(guess) / 2)
        K0 = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float64)
        try:
            result = cv2.calibrateCamera(objects, images, size, K0, np.zeros(5), flags=flags)
        except cv2.error:
            continue
        if best is None or result[0] < best[0]:
            best = result
    rms, K, dist, rvecs, tvecs = best
    lens = {"size": list(size), "camera_matrix": K.tolist(), "distortion": dist.ravel().tolist(),
            "rms_px": float(rms), "views": len(images), "source": "floor"}
    normals, heights = [], []
    for rvec, tvec, raise_in in zip(rvecs, tvecs, raises):
        R, _ = cv2.Rodrigues(rvec)
        n = R[:, 2].copy()
        t = tvec.ravel()
        if n @ t > 0:          # make n point from the floor up toward the camera
            n = -n
        normals.append(n)
        heights.append(-(n @ t) / MM_PER_IN + raise_in)
    n = np.mean(normals, axis=0)
    n /= np.linalg.norm(n)
    h = float(np.median(heights))
    forward = np.array([0.0, 0.0, 1.0]) - n[2] * n
    forward /= np.linalg.norm(forward)
    left = np.cross(n, forward)
    # Ground point of ray d: P = s d with n.P = -h  ->  x = (-h f.d + cam_x n.d) / (n.d)
    H = np.stack([-h * forward + cam_x_in * n, -h * left + cam_y_in * n, n])
    spread = np.degrees(np.arccos(np.clip([v @ n for v in normals], -1, 1)))
    ground = {"homography": H.tolist(), "front_sign": -1.0, "method": "floor",
              "height_in": h, "tilt_deg": float(np.degrees(np.arcsin(-n[2]))),
              "roll_deg": float(np.degrees(np.arcsin(n[0]))), "cam_x_in": cam_x_in,
              "cam_y_in": cam_y_in, "raised_views": sum(r > 0 for r in raises),
              "height_spread_in": float(np.ptp(heights)),
              "normal_spread_deg": float(spread.max())}
    # Check: neighbouring corners should come out one square apart (measured on the
    # board's own plane, i.e. from the camera's height above that board).
    calibration = {"lens": lens, "ground": ground}
    errors = []
    for (corners, _, _), ((cols, rows), sq), raise_in in zip(views, boards, raises):
        hb = h - raise_in
        plane = {"lens": lens, "ground": dict(ground, homography=np.stack(
            [-hb * forward + cam_x_in * n, -hb * left + cam_y_in * n, n]).tolist())}
        g = image_to_ground(corners, plane).reshape(rows, cols, 2)
        steps = np.concatenate([np.linalg.norm(np.diff(g, axis=0), axis=2).ravel(),
                                np.linalg.norm(np.diff(g, axis=1), axis=2).ravel()])
        errors.extend(np.abs(steps - sq / MM_PER_IN))
    ground["square_error_in_median"] = float(np.median(errors))
    ground["square_error_in_max"] = float(np.max(errors))
    return calibration


def undistort_points(points, lens):
    """Pixel points -> normalized undistorted image coordinates (N x 2)."""
    import cv2
    K = np.array(lens["camera_matrix"], np.float64)
    dist = np.array(lens["distortion"], np.float64)
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, K, dist).reshape(-1, 2)


def distort_points(normalized, lens):
    """Normalized undistorted coordinates -> pixel points (inverse of undistort_points)."""
    import cv2
    K = np.array(lens["camera_matrix"], np.float64)
    dist = np.array(lens["distortion"], np.float64)
    n = np.asarray(normalized, np.float64).reshape(-1, 2)
    pts3 = np.hstack([n, np.ones((len(n), 1))]).reshape(-1, 1, 3)
    pixels, _ = cv2.projectPoints(pts3, np.zeros(3), np.zeros(3), K, dist)
    return pixels.reshape(-1, 2)


# ------------------------------------------------------------------ ground

def fit_ground(image_points, ground, lens):
    """Homography normalized-image -> ground inches, plus fit errors (inches)."""
    import cv2
    norm = undistort_points(image_points, lens).astype(np.float32)
    ground = np.asarray(ground, np.float32)
    H, inliers = cv2.findHomography(norm, ground, cv2.RANSAC, 0.5)
    if H is None:
        raise ValueError("ground fit failed: check the board distances")
    predicted = _apply(H, norm)
    error = np.linalg.norm(predicted - ground, axis=1)
    # Which sign of w means "in front of the camera" (checked on the calibration points).
    w = (np.hstack([norm, np.ones((len(norm), 1))]) @ H.T)[:, 2]
    return {"homography": H.tolist(), "front_sign": float(np.sign(np.median(w))),
            "points": int(len(ground)), "inliers": int(inliers.sum()),
            "error_in_median": float(np.median(error)), "error_in_max": float(error.max()),
            "x_range_in": [float(ground[:, 0].min()), float(ground[:, 0].max())]}


def _apply(H, points):
    p = np.hstack([np.asarray(points, np.float64), np.ones((len(points), 1))]) @ np.asarray(H).T
    return (p[:, :2] / p[:, 2:3]).astype(np.float32)


def image_to_ground(pixels, calibration):
    """Pixel points -> ground (x forward, y left) inches for a calibrated camera."""
    norm = undistort_points(pixels, calibration["lens"])
    return _apply(calibration["ground"]["homography"], norm)


def ground_to_image(ground, calibration):
    """Ground inches -> pixels; NaN where the point is behind the camera or off-image."""
    H_inv = np.linalg.inv(np.array(calibration["ground"]["homography"], np.float64))
    g = np.asarray(ground, np.float64).reshape(-1, 2)
    p = np.hstack([g, np.ones((len(g), 1))]) @ H_inv.T
    w = p[:, 2]
    norm = p[:, :2] / w[:, None]
    pixels = distort_points(norm, calibration["lens"])
    width, height = calibration["lens"]["size"]
    # Valid: in front of the camera, and inside the image's undistorted bounds
    # (far outside the calibrated view the distortion model folds back on itself).
    sign = calibration["ground"].get("front_sign", 1.0)
    bounds = _normalized_bounds(calibration["lens"])
    ok = ((np.sign(w) == sign) & (norm[:, 0] >= bounds[0]) & (norm[:, 0] <= bounds[1])
          & (norm[:, 1] >= bounds[2]) & (norm[:, 1] <= bounds[3])
          & (pixels[:, 0] >= 0) & (pixels[:, 0] <= width - 1)
          & (pixels[:, 1] >= 0) & (pixels[:, 1] <= height - 1))
    pixels[~ok] = np.nan
    return pixels


def _normalized_bounds(lens):
    key = (tuple(np.ravel(lens["camera_matrix"])), tuple(lens["distortion"]), tuple(lens["size"]))
    cached = _BOUNDS.get(key)
    if cached is None:
        width, height = lens["size"]
        edge = np.concatenate([
            np.stack([np.linspace(0, width - 1, 50), np.zeros(50)], 1),
            np.stack([np.linspace(0, width - 1, 50), np.full(50, height - 1)], 1),
            np.stack([np.zeros(50), np.linspace(0, height - 1, 50)], 1),
            np.stack([np.full(50, width - 1), np.linspace(0, height - 1, 50)], 1)])
        n = undistort_points(edge, lens)
        cached = _BOUNDS[key] = (n[:, 0].min(), n[:, 0].max(), n[:, 1].min(), n[:, 1].max())
    return cached


_BOUNDS = {}


# ------------------------------------------------------------------ bird's-eye view

class BirdEye:
    """Top-down image of the ground from one or more calibrated cameras.

    The view covers x_range (forward, inches from the bumper) by y_range (left
    positive) at `px_per_in`; the top of the image is farthest ahead. Each camera
    fills the ground it sees; where two overlap, the one listed FIRST wins up to
    `handover_in` and the other beyond it (near camera first, then forward).
    """

    def __init__(self, calibrations, x_range=(0.0, 48.0), y_range=(-18.0, 18.0), px_per_in=8,
                 handover_in=12.0):
        import cv2
        self.x_range, self.y_range, self.scale = x_range, y_range, px_per_in
        width = int(round((y_range[1] - y_range[0]) * px_per_in))
        height = int(round((x_range[1] - x_range[0]) * px_per_in))
        self.size = (width, height)
        cols, rows = np.meshgrid(np.arange(width), np.arange(height))
        ground = np.stack([self.row_to_x(rows.ravel() + 0.5), self.col_to_y(cols.ravel() + 0.5)], 1)
        self.maps, owner = [], np.full(height * width, -1)
        for k, calibration in enumerate(calibrations):
            pixels = ground_to_image(ground, calibration)
            valid = ~np.isnan(pixels[:, 0])
            if k == 0:
                take = valid
            else:
                take = valid & ((owner < 0) | (ground[:, 0] > handover_in))
            owner[take] = k
            map_x = pixels[:, 0].reshape(height, width).astype(np.float32)
            map_y = pixels[:, 1].reshape(height, width).astype(np.float32)
            self.maps.append((map_x, map_y))
        self.owner = owner.reshape(height, width)
        self._cv2 = cv2

    def row_to_x(self, row):
        return self.x_range[1] - np.asarray(row, np.float64) / self.scale

    def col_to_y(self, col):
        return self.y_range[1] - np.asarray(col, np.float64) / self.scale

    def ground_to_pixel(self, x, y):
        return (int(round((self.y_range[1] - y) * self.scale)), int(round((self.x_range[1] - x) * self.scale)))

    def render(self, frames, grid_in=6.0):
        """Frames (same order as the calibrations; None = missing) -> top-down BGR image."""
        cv2 = self._cv2
        width, height = self.size
        out = np.zeros((height, width, 3), np.uint8)
        for k, (frame, (map_x, map_y)) in enumerate(zip(frames, self.maps)):
            if frame is None:
                continue
            warped = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            mask = self.owner == k
            out[mask] = warped[mask]
        if grid_in:
            for x in np.arange(np.ceil(self.x_range[0] / grid_in) * grid_in, self.x_range[1] + 1e-6, grid_in):
                _, row = self.ground_to_pixel(x, 0)
                cv2.line(out, (0, row), (width - 1, row), (80, 80, 80), 1)
                cv2.putText(out, f"{x:.0f}", (2, max(10, row - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (200, 200, 200), 1)
            col, _ = self.ground_to_pixel(0, 0)
            cv2.line(out, (col, 0), (col, height - 1), (80, 80, 80), 1)
        return out


# ------------------------------------------------------------------ files

def save(camera, data, root=None):
    root = ROOT if root is None else root
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{camera}.json"
    current = json.loads(path.read_text()) if path.exists() else {}
    current.update(data)
    path.write_text(json.dumps(current, indent=2))
    return path


def load(camera, root=None):
    root = ROOT if root is None else root
    path = root / f"{camera}.json"
    return json.loads(path.read_text()) if path.exists() else None
