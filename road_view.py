"""Where the road is, in inches, from the calibrated cameras' top-down views.

Ground coordinates (camera_calibration): x = inches ahead of the front bumper,
y = inches to the LEFT of the robot's centerline. Each camera measures the part
of the road it sees best (road_alignment.X_RANGE: top/usb camera 1-16 in, front
camera 10-36 in). The road edges (dark road / grass) are found per row, the
straight ones kept, and two parallel lines the road's width apart are fitted:

    lane["center_in"]   road center at the bumper, inches LEFT of the robot's
                        centerline (+ = the road is to the left: steer left)
    lane["heading_deg"] road direction relative to the robot (+ = the road turns
                        off to the left: steer left)

A view with only one edge in sight (robot near the side, or the other edge
outside the view) still gives a lane from the known road width.

    python road_view.py RECORDING_DIR [--every N]

prints both cameras' measurements for a recording (front.mp4 + side.mp4).
"""

import argparse
import math
from pathlib import Path

import numpy as np

import camera_calibration as cc
import road_alignment as ra

ROAD_WIDTH_IN = 12.0
MIN_EDGE_POINTS = 8
MAX_SLOPE = 1.0          # edges up to 45 deg off the robot's heading (a push or a recovery)
WIDTH_TOLERANCE_IN = 1.5  # both edges seen but this far from the road width: not the road


class CameraLane:
    """Lane measurement for one camera (builds its top-down view once)."""

    def __init__(self, name, calibration=None, x_range=None, road_width_in=None):
        self.name = name
        self.calibration = calibration or cc.load(name)
        self.x_range = x_range or ra.X_RANGE[name]
        self.width = road_width_in or ra_width() or ROAD_WIDTH_IN
        self.view = ra.edge_view(self.calibration, self.x_range)

    def measure(self, frame):
        """Lane dict for one frame, or None if no straight road edge is found."""
        if frame is None:
            return None
        left_px, right_px, top = ra.road_edges(frame, self.calibration, self.x_range, view=self.view)
        left = _straight(left_px, self.calibration)
        right = _straight(right_px, self.calibration)
        lane = fit_lane(left, right, self.width)
        if lane is not None:
            lane["camera"] = self.name
        return lane


def ra_width():
    import json
    path = cc.ROOT / "road.json"
    return json.loads(path.read_text()).get("road_width_in") if path.exists() else None


def _straight(pixels, calibration):
    inliers = ra.straight_inliers(pixels, calibration, max_slope=MAX_SLOPE)
    if len(inliers) < MIN_EDGE_POINTS:
        return np.zeros((0, 2))
    return cc.image_to_ground(inliers, calibration).astype(np.float64)


def fit_lane(left, right, width):
    """Two parallel lines `width` apart through the left/right edge points (x, y).

    y = center + slope * x  +/- width / 2. With both edges the measured width is
    also reported (a check: it should be close to the real width).
    """
    rows, values = [], []
    for points, side in ((left, +0.5), (right, -0.5)):
        for x, y in points:
            rows.append((1.0, x))
            values.append(y - side * width)
    if len(rows) < MIN_EDGE_POINTS:
        return None
    A, b = np.array(rows), np.array(values)
    if np.ptp(A[:, 1]) < 2.0:          # all points at about one distance: no direction
        return None
    (center, slope), *_ = np.linalg.lstsq(A, b, rcond=None)
    residual = float(np.sqrt(np.mean((A @ (center, slope) - b) ** 2)))
    measured_width = None
    if len(left) and len(right):
        at = lambda pts: np.mean(pts[:, 1] - slope * pts[:, 0])
        measured_width = float(at(left) - at(right))
        if abs(measured_width - width) > WIDTH_TOLERANCE_IN:
            return None
    return {"center_in": float(center), "heading_deg": math.degrees(math.atan(slope)),
            "edges": "both" if len(left) and len(right) else ("left" if len(left) else "right"),
            "points": int(len(rows)), "fit_in": residual, "width_in": measured_width}


# ------------------------------------------------------------------ cross road

class CrossRoad:
    """Where the next cross road's center line is, from its yellow dashes.

    The main road's dashes run along the robot (vertical in the top-down view); the
    cross road's run across it (horizontal). Every horizontal dash in view gives
    the cross road's center line distance ahead of the front bumper (x, inches) and
    which side(s) the cross road goes (dash y: + left, - right).
    Seen from about 46 in (front camera) down to about 2 in (top camera).
    """

    def __init__(self, calibrations=None, x_range=(0.0, 48.0), y_half=24.0, px_per_in=6):
        calibrations = calibrations or [cc.load("usb"), cc.load("front")]
        self.scale = px_per_in
        self.view = cc.BirdEye(calibrations, x_range=x_range, y_range=(-y_half, y_half),
                               px_per_in=px_per_in)

    def measure(self, near, front, top=None):
        """{"x_in", "dashes", "left", "right"} or None. `top`: an already rendered view."""
        import cv2
        if top is None:
            top = self.view.render([near, front], grid_in=0)
        hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        # Yellow paint: hue 15-35 (grass is greener, 37-43; road is blue-grey, ~100).
        # The top (usb) camera's colors are washed out: its dashes are pale, so there
        # brightness counts more than saturation.
        near = self.view.owner == 0
        yellow = ((h >= 15) & (h <= 35)
                  & (((s >= 50) & (v >= 100)) | (near & (s >= 20) & (v >= 150)))).astype(np.uint8)
        n, _, stats, centers = cv2.connectedComponentsWithStats(yellow)
        dashes = []
        for i in range(1, n):
            _, _, w, hh, area = stats[i]
            # A dash: ~2 in long across the road, under ~1 in deep (not a patch of grass).
            if (area >= 6 and w >= 1.5 * hh and 1.2 * self.scale <= w <= 4 * self.scale
                    and hh <= 1.5 * self.scale):
                dashes.append((float(self.view.row_to_x(centers[i][1])),
                               float(self.view.col_to_y(centers[i][0]))))
        if not dashes:
            return None
        d = np.array(dashes)
        # The dashes lying on one line across the road: the biggest group within 2 in.
        groups = [np.abs(d[:, 0] - x) < 2.0 for x in d[:, 0]]
        d = d[max(groups, key=lambda g: g.sum())]
        return {"x_in": float(np.median(d[:, 0])), "dashes": int(len(d)),
                "left": bool((d[:, 1] > 3).any()), "right": bool((d[:, 1] < -3).any())}


# ------------------------------------------------------------------ recordings

def read_recording(folder):
    """Yield (frame number, front frame, near frame) from a record_quiz3 recording."""
    import cv2
    folder = Path(folder)
    front = cv2.VideoCapture(str(next(folder.glob("front.*"))))
    side_path = next(folder.glob("side.*"), None)
    side = cv2.VideoCapture(str(side_path)) if side_path else None
    k = 0
    while True:
        ok, f = front.read()
        if not ok:
            break
        s = None
        if side is not None:
            ok_s, s = side.read()
            s = s if ok_s else None
        yield k, f, s
        k += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--every", type=int, default=5, help="print every Nth frame")
    parser.add_argument("--flip-near", action="store_true",
                        help="near video recorded upside down (before Dec 12 recorder fix)")
    args = parser.parse_args(argv)
    import cv2
    lanes = {"usb": CameraLane("usb"), "front": CameraLane("front")}
    fmt = lambda m: ("        --          " if m is None else
                     f"{m['center_in']:+5.2f} in {m['heading_deg']:+5.1f}° {m['edges'][0]}"
                     + (f" w{m['width_in']:4.1f}" if m["width_in"] else "      "))
    print("frame   top camera (1-16 in)          front camera (10-36 in)")
    for k, front, near in read_recording(args.recording):
        if k % args.every:
            continue
        if near is not None and args.flip_near:
            near = cv2.rotate(near, cv2.ROTATE_180)
        print(f"{k:5d}   {fmt(lanes['usb'].measure(near)):28s}  {fmt(lanes['front'].measure(front))}")


if __name__ == "__main__":
    main()
