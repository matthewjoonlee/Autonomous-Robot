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
