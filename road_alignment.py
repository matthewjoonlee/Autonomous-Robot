"""Start-of-session camera check on a straight road (cameras get bumped).

The robot sits centered on a STRAIGHT piece of road, pointing straight down it.
For each calibrated camera both road edges (dark road / green grass) are found
in that camera's own top-down view. With the camera exactly where its
calibration says, the edges come out straight ahead, parallel, the road's real
width apart and centered. A camera that moved shows up as:

  edges both slanted          -> turned (yaw)
  edges closing / opening     -> tilted more / less
  road too wide / narrow      -> height off
  road off-center             -> shifted sideways (or the robot isn't centered)

`align_camera` finds the small yaw / tilt / height / sideways changes that make
the edges straight, parallel, the right width apart and centered, and returns
the corrected calibration. The lens itself (focal length, distortion) is kept:
a bump moves the camera, it doesn't change the lens. Big changes mean the mount
really moved: redo `calibrate_cameras.py floor`.

Calibrations from the `floor` step only (they store the camera height).
"""

import numpy as np

import camera_calibration as cc

# Beyond these the mount moved a lot: say so (a full floor calibration is better).
LIMITS = {"yaw_deg": 6.0, "tilt_deg": 4.0, "height_pct": 10.0, "cam_y_in": 1.5}
# Each camera's own part of the road to measure, inches ahead of the bumper.
X_RANGE = {"usb": (1.0, 16.0), "front": (10.0, 36.0)}
Y_HALF_IN = 18.0
PX_PER_IN = 10


# ------------------------------------------------------------------ camera pose

def pose(ground):
    """(n, forward, left, height, cam_x, cam_y) of a floor calibration, camera coords."""
    H = np.array(ground["homography"], np.float64)
    h, cam_x, cam_y = ground["height_in"], ground["cam_x_in"], ground.get("cam_y_in", 0.0)
    n = H[2]
    return n, (H[0] - cam_x * n) / -h, (H[1] - cam_y * n) / -h, h, cam_x, cam_y


def ground_from_pose(n, forward, left, height_in, cam_x_in, cam_y_in, base=None):
    """Floor calibration 'ground' dict for a camera pose (camera coordinates)."""
    H = np.stack([-height_in * forward + cam_x_in * n, -height_in * left + cam_y_in * n, n])
    ground = dict(base or {"method": "floor"})
    ground.update(homography=H.tolist(), front_sign=-1.0, height_in=float(height_in),
                  cam_x_in=float(cam_x_in), cam_y_in=float(cam_y_in),
                  tilt_deg=float(np.degrees(np.arcsin(np.clip(-n[2], -1, 1)))),
                  roll_deg=float(np.degrees(np.arcsin(np.clip(n[0], -1, 1)))))
    return ground


def adjusted(ground, yaw_deg=0.0, tilt_deg=0.0, height_in=None, cam_y_in=None):
    """The calibration with the camera turned by yaw_deg (positive = the camera
    now points to the robot's right, so the scene shifts left), tilted down by
    tilt_deg more, and/or at a new height / sideways position."""
    n, forward, _, h, cam_x, cam_y = pose(ground)
    t = np.radians(tilt_deg)
    n, forward = np.cos(t) * n - np.sin(t) * forward, np.cos(t) * forward + np.sin(t) * n
    left = np.cross(n, forward)
    y = np.radians(yaw_deg)
    forward = np.cos(y) * forward + np.sin(y) * left
    left = np.cross(n, forward)
    return ground_from_pose(n, forward, left, h if height_in is None else height_in,
                            cam_x, cam_y if cam_y_in is None else cam_y_in, base=ground)


# ------------------------------------------------------------------ road edges

def road_edges(frame, calibration, x_range, y_half=Y_HALF_IN, px_per_in=PX_PER_IN, view=None):
    """Pixels on the road's left and right edges (image coordinates) and the top view.

    The road is everything in view that isn't grass green (yellow dashes count as
    road). In every row of the top view the road run nearest the middle is taken;
    an end counts as an edge only where grass is next to it (not where the
    camera's view ends).
    """
    import cv2
    if view is None:            # pass one in to reuse it (building it is the slow part)
        view = edge_view(calibration, x_range, y_half, px_per_in)
    top = view.render([frame], grid_in=0)
    valid = view.owner == 0
    # The road is the DARK part. Hue can't tell grass from yellow paint (Dec 4 usb
    # photo: grass hue 19-32, dashes 29-30) but brightness can: road ~70, grass
    # ~155, dashes ~240. Threshold between road and grass (Otsu, bright paint left
    # out so it adapts to the light), then fill the dashes, which lie inside the road.
    value = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)[..., 2]
    samples = np.minimum(value[valid], 200).astype(np.uint8).reshape(-1, 1)
    if len(samples) < 100:
        return np.zeros((0, 2)), np.zeros((0, 2)), top
    threshold, _ = cv2.threshold(samples, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark = (valid & (value <= threshold)).astype(np.uint8)
    road = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, int(1.5 * px_per_in)), np.uint8))
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((int(1.5 * px_per_in), 1), np.uint8))
    road = cv2.morphologyEx(road, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    green = valid & ~road            # "grass": anything in view that isn't road
    middle = int(round(y_half * px_per_in))
    left, right = [], []
    min_run = 3 * px_per_in
    for row in range(road.shape[0]):
        cols = np.flatnonzero(road[row])
        if len(cols) < min_run:
            continue
        # Runs of road in this row; take the one nearest the middle.
        breaks = np.flatnonzero(np.diff(cols) > 1)
        starts = np.r_[cols[0], cols[breaks + 1]]
        ends = np.r_[cols[breaks], cols[-1]]
        k = int(np.argmin([0 if s <= middle <= e else min(abs(s - middle), abs(e - middle))
                           for s, e in zip(starts, ends)]))
        start, end = starts[k], ends[k]
        if end - start < min_run:
            continue
        x = view.row_to_x(row + 0.5)
        # Low column = more left (+y). An edge needs grass just beyond it.
        if start >= 3 and green[row, start - 3:start].any() and valid[row, start - 3]:
            left.append((x, view.col_to_y(start)))
        if end + 3 < road.shape[1] and green[row, end + 1:end + 4].any() and valid[row, end + 3]:
            right.append((x, view.col_to_y(end + 1)))
    to_px = lambda pts: (cc.ground_to_image(np.array(pts, np.float64), calibration)
                         if pts else np.zeros((0, 2)))
    left_px, right_px = to_px(left), to_px(right)
    return (left_px[~np.isnan(left_px[:, 0])], right_px[~np.isnan(right_px[:, 0])], top)


def edge_view(calibration, x_range, y_half=Y_HALF_IN, px_per_in=PX_PER_IN):
    return cc.BirdEye([calibration], x_range=x_range, y_range=(-y_half, y_half), px_per_in=px_per_in)


# ------------------------------------------------------------------ alignment

def straight_inliers(pixels, calibration, tolerance_in=0.6, min_span_in=3.0, tries=200, seed=0,
                     max_slope=0.5):
    """The edge points lying on one straight line (RANSAC, in current ground inches).

    Strays - a curve, a cross line, a shadow - are dropped before the fit. Empty if
    no line of at least `min_span_in` (forward) is found.
    """
    if len(pixels) < 2:
        return pixels[:0]
    g = cc.image_to_ground(pixels, calibration).astype(np.float64)
    rng = np.random.default_rng(seed)
    best = np.zeros(len(g), bool)
    for _ in range(tries):
        i, j = rng.choice(len(g), 2, replace=False)
        dx = g[j, 0] - g[i, 0]
        if abs(dx) < 1.0:
            continue
        slope = (g[j, 1] - g[i, 1]) / dx
        if abs(slope) > max_slope:               # 0.5 = ~27 deg off straight ahead: not this road
            continue
        inside = np.abs(g[:, 1] - (g[i, 1] + slope * (g[:, 0] - g[i, 0]))) < tolerance_in
        if inside.sum() > best.sum():
            best = inside
    if best.sum() < 2 or np.ptp(g[best, 0]) < min_span_in:
        return pixels[:0]
    return pixels[best]


def _residuals(params, calibration, left_px, right_px, width_in, free):
    values = dict(zip(free, params))
    ground = adjusted(calibration["ground"], values.get("yaw", 0.0), values.get("tilt", 0.0),
                      values.get("height"), values.get("cam_y"))
    cal = {"lens": calibration["lens"], "ground": ground}
    res = []
    if len(left_px):
        res.append(cc.image_to_ground(left_px, cal)[:, 1] - values["c_left"])
    if len(right_px):
        res.append(cc.image_to_ground(right_px, cal)[:, 1] - values["c_right"])
    weight = np.sqrt(len(left_px) + len(right_px))
    if "height" in free:
        res.append([weight * (values["c_left"] - values["c_right"] - width_in)])
    if "cam_y" in free:
        res.append([weight * (values["c_left"] + values["c_right"]) / 2])
    return np.concatenate(res)


def _solve(start, calibration, left_px, right_px, width_in, free):
    p = np.array(start, np.float64)
    for _ in range(30):
        r = _residuals(p, calibration, left_px, right_px, width_in, free)
        J = np.empty((len(r), len(p)))
        for j in range(len(p)):
            step = np.zeros_like(p)
            step[j] = 1e-4 * max(1.0, abs(p[j]))
            J[:, j] = (_residuals(p + step, calibration, left_px, right_px, width_in, free) - r) / step[j]
        delta = np.linalg.lstsq(J, -r, rcond=None)[0]
        p += delta
        if np.max(np.abs(delta)) < 1e-6:
            break
    return p, _residuals(p, calibration, left_px, right_px, width_in, free)


def align_camera(calibration, left_px, right_px, road_width_in=None, min_points=15):
    """Corrected calibration plus a report, from road-edge pixels of a straight road.

    Both edges seen: yaw, tilt, sideways position and (with the road width known)
    height are corrected. One edge only: yaw only.
    """
    g = calibration["ground"]
    left_px, right_px = straight_inliers(left_px, calibration), straight_inliers(right_px, calibration)
    have_left, have_right = len(left_px) >= min_points, len(right_px) >= min_points
    if not (have_left or have_right):
        return None, {"error": f"road edges not found ({len(left_px)} left, {len(right_px)} right points)"}
    left_px = left_px if have_left else np.zeros((0, 2))
    right_px = right_px if have_right else np.zeros((0, 2))
    if have_left and have_right:
        free = ["yaw", "tilt", "cam_y", "c_left", "c_right"]
        start = [0.0, 0.0, g.get("cam_y_in", 0.0), 6.0, -6.0]
        if road_width_in:
            free.insert(2, "height")
            start.insert(2, g["height_in"])
    else:
        free = ["yaw", "c_left" if have_left else "c_right"]
        start = [0.0, 6.0 if have_left else -6.0]
    # Fit, drop stray edge points (> 0.6 in off the line), fit again.
    p, r = _solve(start, calibration, left_px, right_px, road_width_in, free)
    n_left = len(left_px)
    keep = np.abs(r[:n_left + len(right_px)]) < max(0.6, 3 * np.median(np.abs(r[:n_left + len(right_px)])))
    left_px, right_px = left_px[keep[:n_left]], right_px[keep[n_left:]]
    p, r = _solve(p, calibration, left_px, right_px, road_width_in, free)
    values = dict(zip(free, p))
    ground = adjusted(g, values.get("yaw", 0.0), values.get("tilt", 0.0), values.get("height"),
                      values.get("cam_y"))
    edge_res = r[:len(left_px) + len(right_px)]
    if (abs(values.get("yaw", 0.0)) > 20 or abs(values.get("tilt", 0.0)) > 15
            or ("c_left" in values and "c_right" in values and values["c_left"] <= values["c_right"])
            or np.sqrt(np.mean(edge_res ** 2)) > 0.5):
        return None, {"error": "road edges don't form a straight road"}
    report = {"yaw_deg": float(values.get("yaw", 0.0)), "tilt_deg": float(values.get("tilt", 0.0)),
              "height_in": float(ground["height_in"]),
              "height_pct": float(100 * (ground["height_in"] / g["height_in"] - 1)),
              "cam_y_in": float(ground["cam_y_in"] - g.get("cam_y_in", 0.0)),
              "road_width_in": float(values["c_left"] - values["c_right"])
              if "c_left" in values and "c_right" in values else None,
              "edge_rms_in": float(np.sqrt(np.mean(edge_res ** 2))) if len(edge_res) else None,
              "points": [int(len(left_px)), int(len(right_px))], "edges": "both" if len(free) > 2 else "one"}
    report["moved_a_lot"] = [k for k, limit in LIMITS.items() if abs(report[k]) > limit]
    return {"lens": calibration["lens"], "ground": ground}, report


def draw_edges(top, calibration, left_px, right_px, x_range, y_half=Y_HALF_IN, px_per_in=PX_PER_IN):
    """Top view with the found edge points (red = left, blue = right) and the
    straight road lines the alignment aims for (thin white)."""
    import cv2
    out = top.copy()
    for pts, color in ((left_px, (0, 0, 255)), (right_px, (255, 0, 0))):
        if len(pts):
            for x, y in cc.image_to_ground(pts, calibration):
                col, row = int(round((y_half - y) * px_per_in)), int(round((x_range[1] - x) * px_per_in))
                cv2.circle(out, (col, row), 1, color, -1)
    middle = int(round(y_half * px_per_in))
    cv2.line(out, (middle, 0), (middle, out.shape[0] - 1), (255, 255, 255), 1)
    return out


# ------------------------------------------------------------------ aim (re-aim by hand)

AIM_OK_DEG = 1.0     # within this the camera is "lined up"; check fixes the rest


def aim_advice(report):
    """(text, ok): which way to move the camera by hand, from an align report.

    report yaw > 0: the camera points to the robot's RIGHT of where it was
    calibrated, so turn it LEFT; tilt > 0: it points LOWER, so tilt it UP.
    """
    if report is None or "error" in report:
        return (report or {}).get("error", "no road edges") + " - robot straight on a straight road?", False
    yaw, tilt = report["yaw_deg"], report["tilt_deg"]
    parts = []
    if abs(yaw) >= AIM_OK_DEG:
        parts.append(f"turn {'LEFT' if yaw > 0 else 'RIGHT'} {abs(yaw):.1f} deg")
    if abs(tilt) >= AIM_OK_DEG and report["edges"] == "both":
        parts.append(f"tilt {'UP' if tilt > 0 else 'DOWN'} {abs(tilt):.1f} deg")
    if parts:
        return ", ".join(parts), False
    return f"LINED UP (turn {yaw:+.1f}, tilt {tilt:+.1f} deg)", True


def target_lines(calibration, road_width_in, x_range, ticks_in=(6, 12, 18, 24, 30, 36)):
    """Image polylines where a centered straight road should appear:
    [(points N x 2, kind)] with kind 'edge', 'center' or 'tick' (+ inches label)."""
    xs = np.linspace(x_range[0], x_range[1], 60)
    lines = []
    for y, kind in ((road_width_in / 2, "edge"), (-road_width_in / 2, "edge"), (0.0, "center")):
        lines.append((cc.ground_to_image(np.stack([xs, np.full_like(xs, y)], 1), calibration), kind))
    for x in ticks_in:
        if x_range[0] <= x <= x_range[1]:
            ys = np.linspace(-road_width_in / 2 - 2, road_width_in / 2 + 2, 20)
            lines.append((cc.ground_to_image(np.stack([np.full_like(ys, x), ys], 1), calibration), f"{x:g} in"))
    return lines


def aim_frame(frame, lines, reference=None, left_px=(), right_px=(), ghost=0.4):
    """The live picture with the reference photo faded over it, the target lines
    (cyan edges, yellow center, grey distance ticks) and the edges found now
    (red left, blue right)."""
    import cv2
    out = frame.copy()
    if reference is not None and reference.shape == frame.shape and ghost > 0:
        out = cv2.addWeighted(out, 1 - ghost, reference, ghost, 0)
    for points, kind in lines:
        color = {"edge": (255, 255, 0), "center": (0, 255, 255)}.get(kind, (170, 170, 170))
        ok = ~np.isnan(points[:, 0])
        # Draw each unbroken visible stretch.
        runs = np.split(np.arange(len(points)), np.flatnonzero(np.diff(ok.astype(int)) != 0) + 1)
        for run in runs:
            if len(run) > 1 and ok[run[0]]:
                pts = np.round(points[run]).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [pts], False, color, 2 if kind in ("edge", "center") else 1)
        if kind not in ("edge", "center") and ok.any():
            x, y = np.round(points[ok][-1]).astype(int)
            cv2.putText(out, kind, (min(x + 4, out.shape[1] - 40), y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (220, 220, 220), 1)
    for pts, color in ((left_px, (0, 0, 255)), (right_px, (255, 0, 0))):
        for x, y in np.round(np.asarray(pts, np.float64).reshape(-1, 2)).astype(int):
            cv2.circle(out, (x, y), 2, color, -1)
    return out
