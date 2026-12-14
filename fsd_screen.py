"""Driver-assist style screen (800 x 400) in three equal columns.

  road view     x 0-264     drawn from what the controller knows (lane, cross road, mat,
                            planned path), in perspective from behind the robot; speed
  front camera  x 268-532   sign box drawn on it; while a sign is being read on the
                            approach it grows over the middle and right columns
  info          (under the front camera) phase, next action, centering gauge, numbers
  bird's-eye    x 536-800   both cameras projected onto the floor and stitched (the same
                            top-down view the cross road and mat are measured in), cropped
                            to 16 in each side, with the green lane-center line
A thin candy-cane stripe runs along the top and bottom edges.

Everything here only reads the controller's state: the drawing runs on the display
thread (~3 ms per frame on the Mac) and the vision workers get the raw camera frames.
"""

import math
import time
from pathlib import Path

import cv2
import numpy as np

from annotations import draw as draw_annotations
from course import AXLE_IN, BODY_IN, CROSS_HALF_IN, PHASE_TEXT, fuse_lane

W, H = 800, 400
STRIPE = 7
TOP_Y, BOTTOM_Y = STRIPE, H - STRIPE
GAP = 4
COL = (W - 2 * GAP) // 3                       # 264
ROAD = (0, COL)
MID = (COL + GAP, 2 * COL + GAP)               # 268-532
RIGHT = (2 * COL + 2 * GAP, W)                 # 536-800
PW, PH = ROAD[1] - ROAD[0], BOTTOM_Y - TOP_Y   # road panel 264 x 386
FRONT = (MID[0], MID[1], TOP_Y, TOP_Y + 149)   # 16:9
FRONT_BIG = (MID[0], W, TOP_Y, TOP_Y + 299)    # 532 x 299, 16:9
TOP_HALF_IN = 24.0 * (RIGHT[1] - RIGHT[0]) / PH  # bird's-eye crop keeps the panel's shape

BG = (22, 20, 18)                     # BGR, near black
GROUND = (36, 34, 32)
ROAD_FILL = (72, 66, 62)
EDGE = (205, 205, 205)
DASH = (60, 200, 235)                 # yellow
PATH = (255, 150, 40)                 # blue
GREEN, RED, GOLD, BLUE, GREY = (90, 220, 90), (70, 70, 235), (40, 200, 255), (255, 170, 60), (165, 165, 165)
ORANGE = (40, 170, 240)
FONT, BOLD = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX
ROAD_HALF = 6.0
CAR_RIBBON = False                    # drawn car only: a red gift ribbon and bow (Christmas)
CAR_IMAGE = Path(__file__).with_name("assets") / "car_candy_cane.png"   # rear view, transparent
                                      # background; the drawn car is used if it is missing
CAR_SCALE = 0.72                      # picture width / the robot's width on screen

# Gentle perspective from a virtual camera far behind and above the robot (robot frame:
# x inches ahead of the bumper, y inches left). Depth z = x + CAM_BACK; row = BUMPER_ROW + K/z - K/CAM_BACK.
# The robot's rear sits at row ~365 of the panel, its bumper at ~293 and 48 in ahead at
# ~110: the road ahead gets most of the panel and narrows a little with distance.
CAM_BACK = 181.0
K = 155450.0
F = 1791.0                            # 12 in road = 119 px wide at the bumper
V = 0.55                              # height in inches -> rows, relative to F / z
BUMPER_ROW = 293.0
REAR_ROW = BUMPER_ROW + K / (CAM_BACK - BODY_IN) - K / CAM_BACK   # zoom keeps the car's rear here
ZOOM_OUT = 0.55                       # near an intersection and through a turn the view zooms
                                      # out (about the bumper) so the new road stays on screen
_zoom = 1.0                           # current zoom, set per frame by road_view


def _stripe(width, height):
    """Candy-cane band: red and white diagonal stripes."""
    band = np.full((height, width, 3), 255, np.uint8)
    cols = np.arange(width)[None, :] + np.arange(height)[:, None]
    band[(cols // 9) % 2 == 0] = (45, 40, 205)
    return band


STRIPE_BAND = _stripe(W, STRIPE)


def _text(img, text, org, color, scale=0.5, font=FONT, thick=1):
    """Text with a dark edge (same stroke shifted 1 px: a thicker stroke would also
    space the letters wider, and the edge would drift off the text)."""
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (2, 2)):
        cv2.putText(img, text, (x + dx, y + dy), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)


def _fit_text(img, text, org, max_w, color, scale, font=BOLD, thick=2, min_scale=0.62):
    """Big text that fits max_w: smaller if needed, two lines if still too long.
    Returns the y of the last line."""
    x, y = org
    s = scale
    while s > min_scale and cv2.getTextSize(text, font, s, thick)[0][0] > max_w:
        s -= 0.05
    if cv2.getTextSize(text, font, s, thick)[0][0] <= max_w or " " not in text:
        _text(img, text, (x, y), color, s, font, thick)
        return y
    words = text.split()
    cut = max(1, len(words) // 2)
    first, second = " ".join(words[:cut]), " ".join(words[cut:])
    s = scale
    while s > 0.5 and max(cv2.getTextSize(t, font, s, thick)[0][0] for t in (first, second)) > max_w:
        s -= 0.05
    step = int(cv2.getTextSize(first, font, s, thick)[0][1] * 1.45)
    _text(img, first, (x, y), color, s, font, thick)
    _text(img, second, (x, y + step), color, s, font, thick)
    return y + step


def _project(x, y, h=0.0):
    """Robot frame (h inches above the floor) -> road-panel pixel (None behind the camera)."""
    z = x + CAM_BACK
    if z < 60:
        return None
    return (PW / 2 - _zoom * F * y / z,
            REAR_ROW + _zoom * (K / z - K / (CAM_BACK - BODY_IN) - V * F * h / z))


class Pose:
    """Road frame (s along the road, l left of its center) -> robot frame."""

    def __init__(self, center_in, rel_deg):
        self.c = center_in                     # road center left of the bumper
        self.phi = math.radians(-rel_deg)      # robot axis in the road frame, left positive

    def robot(self, s, l):
        ds, dl = s, l + self.c                 # the bumper is at l = -c
        cp, sp = math.cos(self.phi), math.sin(self.phi)
        return ds * cp + dl * sp, -ds * sp + dl * cp

    def px(self, s, l):
        p = _project(*self.robot(s, l))
        return None if p is None else (int(round(p[0])), int(round(p[1])))


def _poly(img, pose, pts, color):
    """Fill a road-frame polygon (sampled densely so the perspective stays right)."""
    dense = []
    for (s0, l0), (s1, l1) in zip(pts, pts[1:] + pts[:1]):
        n = max(1, int(math.hypot(s1 - s0, l1 - l0) / 3))
        for k in range(n):
            p = pose.px(s0 + (s1 - s0) * k / n, l0 + (l1 - l0) * k / n)
            if p is not None:
                dense.append(p)
    if len(dense) >= 3:
        cv2.fillPoly(img, [np.array(dense, np.int32)], color, cv2.LINE_AA)


def _polyline(img, pose, pts, color, thick=2, dashed=False):
    prev = None
    for k, (s, l) in enumerate(pts):
        p = pose.px(s, l)
        if p is not None and prev is not None and (not dashed or k % 2):
            cv2.line(img, prev, p, color, thick, cv2.LINE_AA)
        prev = p


def _road_state(course, road, heading):
    """(center_in, rel_deg, source): where the road is, relative to the robot."""
    lane = course.lane if course else None
    rel = lane.heading_rel(heading) if lane else None
    center = lane.predict(heading) if lane and rel is not None and lane.axle_in is not None else None
    if center is not None:
        return center, rel, "model"
    seen = fuse_lane((road or {}).get("lane_usb"), (road or {}).get("lane_front"))
    if seen is not None:
        return seen["center_in"], seen["heading_deg"], seen["source"]
    return 0.0, rel or 0.0, None


def _smoothed(course, center, rel):
    """Half-and-half with the last drawing, so the road doesn't twitch with every reading
    (not while turning: then the IMU heading is exact and the road must keep up)."""
    if course is None:
        return center, rel
    last = getattr(course, "_screen_smooth", None)
    if last is None or course.state in ("turning", "curving") or abs(rel - last[1]) > 20:
        course._screen_smooth = (center, rel)
        return center, rel
    out = (0.5 * center + 0.5 * last[0], 0.5 * rel + 0.5 * last[1])
    course._screen_smooth = out
    return out


def _turn_side(course):
    action = (course.action or "") if course else ""
    if action in ("LEFT", "CURVE_LEFT"):
        return 1.0
    if action in ("RIGHT", "CURVE_RIGHT"):
        return -1.0
    return 0.0


def _speed_in_s(course):
    if course is None or len(course.distances) < 2:
        return 0.0
    t1, d1 = course.distances[-1]
    t0, d0 = next(((t, d) for t, d in course.distances if t1 - t <= 0.6), course.distances[0])
    return (d1 - d0) / (t1 - t0) if t1 > t0 else 0.0


def _update_zoom(course, D):
    global _zoom
    near = course is not None and (course.state in ("turning", "curving")
                                   or (D is not None and D < 14 and _turn_side(course)))
    target = ZOOM_OUT if near else 1.0
    last = getattr(course, "_screen_zoom", 1.0) if course is not None else 1.0
    _zoom = round(last + 0.25 * (target - last), 3)
    if abs(_zoom - target) < 0.01:
        _zoom = target
    if course is not None:
        course._screen_zoom = _zoom


def road_view(course, road, heading, sign_label):
    panel = np.empty((PH, PW, 3), np.uint8)
    panel[:] = GROUND
    fade = np.linspace(0, 1, 60)[:, None, None]
    panel[:60] = (np.array(BG) * (1 - fade) + np.array(GROUND) * fade).astype(np.uint8)

    center, rel, source = _road_state(course, road, heading)
    center, rel = _smoothed(course, center, rel)
    pose = Pose(center, rel)
    D = _cross_distance(course, rel)
    _update_zoom(course, D)
    E = course.mat.distance(course.odo) if course else None
    inter = (course.inter or {}) if course else {}
    corner = inter.get("corner")
    side = _turn_side(course)
    # During a turn the controller keeps the old road (and the cross road) until the turn
    # is done, so the drawing keeps them and the world rotates around the robot.
    far = 90.0 / _zoom                    # zoomed out: draw further ahead
    road_end = D + CROSS_HALF_IN if (D is not None and corner) else far
    if E is not None:
        road_end = min(road_end, E + 2)

    _poly(panel, pose, [(-25, ROAD_HALF), (road_end, ROAD_HALF), (road_end, -ROAD_HALF), (-25, -ROAD_HALF)],
          ROAD_FILL)
    branches = _branches(course, side) if D is not None else None
    if D is not None and -40 < D < far:
        if corner:
            sides = [side]
        else:
            left, right = branches if branches else (True, True)
            sides = [s for s, seen in ((1.0, left), (-1.0, right)) if seen] or [1.0, -1.0]
        for sd in sides:
            arm = int(far)
            _poly(panel, pose, [(D - CROSS_HALF_IN, sd * ROAD_HALF), (D - CROSS_HALF_IN, sd * arm),
                                (D + CROSS_HALF_IN, sd * arm), (D + CROSS_HALF_IN, sd * ROAD_HALF)], ROAD_FILL)
            for edge in (D - CROSS_HALF_IN, D + CROSS_HALF_IN):
                _polyline(panel, pose, [(edge, sd * (ROAD_HALF + k)) for k in range(0, arm - 4, 2)], EDGE, 2)
            _polyline(panel, pose, [(D, sd * (ROAD_HALF + 1 + k)) for k in range(0, arm - 6, 2)], DASH, 2,
                      dashed=True)
        zone = None
        if (course.action or "") == "PAUSE":
            zone = ((D - 16.0, D - CROSS_HALF_IN), ORANGE)
        elif side and not corner:
            zone = ((D - 4.0 - BODY_IN, D + CROSS_HALF_IN), BLUE)
        if zone:
            overlay = panel.copy()
            (s0, s1), color = zone
            _poly(overlay, pose, [(s0, ROAD_HALF), (s1, ROAD_HALF), (s1, -ROAD_HALF), (s0, -ROAD_HALF)], color)
            cv2.addWeighted(overlay, 0.35, panel, 0.65, 0, dst=panel)
    for l in (ROAD_HALF, -ROAD_HALF):
        sd = 1.0 if l > 0 else -1.0
        pts = [(s, l) for s in np.arange(-25, road_end, 2.0)]
        if D is not None and not corner:          # edges open where the cross road meets
            open_side = branches[0 if sd > 0 else 1] if branches else True
            if open_side:
                _polyline(panel, pose, [p for p in pts if p[0] <= D - CROSS_HALF_IN], EDGE, 2)
                _polyline(panel, pose, [p for p in pts if p[0] >= D + CROSS_HALF_IN], EDGE, 2)
                continue
        if D is not None and corner and sd == side:
            pts = [p for p in pts if p[0] <= D - CROSS_HALF_IN]
        _polyline(panel, pose, pts, EDGE, 2)
    dash_end = road_end if not corner else D
    _polyline(panel, pose, [(s, 0.0) for s in np.arange(-25, dash_end, 2.5)], DASH, 2, dashed=True)

    if E is not None and -30 < E < far:            # end mat, checkered finish line
        _poly(panel, pose, [(E, 14), (E + 40, 14), (E + 40, -14), (E, -14)], (12, 12, 12))
        for k in range(-7, 7):
            for row in range(2):
                if (k + row) % 2:
                    _poly(panel, pose, [(E + 2 * row, 2 * k), (E + 2 * row + 2, 2 * k),
                                        (E + 2 * row + 2, 2 * k + 2), (E + 2 * row, 2 * k + 2)], (240, 240, 240))

    path = _planned_path(course, pose, D, side, road_end)
    if path:
        _ribbon(panel, pose, path)
    if sign_label and D is not None and -10 < D < far:
        p = pose.px(D - CROSS_HALF_IN - 3, -ROAD_HALF - 4)
        if p is not None:
            _sign_icon(panel, (p[0], p[1] - 16), sign_label, 11)

    _paste_car(panel)
    speed = _speed_in_s(course)
    _text(panel, f"{speed:.1f}", (12, 40), (255, 255, 255), 1.15, BOLD, 2)
    _text(panel, "in/s", (14, 58), GREY, 0.42)
    if source == "front":
        _text(panel, "front camera only", (10, PH - 10), (0, 200, 255), 0.42)
    return panel


def _branches(course, side):
    """(left, right) cross-road arms: seen on at least 30% of the approach readings (the
    latest reading alone flips while the robot pivots and the cameras look sideways),
    plus the arm the robot is turning onto."""
    n, left, right = (course.inter or {}).get("sides", (0, 0, 0))
    if n >= 3:
        out = [left >= 0.3 * n, right >= 0.3 * n]
    elif course.branches:
        out = list(course.branches)
    else:
        return None
    if side:
        out[0 if side > 0 else 1] = True
    return tuple(out)


class _Along:
    """Where the robot is along the road (for the drawing only). The controller's cross
    distance follows the odometer, which during an arc or a pivot is not distance along
    the old road (and it can drop out once the cross line is under the robot): this keeps
    the intersection where it was while the robot turns."""

    def __init__(self, odo):
        self.odo, self.axle_s, self.cross_s = odo, 0.0, None


def _cross_distance(course, rel):
    if course is None or course.inter is None or course.inter.get("turned_at") is not None:
        if course is not None:
            course._screen_along = None
        return None              # no intersection, or the turn is done: on the new road
    along = getattr(course, "_screen_along", None)
    odo = course.odo.distance
    if along is None:
        along = course._screen_along = _Along(odo)
    cos_rel = math.cos(math.radians(rel or 0.0))
    along.axle_s += (odo - along.odo) * cos_rel     # the drive axle moves with the odometer
    along.odo = odo
    bumper_s = along.axle_s + AXLE_IN * cos_rel      # the bumper swings around the axle
    D = course.D
    if D is not None and course.state not in ("turning", "curving"):
        along.cross_s = bumper_s + D
    return None if along.cross_s is None else along.cross_s - bumper_s


def _planned_path(course, pose, D, side, road_end):
    """Road-frame points the robot is about to drive: back to the center line, along it,
    and around the corner for a turn."""
    if course is None or course.state in ("idle", "stopped", "complete"):
        return None
    l_b = -pose.c                                      # the bumper in the road frame
    turning = side and D is not None and course.state != "pausing"
    end = D if turning else road_end
    pts, s = [], 0.0
    while s <= end:
        a = min(1.0, s / 18.0)
        pts.append((s, l_b * (1 - (3 * a * a - 2 * a * a * a))))   # smooth step to the center
        s += 2.0
    if turning:
        r = 8.0
        s_start = D - r
        pts = [p for p in pts if p[0] <= s_start]
        for k in range(1, 10):
            a = math.radians(90 * k / 9)
            pts.append((s_start + r * math.sin(a), side * r * (1 - math.cos(a))))
        for k in range(1, 12):
            pts.append((D, side * (r + 3 * k)))
    return pts


def _ribbon(img, pose, pts, half=3.2):
    """A flat translucent ribbon along pts (road frame)."""
    left, right = [], []
    for k, (s, l) in enumerate(pts):
        s2, l2 = pts[min(k + 1, len(pts) - 1)]
        s1, l1 = pts[max(k - 1, 0)]
        ds, dl = s2 - s1, l2 - l1
        n = math.hypot(ds, dl) or 1.0
        nx, ny = -dl / n, ds / n
        left.append((s + nx * half, l + ny * half))
        right.append((s - nx * half, l - ny * half))
    overlay = img.copy()
    for k in range(len(pts) - 1):
        _poly(overlay, pose, [left[k], left[k + 1], right[k + 1], right[k]], PATH)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)


# ------------------------------------------------------------------ the car
_CAR = {}


def _toon(img):
    """Cartoon look for the car picture (BGRA): bold flat colors (candy red, white, dark
    glass, black trim), fine details (reflections, thin stripes) washed out, and a shine
    on the rear window."""
    bgr = img[..., :3]
    small = cv2.resize(bgr, (bgr.shape[1] // 3, bgr.shape[0] // 3), interpolation=cv2.INTER_AREA)
    for _ in range(5):
        small = cv2.bilateralFilter(small, 9, 60, 9)
    small = cv2.medianBlur(small, 7)
    flat = cv2.resize(small, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    data = flat.reshape(-1, 3).astype(np.float32)
    mask = img[..., 3].reshape(-1) > 128
    _, labels, centers = cv2.kmeans(data[mask], 4, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                    3, cv2.KMEANS_PP_CENTERS)
    out = data.copy()
    pal = []
    for b, g, r in centers:                              # punchy cartoon palette
        if r > 1.4 * max(b, g) and r > 90:
            pal.append((45, 40, 215))                    # candy red
        elif min(b, g, r) > 150:
            pal.append((245, 245, 248))                  # white
        elif max(b, g, r) < 60:
            pal.append((40, 32, 30))                     # glass / trim
        else:
            pal.append(tuple(np.clip(np.array((b, g, r)) * 1.1, 0, 255)))
    pal = np.array(pal, np.float32)
    out[mask] = pal[labels.ravel()]
    flat = cv2.medianBlur(out.reshape(bgr.shape).astype(np.uint8), 9)
    # shine: two light streaks across the largest dark area in the upper half (rear window)
    dark = ((flat.max(axis=2) < 70) & (img[..., 3] > 128)).astype(np.uint8)
    dark[flat.shape[0] // 2:] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h = stats[k, :4]
        win = (lab == k).astype(np.uint8)
        shine = np.zeros_like(win)
        for off, th in ((0.18, 0.09), (0.34, 0.04)):
            x0 = int(x + w * off)
            cv2.line(shine, (x0, y + h), (x0 + int(w * 0.25), y), 1, max(2, int(w * th)))
        flat[(shine > 0) & (win > 0)] = (95, 85, 82)
    # cartoon tail lights where the picture has them (fractions of the cropped car)
    hh, ww = flat.shape[:2]
    glow = np.zeros((hh, ww), np.float32)
    for mirror in (False, True):
        pts = [(0.05, 0.555), (0.12, 0.515), (0.30, 0.53), (0.31, 0.575), (0.17, 0.60), (0.06, 0.60)]
        if mirror:
            pts = [(1 - x, y) for x, y in pts]
        poly = np.array([(int(x * ww), int(y * hh)) for x, y in pts], np.int32)
        cv2.fillPoly(glow, [poly], 1.0, cv2.LINE_AA)
        cv2.fillPoly(flat, [poly], (40, 30, 200), cv2.LINE_AA)
        cv2.polylines(flat, [poly], True, (30, 22, 28), max(3, ww // 70), cv2.LINE_AA)
        core = poly.astype(np.float32)
        center = core.mean(axis=0)
        core = (center + (core - center) * np.array([0.82, 0.45])).astype(np.int32)
        cv2.fillPoly(flat, [core], (200, 205, 255), cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), max(2, ww // 60))[..., None]
    flat = np.clip(flat + glow * np.array((10, 10, 120)), 0, 255).astype(np.uint8)
    return np.dstack([flat, img[..., 3]])


def _image_car(zoom):
    """The car picture, as wide as the robot's rear on screen, its wheels on the robot's
    rear, with a soft shadow under it. None if the picture can't be read."""
    img = cv2.imread(str(CAR_IMAGE), cv2.IMREAD_UNCHANGED) if CAR_IMAGE.exists() else None
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return None
    ys, xs = np.nonzero(img[..., 3] > 10)
    img = _toon_cached(img[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    left, right = _project(-BODY_IN, 6.2), _project(-BODY_IN, -6.2)   # mirrors stick out a little
    w = max(8, int(round((right[0] - left[0]) * CAR_SCALE)))
    h = max(8, int(round(img.shape[0] * w / img.shape[1])))
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    # thick dark cartoon outline around the silhouette
    edge = (small[..., 3] > 100).astype(np.uint8) * 255
    ring = cv2.dilate(edge, np.ones((3, 3), np.uint8), iterations=2)
    outline = (ring > 0) & (edge == 0)
    small[outline, :3] = (25, 20, 30)
    small[outline, 3] = 255
    pad = 12
    color = np.zeros((h + 2 * pad, w + 2 * pad, 3), np.float32)
    alpha = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
    shadow = np.zeros_like(alpha)
    cv2.ellipse(shadow, (pad + w // 2, pad + h - 3), (int(w * 0.5), max(4, h // 9)), 0, 0, 360, 0.75, -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 4)
    a = small[..., 3].astype(np.float32) / 255.0
    color[pad:pad + h, pad:pad + w] = small[..., :3]
    alpha[:] = shadow
    alpha[pad:pad + h, pad:pad + w] = np.maximum(a, shadow[pad:pad + h, pad:pad + w] * (1 - a))
    color[pad:pad + h, pad:pad + w] *= (a / np.maximum(alpha[pad:pad + h, pad:pad + w], 1e-3))[..., None]
    x0 = int(round(PW / 2 - w / 2)) - pad
    y0 = int(round(left[1] + 4 * zoom - h)) - pad          # wheels just below the rear row
    return x0, y0, color, alpha[..., None]


_TOON = {}


def _toon_cached(img):
    if "car" not in _TOON:
        _TOON["car"] = _toon(img)
    return _TOON["car"]


def _car_sprite(ribbon, zoom):
    """The robot as a small car seen from behind and above: soft shadow, wheels, body,
    rear glass, roof, windshield, light bar. Drawn 4x larger and shrunk (smooth edges),
    once: the car never moves on the screen, the world moves around it."""
    key = (ribbon, zoom)
    if key in _CAR:
        return _CAR[key]
    picture = _image_car(zoom)
    if picture is not None:
        _CAR[key] = picture
        return picture
    S = 4
    hw, shoulder, roof_h = 5.0, 3.0, 5.6
    pts = {}

    def P(x, y, h=0.0):
        p = _project(x, y, h)
        pts.setdefault("all", []).append(p)
        return p

    rear, front = -BODY_IN, -0.3
    shapes = []                                   # (points, color) in panel pixels, in draw order
    wheels = []
    for x0, x1 in ((-13.2, -9.6), (-4.2, -0.9)):
        for sd in (1, -1):
            y0, y1 = sd * (hw - 0.4), sd * (hw + 0.7)
            wheels.append([P(x0, y0, 0), P(x1, y0, 0), P(x1, y1, 0), P(x0, y1, 0),
                           P(x0, y1, 2.2), P(x0, y0, 2.2)])
    rear_face = [P(rear, hw - 0.8, 0.4), P(rear, -hw + 0.8, 0.4), P(rear, -hw, shoulder - 0.6),
                 P(rear, -hw + 0.4, shoulder), P(rear, hw - 0.4, shoulder), P(rear, hw, shoulder - 0.6)]
    top = [P(rear, hw - 0.4, shoulder), P(rear + 0.8, hw, shoulder), P(front - 1.6, hw - 0.3, shoulder),
           P(front, hw - 1.6, shoulder), P(front, -hw + 1.6, shoulder), P(front - 1.6, -hw + 0.3, shoulder),
           P(rear + 0.8, -hw, shoulder), P(rear, -hw + 0.4, shoulder)]
    # one smooth glass canopy, like a glass-roof car: rear glass, roof, windshield
    rear_glass = [P(rear + 2.2, hw - 1.0, shoulder), P(rear + 2.2, -hw + 1.0, shoulder),
                  P(-10.4, -hw + 1.9, roof_h), P(-10.4, hw - 1.9, roof_h)]
    roof = [P(-10.4, hw - 1.9, roof_h), P(-10.4, -hw + 1.9, roof_h), P(-5.6, -hw + 2.0, roof_h),
            P(-5.6, hw - 2.0, roof_h)]
    windshield = [P(-5.6, hw - 2.0, roof_h), P(-5.6, -hw + 2.0, roof_h), P(-3.0, -hw + 1.0, shoulder),
                  P(-3.0, hw - 1.0, shoulder)]
    light = [P(rear, hw - 0.5, shoulder - 0.7), P(rear, -hw + 0.5, shoulder - 0.7),
             P(rear, -hw + 0.5, shoulder - 1.05), P(rear, hw - 0.5, shoulder - 1.05)]
    shapes += [(w, (28, 28, 28)) for w in wheels]
    shapes += [(rear_face, (172, 172, 176)), (top, (238, 238, 240)), (rear_glass, (58, 50, 46)),
               (roof, (78, 70, 66)), (windshield, (66, 58, 54)), (light, (50, 50, 230))]
    if ribbon:
        shapes += [([P(rear, 0.7, 0.4), P(rear, -0.7, 0.4), P(rear, -0.7, shoulder), P(rear, 0.7, shoulder)], (40, 30, 200)),
                   ([P(rear, 0.7, shoulder), P(rear, -0.7, shoulder), P(front, -0.7, shoulder), P(front, 0.7, shoulder)], (40, 30, 200)),
                   ([P(-11.2, 0.7, roof_h), P(-11.2, -0.7, roof_h), P(-5.0, -0.7, roof_h), P(-5.0, 0.7, roof_h)], (40, 30, 200)),
                   ([P(-8.6, hw - 0.2, shoulder), P(-8.6, -hw + 0.2, shoulder), P(-7.4, -hw + 0.2, shoulder),
                     P(-7.4, hw - 0.2, shoulder)], (40, 30, 200))]

    allp = np.array(pts["all"])
    x0, y0 = np.floor(allp.min(axis=0)) - 20
    x1, y1 = np.ceil(allp.max(axis=0)) + 20
    w, h = int(x1 - x0), int(y1 - y0)
    color = np.zeros((h * S, w * S, 3), np.uint8)
    alpha = np.zeros((h * S, w * S), np.uint8)
    to = lambda poly: np.array([[(px - x0) * S, (py - y0) * S] for px, py in poly], np.int32)
    # soft shadow under the car
    foot = to([_project(rear - 1.5, hw + 1.5), _project(front + 1.5, hw + 1.0),
               _project(front + 1.5, -hw - 1.0), _project(rear - 1.5, -hw - 1.5)])
    shadow = np.zeros_like(alpha)
    cv2.fillPoly(shadow, [foot], 100, cv2.LINE_AA)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 4 * S)
    alpha = np.maximum(alpha, shadow)
    for poly, c in shapes:
        cv2.fillPoly(color, [to(poly)], c, cv2.LINE_AA)
        cv2.fillPoly(alpha, [to(poly)], 255, cv2.LINE_AA)
    # rim light along the top edge and a soft glow from the light bar
    cv2.polylines(color, [to(top)], True, (255, 255, 255), S, cv2.LINE_AA)
    cv2.line(color, *[tuple(int(v) for v in q) for q in to([_project(-10.2, 0.6, roof_h), _project(-5.8, 0.4, roof_h)])],
             (150, 140, 135), S, cv2.LINE_AA)                 # glass highlight
    glow = np.zeros_like(alpha)
    cv2.fillPoly(glow, [to(light)], 255, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 3 * S)
    color = np.where(glow[..., None] > 0, np.maximum(color, (glow[..., None] / 255.0 * np.array((60, 60, 255))).astype(np.uint8)), color)
    if ribbon:                                     # bow on the roof
        cx, cy = to([_project(-8.0, 0.0, roof_h)])[0]
        cy -= 6 * S
        for dx in (-1, 1):                         # two loops and two tails
            for img_, c in ((color, (45, 35, 215)), (alpha, 255)):
                cv2.ellipse(img_, (int(cx + dx * 9 * S), int(cy)), (10 * S, 6 * S), dx * 20, 0, 360, c, -1, cv2.LINE_AA)
                tail = np.array([[cx + dx * 2 * S, cy + 2 * S], [cx + dx * 10 * S, cy + 14 * S],
                                 [cx + dx * 5 * S, cy + 15 * S]], np.int32)
                cv2.fillPoly(img_, [tail], c, cv2.LINE_AA)
            cv2.ellipse(color, (int(cx + dx * 9 * S), int(cy)), (5 * S, 2 * S), dx * 20, 0, 360, (25, 15, 150), -1,
                        cv2.LINE_AA)
        cv2.circle(color, (int(cx), int(cy)), 4 * S, (30, 20, 180), -1, cv2.LINE_AA)
        cv2.circle(alpha, (int(cx), int(cy)), 4 * S, 255, -1, cv2.LINE_AA)
    color = cv2.resize(color, (w, h), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0
    shadow_only = (color.sum(axis=2) == 0)[..., None]
    color = np.where(shadow_only, 0, color)        # shadow: darken, not color
    _CAR[key] = (int(x0), int(y0), color.astype(np.float32), alpha)
    return _CAR[key]


def _paste_car(panel):
    global _zoom
    zoom = round(_zoom * 20) / 20                  # sprites cached in 0.05 steps
    _zoom, keep = zoom, _zoom
    x0, y0, color, alpha = _car_sprite(CAR_RIBBON, zoom)
    _zoom = keep
    h, w = alpha.shape[:2]
    ys, xs = max(0, y0), max(0, x0)
    ye, xe = min(panel.shape[0], y0 + h), min(panel.shape[1], x0 + w)
    a = alpha[ys - y0:ye - y0, xs - x0:xe - x0]
    c = color[ys - y0:ye - y0, xs - x0:xe - x0]
    region = panel[ys:ye, xs:xe].astype(np.float32)
    panel[ys:ye, xs:xe] = (region * (1 - a) + c * a).astype(np.uint8)


def _sign_icon(img, center, label, r):
    """Round road-sign icon: arrow for LEFT/RIGHT/STRAIGHT, bars for PAUSE."""
    x, y = center
    cv2.circle(img, (x, y), r + 2, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), r, (245, 245, 245), -1, cv2.LINE_AA)
    k = r * 0.6
    color = (30, 30, 30)
    if label == "LEFT":
        cv2.arrowedLine(img, (int(x + k), y), (int(x - k), y), color, 2, cv2.LINE_AA, tipLength=0.5)
    elif label == "RIGHT":
        cv2.arrowedLine(img, (int(x - k), y), (int(x + k), y), color, 2, cv2.LINE_AA, tipLength=0.5)
    elif label == "STRAIGHT":
        cv2.arrowedLine(img, (x, int(y + k)), (x, int(y - k)), color, 2, cv2.LINE_AA, tipLength=0.5)
    elif label == "PAUSE":
        for dx in (-r * 0.3, r * 0.3):
            cv2.line(img, (int(x + dx), int(y - k)), (int(x + dx), int(y + k)), color, 2, cv2.LINE_AA)


# ------------------------------------------------------------------ bird's-eye
def _annotate_top(top, course, road):
    """Top-down view (48 in ahead, 24 in each side) at any square size: robot centerline,
    lane center (green; orange when the front camera alone sees it), cross road, end mat."""
    scale = top.shape[0] / 48.0
    to_px = lambda x, y: (int(round((24 - y) * scale)), int(round((48 - x) * scale)))
    cv2.line(top, to_px(0, 0), to_px(48, 0), (150, 150, 150), 1, cv2.LINE_AA)
    lane = fuse_lane((road or {}).get("lane_usb"), (road or {}).get("lane_front"))
    if lane is not None:
        slope = math.tan(math.radians(lane["heading_deg"]))
        y0 = lane["center_in"]
        color = (0, 255, 0) if lane["source"] != "front" else (0, 200, 255)
        cv2.line(top, to_px(0, y0), to_px(40, y0 + 40 * slope), color, 3, cv2.LINE_AA)
    if course is not None:
        D = course.D
        if D is not None and -2 < D < 48:
            cv2.line(top, to_px(D, -24), to_px(D, 24), (255, 255, 0), 2, cv2.LINE_AA)
        E = course.mat.distance(course.odo)
        if E is not None and -2 < E < 48:
            cv2.line(top, to_px(E, -24), to_px(E, 24), (255, 0, 255), 2, cv2.LINE_AA)
    return top


def _header(img, text, org=(8, 6)):
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.4, 1)
    x, y = org
    overlay = img[y:y + th + 10, x:x + tw + 12]
    overlay[:] = (overlay * 0.35).astype(np.uint8)
    cv2.putText(img, text, (x + 6, y + th + 4), FONT, 0.4, (235, 235, 235), 1, cv2.LINE_AA)


def _top_panel(road, course):
    w, h = RIGHT[1] - RIGHT[0], PH
    top = (road or {}).get("top")
    if top is None:
        panel = np.full((h, w, 3), 30, np.uint8)
        _header(panel, "BIRD'S-EYE  -  BOTH CAMERAS")
        _text(panel, "no image", (10, h // 2), GREY, 0.5)
        return panel
    big = _annotate_top(cv2.resize(top, (h, h), interpolation=cv2.INTER_LINEAR), course, road)
    x0 = int(round((24 - TOP_HALF_IN) / 48 * h))
    panel = cv2.resize(big[:, x0:x0 + w], (w, h))
    _header(panel, "BIRD'S-EYE  -  BOTH CAMERAS")
    lane = fuse_lane((road or {}).get("lane_usb"), (road or {}).get("lane_front"))
    if lane is not None:
        c = lane["center_in"]
        _text(panel, "centered" if abs(c) < 0.25 else f"{abs(c):.1f} in {'right' if c > 0 else 'left'} of center",
              (10, h - 12), GREEN, 0.5)
    return panel


# ------------------------------------------------------------------ info
def _phase_style(course):
    if course is None:
        return "", GREY
    phase = course.phase or ""
    text = PHASE_TEXT.get(phase, phase).upper()
    if phase == "read" and (course.inter or {}).get("corner"):
        text = "CURVE AHEAD"
    color = {"stopped": RED, "complete": GOLD, "pausing": ORANGE, "turning": BLUE, "turn_zone": BLUE,
             "curving": BLUE, "wait_sign": GOLD}.get(phase, GREEN)
    return text, color


def _gauge(img, x, y, w, center_in):
    """Centering gauge, +-3 in: where the robot is relative to the road center."""
    cv2.line(img, (x, y), (x + w, y), (85, 85, 85), 4, cv2.LINE_AA)
    mid = x + w // 2
    for k in (-2, -1, 1, 2):
        xx = int(mid + k * w / 6)
        cv2.line(img, (xx, y - 4), (xx, y + 4), (120, 120, 120), 1, cv2.LINE_AA)
    cv2.line(img, (mid, y - 9), (mid, y + 9), (230, 230, 230), 2, cv2.LINE_AA)
    _text(img, "L", (x - 2, y - 12), GREY, 0.4)
    _text(img, "R", (x + w - 8, y - 12), GREY, 0.4)
    if center_in is None:
        _text(img, "lane --", (x, y + 26), GREY, 0.45)
        return
    # center_in + = road center left of the robot: the robot is right of center
    px = int(mid + max(-3.0, min(3.0, center_in)) * w / 6)
    ok = abs(center_in) < 0.5
    color = GREEN if ok else GOLD
    cv2.circle(img, (px, y), 8, color, -1, cv2.LINE_AA)
    side = "right" if center_in > 0 else "left"
    _text(img, "CENTERED" if ok else f"{abs(center_in):.1f} in {side} of center", (x, y + 26), color, 0.48)


ACTION_TEXT = {"LEFT": "TURN LEFT", "RIGHT": "TURN RIGHT", "STRAIGHT": "GO STRAIGHT", "PAUSE": "PAUSE 4 s",
               "STRAIGHT_AFTER_PAUSE": "GO STRAIGHT", "CURVE_LEFT": "CURVE LEFT", "CURVE_RIGHT": "CURVE RIGHT"}


def render(front, road, sign, course, mode_name, heading, applied, message="", lost=(), sign_mode=True):
    """The whole 800 x 400 screen. front: front camera frame (BGR) or None; road: road
    worker result; sign: sign worker result; course: the Course."""
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:] = BG
    sign = sign if sign_mode else None
    label = (sign or {}).get("label")
    canvas[TOP_Y:BOTTOM_Y, ROAD[0]:ROAD[1]] = road_view(course, road, heading, label)

    phase = course.phase if course else None
    big = bool(sign_mode and label and phase in ("read", "lane") and course and course.D is not None
               and course.D > 16 and course.state == "driving")
    x0, x1, y0, y1 = FRONT_BIG if big else FRONT
    if not big:
        canvas[TOP_Y:BOTTOM_Y, RIGHT[0]:RIGHT[1]] = _top_panel(road, course)
    if front is not None:
        shown = draw_annotations(front.copy(), (sign or {}).get("annotations", []), "front")
        canvas[y0:y1, x0:x1] = cv2.resize(shown, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    else:
        canvas[y0:y1, x0:x1] = 30
    _header(canvas, "FRONT CAMERA", (x0 + 6, y0 + 6))
    if label:
        scale = 0.7 if big else 0.5
        tag = f"{label} SIGN"
        (tw, th), _ = cv2.getTextSize(tag, BOLD, scale, 1)
        r = 11 if big else 9
        bx1 = x1 - 6
        bx0 = bx1 - tw - 2 * r - 22
        cv2.rectangle(canvas, (bx0, y0 + 6), (bx1, y0 + th + 22), (20, 20, 20), -1)
        _sign_icon(canvas, (bx0 + r + 6, y0 + 14 + th // 2), label, r)
        _text(canvas, tag, (bx0 + 2 * r + 14, y0 + th + 14), (255, 255, 255), scale, BOLD, 1)

    # info: under the front camera
    text, color = _phase_style(course)
    msg = message or (course.message if course else "")
    action = ACTION_TEXT.get((course.action if course else None) or "", "")
    if big:
        ix, iy, iw = MID[0] + 8, FRONT_BIG[3] + 34, W - MID[0] - 16
        _fit_text(canvas, text or "READY", (ix, iy), iw // 2, color, 0.95)
        if action:
            _text(canvas, "NEXT", (ix + iw // 2 + 10, iy - 4), GREY, 0.45)
            _text(canvas, action, (ix + iw // 2 + 60, iy - 4), (255, 255, 255), 0.65, BOLD, 1)
    else:
        ix, iw = MID[0] + 8, MID[1] - MID[0] - 16
        y = _fit_text(canvas, text or "READY", (ix, FRONT[3] + 36), iw, color, 0.9)
        y += 30
        if msg:
            _fit_text(canvas, msg, (ix, y), iw, GOLD, 0.5, FONT, 1, 0.4)
        elif action:
            _text(canvas, "NEXT", (ix, y), GREY, 0.45)
            _text(canvas, action, (ix + 48, y), (255, 255, 255), 0.62, BOLD, 1)
        seen = fuse_lane((road or {}).get("lane_usb"), (road or {}).get("lane_front"))
        live = course is not None and course.state not in ("idle", "stopped", "complete")
        _gauge(canvas, ix + 12, y + 44, iw - 24, seen["center_in"] if seen and live else None)
        speed, turn = applied
        hd = f"heading {heading:+.0f} deg" if heading is not None else "heading --"
        _text(canvas, f"{hd}   steer {turn:+d}", (ix, BOTTOM_Y - 30), GREY, 0.42)
        tail = [mode_name, f"vision {(road or {}).get('ms', '-')} ms"]
        if course and course.start_t is not None and course.last_t is not None:
            secs = int(course.last_t - course.start_t)
            tail.append(f"{secs // 60}:{secs % 60:02d}")
        _text(canvas, "   ".join(tail), (ix, BOTTOM_Y - 10), GREY, 0.42)

    canvas[0:STRIPE] = STRIPE_BAND
    canvas[H - STRIPE:H] = STRIPE_BAND
    if lost:
        cv2.rectangle(canvas, (0, STRIPE), (W, STRIPE + 34), (40, 40, 200), -1)
        _text(canvas, " + ".join(lost) + " CAMERA LOST - RESTART THE PROGRAM", (12, STRIPE + 24),
              (255, 255, 255), 0.65, BOLD, 1)
    return canvas


def timed_render(*args, **kwargs):
    t0 = time.perf_counter()
    out = render(*args, **kwargs)
    return out, (time.perf_counter() - t0) * 1000
