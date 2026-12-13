"""Calibrate the front and near cameras for the bird's-eye view. No motors.

Stop quiz3_app first (only one program can use a camera). Steps, on the Pi:

  python calibrate_cameras.py board          # writes checkerboard.pdf: print at 100%
  python calibrate_cameras.py floor          # EASIEST: board anywhere on the floor, no measuring
  python calibrate_cameras.py lens front     # ~20 photos of the board held in view
  python calibrate_cameras.py lens usb
  python calibrate_cameras.py ground         # board flat on the floor, 5-6 distances
  python calibrate_cameras.py view           # bird's-eye picture from both cameras
  python calibrate_cameras.py check          # EVERY SESSION: robot on a straight road (see below)
  python calibrate_cameras.py aim            # robot screen: re-aim a bumped camera by hand

The boards: checkerboard.pdf, 9 x 6 squares of 25 mm, and checkerboard_big.pdf, 5 x 4
squares of 45 mm for the front camera farther out (small squares are only a few
pixels there). Glue FLAT on stiff card or foam board, keep a WHITE margin at least
one square wide all around (no black tape near the squares: the detector takes it
for squares), check the square size with a ruler. Say which board is down: floor --board big. Both
kinds of photos are used together by the fit.

lens: hold the board in front of the camera at ~20 different places and angles -
near each corner and edge of the picture, tilted up to ~45 degrees, near and far.
Press Enter for each photo; only photos where the board is found are kept. The
tool lists picture areas not covered yet. Type c to calculate, q to quit.

ground: robot on the floor, on its wheels, still. Lay the board FLAT on the floor,
centered on the robot's centerline, long side across, square to the robot. For
each placement type the distance from the FRONT BUMPER to the NEAR EDGE of the
checkered area, in inches (e.g. 2), and if the board's middle is off the
centerline, how far LEFT (negative = right), e.g. "10 -3". Suggested distances:
1, 4, 8, 12, 18, 26 in. Both cameras are photographed each time. Type f to fit, q
to quit.

floor (easiest; replaces lens + ground): the board lies FLAT on the floor anywhere
in a camera's view, any angle, nothing measured. Press Enter for a photo from both
cameras, then move the board (or the robot) and repeat, ~15 times: spread over the
picture - near, far, left, right, turned. Each camera needs ~8+ photos where it
found the board. Type f to fit, q to quit. The only measurement is once, where
each lens sits relative to the front bumper (--front-x, --usb-x; inches ahead of
the bumper, negative = behind): front -5.3 (13.5 cm behind) and usb +1.0 (25 mm ahead) by default.
The board is taped on 4 cm foam board (since Dec 7), so floor photos count it as
4 cm above the floor by default; flat on the floor: floor --raise-cm 0. It is saved
in each photo's name (…_r4cm.png), so raised and floor photos mix.

The lens step is optional: without it, `ground` estimates each lens from the floor
photos (use more placements, spread across the picture, for that).

check (every session; cameras get bumped): put the robot on a STRAIGHT piece of
road, centered (same gap to grass on both sides) and pointing straight down it,
with no cross lines in the first ~3 ft. Each camera finds both road edges; small
turns, tilts, height and sideways shifts are corrected and saved; a big change
says to redo `floor`. Give the road width once (asphalt edge to edge, inches):
check --road-width 11.5; it is remembered. --dry-run only reports.
Saves camera_calibration/checks/check_<time>.png (edges found: red left, blue right),
and each camera's photo as camera_calibration/aim/<camera>_reference.png.

aim: same robot placement. The robot's screen shows one camera live with the
target road lines and the last good check's photo faded over it, and says which
way to turn/tilt the camera ("turn LEFT 2.1 deg"); green = within 1 deg. Buttons:
Other cam, Ghost (on/off), Check+save (runs check on both cameras), Quit.

Everything is saved under camera_calibration/ (photos + <camera>.json); push it
and the fit can be rerun or checked anywhere with:  python calibrate_cameras.py fit
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import re
import sys
import time

import numpy as np

import camera_calibration as cc

CAMERAS = ("front", "usb")
BOARD_RAISE_CM = 4.0   # printed board taped on 4 cm foam board (Dec 7)
CAM_X_DEFAULT = {"front": -5.3, "usb": 1.0}   # lens ahead of the bumper, inches (usb: 25 mm ahead, Dec 4)
GROUND_CSV = cc.ROOT / "ground" / "placements.csv"
SQUARE_IN = cc.SQUARE_MM / cc.MM_PER_IN
HFOV_GUESS = {"front": 102.0, "usb": 70.0}   # starting guesses; the fit refines them


# ------------------------------------------------------------------ checkerboard PDF

def write_board_pdf(path, squares=(9, 6), square_mm=25.0):
    """Vector PDF of the board on a landscape Letter page, actual size."""
    pt = 72 / 25.4
    page_w, page_h = 11 * 72, 8.5 * 72
    cols, rows = squares
    size = square_mm * pt
    x0, y0 = (page_w - cols * size) / 2, (page_h - rows * size) / 2 + 10
    parts = ["0 g"]
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                parts.append(f"{x0 + c * size:.2f} {y0 + r * size:.2f} {size:.2f} {size:.2f} re f")
    # 100 mm check line and label along the bottom margin
    parts.append(f"1 w {x0:.2f} 30 m {x0 + 100 * pt:.2f} 30 l S")
    parts.append(f"BT /F1 9 Tf {x0:.2f} 16 Td (Print at 100% / actual size. This line = 100 mm; "
                 f"each square = {square_mm:g} mm. Glue flat.) Tj ET")
    content = "\n".join(parts).encode()
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.0f} {page_h:.0f}] "
               f"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".encode(),
               b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    Path(path).write_bytes(bytes(out))
    return path


# ------------------------------------------------------------------ cameras

def open_camera_pair(which=CAMERAS):
    """{name: (camera, convert)} for the requested cameras that opened."""
    from picamera2 import Picamera2
    from calibrate_track import choose_front
    from camera_setup import front_bgr, front_config, near_bgr, side_config
    from capture_side_camera import choose_side
    infos = Picamera2.global_camera_info()
    opened = {}
    for name in which:
        choose, config, convert = ((choose_front, front_config, front_bgr) if name == "front"
                                   else (choose_side, side_config, near_bgr))
        try:
            camera = Picamera2(choose(infos))
            camera.configure(config(camera))
            camera.start()
            opened[name] = (camera, convert)
        except Exception as exc:
            print(f"WARNING: {name} camera not opened ({exc}).")
    time.sleep(2)   # exposure settles
    return opened


def close_cameras(opened):
    for camera, _ in opened.values():
        try:
            camera.stop()
            camera.close()
        except Exception:
            pass


def snap(camera, convert):
    from capture_quiz3 import grab, with_timeout
    frame, _ = with_timeout(lambda: grab(camera, convert), 3)
    return frame


# ------------------------------------------------------------------ lens

def coverage_gaps(corner_sets, size, cells=(4, 3)):
    """Picture areas (of a cells grid) no board corner has fallen in yet."""
    width, height = size
    hit = np.zeros(cells[::-1], bool)
    for corners in corner_sets:
        cx = np.clip((corners[:, 0] / width * cells[0]).astype(int), 0, cells[0] - 1)
        cy = np.clip((corners[:, 1] / height * cells[1]).astype(int), 0, cells[1] - 1)
        hit[cy, cx] = True
    rows = ["top", "middle", "bottom"] if cells[1] == 3 else [str(i) for i in range(cells[1])]
    names = ["far left", "left", "right", "far right"] if cells[0] == 4 else [str(i) for i in range(cells[0])]
    return [f"{rows[r]} {names[c]}" for r in range(cells[1]) for c in range(cells[0]) if not hit[r, c]]


def lens_from_saved(name):
    import cv2
    folder = cc.ROOT / f"lens_{name}"
    corner_sets, size = [], None
    for path in sorted(folder.glob("*.png")):
        frame = cv2.imread(str(path))
        corners = cc.find_board(frame)
        if corners is not None:
            corner_sets.append(corners)
            size = (frame.shape[1], frame.shape[0])
    if len(corner_sets) < 8:
        raise SystemExit(f"{name}: only {len(corner_sets)} usable board photos in {folder}; need 15-25.")
    lens = cc.calibrate_lens(corner_sets, size)
    cc.save(name, {"lens": lens})
    print(f"{name} lens: {lens['views']} photos, reprojection error {lens['rms_px']:.2f} px "
          f"(good: under 0.5; redo bad photos if over 1)")
    worst = sorted(zip(lens["per_view_px"], sorted(folder.glob("*.png"))), reverse=True)[:3]
    for err, path in worst:
        if err > 2 * np.median(lens["per_view_px"]) and err > 0.5:
            print(f"   {path.name}: {err:.2f} px - blurry or moved? delete it and run fit")
    return lens


def run_lens(name):
    import cv2
    opened = open_camera_pair([name])
    if name not in opened:
        return 1
    folder = cc.ROOT / f"lens_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    corner_sets = []
    for path in sorted(folder.glob("*.png")):   # keep earlier photos
        corners = cc.find_board(cv2.imread(str(path)))
        if corners is not None:
            corner_sets.append(corners)
    print(f"{len(corner_sets)} earlier photos kept in {folder}")
    size = None
    try:
        while True:
            text = input("\nEnter = photo, c = calculate, q = quit: ").strip().lower()
            if text == "q":
                break
            if text == "c":
                lens_from_saved(name)
                continue
            frame = snap(*opened[name])
            size = (frame.shape[1], frame.shape[0])
            corners = cc.find_board(frame)
            if corners is None:
                print("  board NOT found - whole board in view, flat, lit, not blurred?")
                continue
            path = folder / f"{datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imwrite(str(path), frame)
            corner_sets.append(corners)
            gaps = coverage_gaps(corner_sets, size)
            print(f"  kept ({len(corner_sets)} photos)." + (f"  Not covered yet: {', '.join(gaps)}" if gaps
                                                             else "  All picture areas covered."))
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        close_cameras(opened)
    return 0


# ------------------------------------------------------------------ ground

def read_placements():
    if not GROUND_CSV.exists():
        return []
    return list(csv.DictReader(GROUND_CSV.open()))


def ground_from_saved(name):
    import cv2
    calibration = cc.load(name) or {}
    image_pts, ground, used, size = [], [], [], None
    for row in read_placements():
        if row["camera"] != name:
            continue
        frame = cv2.imread(str(cc.ROOT / "ground" / row["file"]))
        corners = cc.find_board(frame) if frame is not None else None
        if corners is None:
            continue
        size = (frame.shape[1], frame.shape[0])
        near = float(row["near_edge_in"]) + SQUARE_IN      # first inner-corner row
        pts, g = cc.ground_points(corners, near_in=near, left_in=float(row["left_in"]))
        image_pts.append(pts)
        ground.append(g)
        used.append(float(row["near_edge_in"]))
    if not image_pts:
        raise SystemExit(f"{name}: no ground photos with the board found.")
    image_pts, ground = np.vstack(image_pts), np.vstack(ground)
    lens = calibration.get("lens")
    if lens is None or lens.get("source") == "ground":
        # No hand-held lens photos: estimate the lens from these floor photos.
        lens = cc.lens_from_ground(image_pts, ground, size, HFOV_GUESS.get(name, 90.0))
        cc.save(name, {"lens": lens})
        print(f"{name} lens estimated from the floor photos (no lens step): "
              f"{lens['rms_px']:.2f} px")
    fit = cc.fit_ground(image_pts, ground, lens)
    fit["placements_in"] = used
    cc.save(name, {"ground": fit})
    print(f"{name} ground: {len(used)} placements ({', '.join(f'{d:g}' for d in used)} in), "
          f"{fit['points']} corners; error median {fit['error_in_median']:.2f} in, "
          f"max {fit['error_in_max']:.2f} in; covers x {fit['x_range_in'][0]:.1f} to {fit['x_range_in'][1]:.1f} in")
    if fit["error_in_max"] > 0.5:
        print("   max error over 0.5 in: a distance typed wrong, the board not flat/square, or the robot moved")
    return fit


def run_ground():
    import cv2
    opened = open_camera_pair()
    if not opened:
        return 1
    folder = cc.ROOT / "ground"
    folder.mkdir(parents=True, exist_ok=True)
    new_file = not GROUND_CSV.exists()
    try:
        with GROUND_CSV.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(["file", "camera", "near_edge_in", "left_in", "time"])
            while True:
                text = input("\nBumper to near edge of the checkers, inches [left offset] "
                             "(f = fit, q = quit): ").strip().lower()
                if text == "q":
                    break
                if text == "f":
                    for name in opened:
                        try:
                            ground_from_saved(name)
                        except SystemExit as exc:
                            print(exc)
                    continue
                try:
                    values = [float(v) for v in text.split()]
                    near, left = values[0], (values[1] if len(values) > 1 else 0.0)
                except (ValueError, IndexError):
                    print("  type a number, e.g. 4 or 10 -3")
                    continue
                stamp = datetime.now()
                for name, (camera, convert) in opened.items():
                    frame = snap(camera, convert)
                    corners = cc.find_board(frame)
                    file = f"{stamp:%Y%m%d_%H%M%S}_{name}_{near:g}in.png"
                    cv2.imwrite(str(folder / file), frame)
                    writer.writerow([file, name, near, left, stamp.isoformat(timespec="seconds")])
                    handle.flush()
                    print(f"  {name}: " + ("board found" if corners is not None else "board not in view"))
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        close_cameras(opened)
    return 0


# ------------------------------------------------------------------ floor (no measuring)

FLOOR_FILE = r"_{name}(_big)?(?:_r([0-9.]+)cm)?\.png$"


def floor_from_saved(name, cam_x=None):
    import cv2
    folder = cc.ROOT / "floor"
    corner_sets, size = [], None
    # The board is named in the file (…_<camera>_big.png for the big one), never
    # guessed: the big board's 4 x 3 corners also fit inside the standard board,
    # and one missed standard detection was once read as a (wrong) big board.
    # …_r4cm.png = the board was taped on something 4 cm above the floor.
    files = []
    for path in folder.glob(f"*_{name}*.png"):
        match = re.search(FLOOR_FILE.format(name=name), path.name)
        if match:
            files.append((path, "big" if match.group(1) else "standard",
                          float(match.group(2) or 0) / 2.54))
    raised = 0
    for path, board, raise_in in sorted(files):
        frame = cv2.imread(str(path))
        corners = cc.find_board(frame, cc.BOARDS[board][0])
        if corners is not None:
            corner_sets.append((corners, board, raise_in))
            raised += raise_in > 0
            size = (frame.shape[1], frame.shape[0])
    if len(corner_sets) < 5:
        print(f"{name}: only {len(corner_sets)} floor photos with the board found; need 8+.")
        return None
    if cam_x is None:
        cam_x = (cc.load(name) or {}).get("ground", {}).get("cam_x_in", CAM_X_DEFAULT[name])
    calibration = cc.floor_calibration(corner_sets, size, cam_x_in=cam_x, hfov_deg=HFOV_GUESS[name])
    # A fresh floor fit replaces any session-check corrections.
    calibration["floor_ground"] = calibration["ground"]
    calibration["last_check"] = None
    cc.save(name, calibration)
    g = calibration["ground"]
    print(f"{name}: {len(corner_sets)} photos ({raised} with the board raised). Camera {g['height_in']:.1f} in above the floor, tilted "
          f"{g['tilt_deg']:.0f} deg down, roll {g['roll_deg']:+.1f} deg; lens {cam_x:+.1f} in from the bumper.")
    print(f"   check: board squares come out their real size +- "
          f"{g['square_error_in_median']:.02f} in (worst {g['square_error_in_max']:.02f}); lens fit "
          f"{calibration['lens']['rms_px']:.2f} px. Good: worst under 0.1 in, fit under 1 px.")
    if g["height_spread_in"] > 1.0 or g["square_error_in_max"] > 0.2:
        print("   uneven: was the board flat and the robot on its wheels? More photos spread over the picture help.")
    return calibration


def set_aside_photos(name):
    """Move a camera's floor photos to floor/old_<time>/ (kept, but no longer fitted)."""
    folder = cc.ROOT / "floor"
    old = sorted(folder.glob(f"*_{name}*.png")) if folder.exists() else []
    if old:
        target = folder / f"old_{datetime.now():%Y%m%d_%H%M%S}"
        target.mkdir(parents=True, exist_ok=True)
        for path in old:
            path.rename(target / path.name)
        print(f"{name}: {len(old)} old floor photos moved to {target} (camera was remounted).")
    return len(old)


def run_floor(cam_x, board="standard", raise_cm=0.0, cameras=CAMERAS, fresh=False):
    import cv2
    if fresh:
        for name in cameras:
            set_aside_photos(name)
    opened = open_camera_pair(cameras)
    if not opened:
        return 1
    folder = cc.ROOT / "floor"
    folder.mkdir(parents=True, exist_ok=True)
    found = {name: [] for name in opened}
    try:
        while True:
            text = input("\nEnter = photo, f = fit, q = quit: ").strip().lower()
            if text == "q":
                break
            if text == "f":
                for name in opened:
                    floor_from_saved(name, cam_x[name])
                continue
            stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
            for name, (camera, convert) in opened.items():
                frame = snap(camera, convert)
                corners = cc.find_board(frame, cc.BOARDS[board][0])
                if corners is None:
                    # Kept for checking why (push it); not used by the fit.
                    (folder / "missed").mkdir(exist_ok=True)
                    cv2.imwrite(str(folder / "missed" / f"{stamp}_{name}.png"), frame)
                    print(f"  {name}: board not found (photo kept in floor/missed)")
                    continue
                suffix = ("" if board == "standard" else f"_{board}") + (f"_r{raise_cm:g}cm" if raise_cm else "")
                cv2.imwrite(str(folder / f"{stamp}_{name}{suffix}.png"), frame)
                found[name].append(corners)
                print(f"  {name}: {board} board", end="")
                gaps = coverage_gaps(found[name], (frame.shape[1], frame.shape[0]))
                print(f", kept ({len(found[name])})" + (f"; not covered yet: {', '.join(gaps)}" if gaps else ""))
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        close_cameras(opened)
    return 0


# ------------------------------------------------------------------ check (every session)

def road_width(given=None):
    """Road width in inches: given now (and remembered), or remembered, or None."""
    import json
    road_json = cc.ROOT / "road.json"
    if given:
        road_json.parent.mkdir(parents=True, exist_ok=True)
        road_json.write_text(json.dumps({"road_width_in": given}, indent=2))
        return given
    if road_json.exists():
        return json.loads(road_json.read_text()).get("road_width_in")
    return None


def run_check(files=None, width_in=None, dry_run=False, force=False, frames=None):
    import cv2
    import road_alignment as ra
    width_in = road_width(width_in)
    names = [n for n in ("usb", "front")
             if (cc.load(n) or {}).get("ground", {}).get("method") == "floor"]
    if not names:
        raise SystemExit("No floor calibration yet: run  python calibrate_cameras.py floor  first.")
    if frames is not None:
        pass                                   # given by `aim` (cameras already open)
    elif files:
        frames = dict(zip(names, (cv2.imread(f) for f in files)))
    else:
        opened = open_camera_pair(names)
        try:
            frames = {n: snap(*opened[n]) for n in names if n in opened}
        finally:
            close_cameras(opened)
    if width_in is None:
        print("Road width unknown: height is not checked. Measure the road (asphalt edge to edge)\n"
              "and run once with --road-width <inches>; it is remembered.")
    stamp = datetime.now()
    tops, ok = [], True
    for name in names:
        frame = frames.get(name)
        if frame is None:
            print(f"{name}: no picture.")
            ok = False
            continue
        calibration = cc.load(name)
        x_range = ra.X_RANGE[name]
        left, right, top = ra.road_edges(frame, calibration, x_range)
        fixed, report = ra.align_camera(calibration, left, right, width_in)
        tops.append((name, ra.draw_edges(top, calibration, left, right, x_range), frame))
        if fixed is None:
            print(f"{name}: {report['error']} - is the robot on a straight road with grass both sides?")
            ok = False
            continue
        width = f", road {report['road_width_in']:.1f} in wide" if report["road_width_in"] else ""
        print(f"{name}: turned {report['yaw_deg']:+.1f} deg, tilted {report['tilt_deg']:+.1f} deg, "
              f"height {report['height_pct']:+.0f}% ({report['height_in']:.1f} in), "
              f"sideways {report['cam_y_in']:+.2f} in{width}; edges fit to "
              f"{report['edge_rms_in']:.2f} in ({report['edges']} edges seen).")
        if report["moved_a_lot"] and not force:
            print(f"   MOVED A LOT ({', '.join(report['moved_a_lot'])}): not saved. Check the mount and that "
                  f"the robot is straight and centered; if it is, redo  calibrate_cameras.py floor  "
                  f"(or check --force to accept).")
            ok = False
            continue
        if report["edges"] == "one":
            print("   only one road edge seen: turn corrected only. Center the robot on the road.")
        if not dry_run:
            cc.save(name, {"ground": fixed["ground"],
                           "last_check": dict(report, time=stamp.isoformat(timespec="seconds"),
                                              road_width_in_used=width_in)})
            # The aim mode's ghost: what this camera sees when it is right.
            (cc.ROOT / "aim").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cc.ROOT / "aim" / f"{name}_reference.png"), frame)
            print("   corrected and saved.")
    if tops:
        folder = cc.ROOT / "checks"
        folder.mkdir(parents=True, exist_ok=True)
        height = max(t.shape[0] for _, t, _ in tops)
        pad = lambda img: cv2.copyMakeBorder(img, 0, height - img.shape[0], 0, 4, cv2.BORDER_CONSTANT)
        out = folder / f"check_{stamp:%Y%m%d_%H%M%S}.png"
        cv2.imwrite(str(out), np.hstack([pad(t) for _, t, _ in tops]))
        for name, _, frame in tops:
            cv2.imwrite(str(out.with_name(out.stem + f"_{name}.png")), frame)
        print(f"Saved {out}")
    print("Check OK." if ok else "Check needs attention (see above).")
    return 0 if ok else 1


# ------------------------------------------------------------------ aim (re-aim a camera by hand)

AIM_BUTTONS = [{"handle": "switch", "text": "Other cam"}, {"handle": "ghost", "text": "Ghost"},
               {"handle": "check", "text": "Check+save", "bg_color": (20, 90, 20)},
               {"handle": "quit", "text": "Quit", "bg_color": (120, 20, 20)}]


def run_aim(windowed=False):
    """Live picture on the robot's screen for lining a camera up by hand.

    Robot centered on a straight road. Cyan lines: where the road edges belong;
    yellow: the center line; grey: distances ahead. The last good check's photo is
    faded over the live picture (Ghost toggles it). The bar on top says which way
    to move the camera, from the road edges found twice a second (red/blue dots),
    and turns green when within 1 degree. Then press Check+save to correct the
    rest in software.
    """
    import cv2
    import road_alignment as ra
    from display import RobotDisplay
    width_in = road_width() or 12.0
    names = [n for n in ("usb", "front") if (cc.load(n) or {}).get("ground", {}).get("method") == "floor"]
    if not names:
        raise SystemExit("No floor calibration yet: run  python calibrate_cameras.py floor  first.")
    opened = open_camera_pair(names)
    names = [n for n in names if n in opened]
    if not names:
        return 1
    display = RobotDisplay(fullscreen=not windowed, fps=30, size=(800, 480), bg_color=(0, 0, 0))
    display.set_buttons(AIM_BUTTONS, position="bottom")

    def prepare(name):
        calibration = cc.load(name)
        ref_path = cc.ROOT / "aim" / f"{name}_reference.png"
        return {"calibration": calibration, "x_range": ra.X_RANGE[name],
                "view": ra.edge_view(calibration, ra.X_RANGE[name]),
                "lines": ra.target_lines(calibration, width_in, ra.X_RANGE[name]),
                "reference": cv2.imread(str(ref_path)) if ref_path.exists() else None}

    state = {n: prepare(n) for n in names}
    current, ghost, last_measure = 0, True, 0.0
    edges, advice = ((), ()), ("measuring...", False)
    try:
        while True:
            name = names[current]
            s = state[name]
            try:
                frame = snap(*opened[name])
            except Exception as exc:            # a slow frame: try again next loop
                print(f"{name}: no picture ({exc})")
                frame = None
            now = time.monotonic()
            if frame is not None and now - last_measure > 0.5:
                last_measure = now
                left, right, _ = ra.road_edges(frame, s["calibration"], s["x_range"], view=s["view"])
                _, report = ra.align_camera(s["calibration"], left, right, width_in)
                edges, advice = (left, right), ra.aim_advice(report)
            if frame is not None:
                display.set_frame(ra.aim_frame(frame, s["lines"], s["reference"] if ghost else None, *edges))
            text, ok = advice
            display.set_status(f"{name.upper()}: {text}", position="top",
                               bg_color=(20, 110, 20) if ok else (150, 80, 0), text_color=(255, 255, 255))
            for event in display.poll_events():
                if event == "quit":
                    return 0
                if event == "switch":
                    current = (current + 1) % len(names)
                    edges, advice, last_measure = ((), ()), ("measuring...", False), 0.0
                elif event == "ghost":
                    ghost = not ghost
                elif event == "check":
                    display.set_status("Checking both cameras...", position="top", bg_color=(0, 0, 0),
                                       text_color=(255, 255, 255))
                    frames = {}
                    for n in names:
                        try:
                            frames[n] = snap(*opened[n])
                        except Exception:
                            frames[n] = None
                    result = run_check(width_in=width_in, frames=frames)
                    state = {n: prepare(n) for n in names}
                    edges, last_measure = ((), ()), 0.0
                    advice = ("check OK - saved" if result == 0 else "check: see terminal", result == 0)
    except KeyboardInterrupt:
        return 0
    finally:
        close_cameras(opened)
        display.close()


# ------------------------------------------------------------------ view

def run_view(files=None):
    import cv2
    calibrations, names = [], []
    for name in ("usb", "front"):          # near camera first: it wins up close
        calibration = cc.load(name)
        if calibration and "lens" in calibration and "ground" in calibration:
            calibrations.append(calibration)
            names.append(name)
    if not calibrations:
        raise SystemExit("No calibrated camera yet: run lens and ground first.")
    if files:
        frames = [cv2.imread(f) for f in files]
    else:
        opened = open_camera_pair(names)
        try:
            frames = [snap(*opened[n]) if n in opened else None for n in names]
        finally:
            close_cameras(opened)
    view = cc.BirdEye(calibrations)
    top = view.render(frames)
    out = cc.ROOT / f"bird_eye_{datetime.now():%Y%m%d_%H%M%S}.png"
    cv2.imwrite(str(out), top)
    for name, frame in zip(names, frames):
        if frame is not None and not files:
            cv2.imwrite(str(out.with_name(out.stem + f"_{name}.png")), frame)
    print(f"Saved {out} (top = farthest; grid lines every 6 in from the bumper; "
          f"cameras: {' + '.join(names)})")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("board", help="write checkerboard.pdf and checkerboard_big.pdf")
    lens = sub.add_parser("lens", help="lens photos + calibration for one camera")
    lens.add_argument("camera", choices=CAMERAS)
    floor = sub.add_parser("floor", help="board anywhere on the floor, no measuring (easiest)")
    floor.add_argument("--board", choices=sorted(cc.BOARDS), default="standard",
                       help="which printed board is on the floor (big = checkerboard_big.pdf)")
    sub.add_parser("ground", help="board-on-the-floor photos at measured distances")
    fit = sub.add_parser("fit", help="recompute from the saved photos")
    for p in (floor, fit):
        p.add_argument("--camera", choices=CAMERAS, default=None,
                       help="only this camera (the other keeps its calibration and corrections)")
        p.add_argument("--front-x", type=float, default=None,
                       help="front lens position, inches ahead of the bumper (default -5.3)")
        p.add_argument("--usb-x", type=float, default=None,
                       help="near (usb) lens position, inches ahead of the bumper (default 1.0)")
    floor.add_argument("--fresh", action="store_true",
                       help="set this camera's old floor photos aside first (after a remount)")
    floor.add_argument("--raise-cm", type=float, default=BOARD_RAISE_CM,
                       help=f"board surface height above the floor in cm (default {BOARD_RAISE_CM:g}: "
                            "the board is on 4 cm foam board; 0 = flat on the floor); saved in each "
                            "photo's name (…_r4cm.png), so photos at different heights mix")
    check = sub.add_parser("check", help="every session: robot straight and centered on a straight road")
    check.add_argument("--road-width", type=float, default=None,
                       help="road width, asphalt edge to edge, inches (given once, remembered)")
    check.add_argument("--dry-run", action="store_true", help="report only, change nothing")
    check.add_argument("--force", action="store_true", help="save even a big change")
    check.add_argument("files", nargs="*", help="saved frames (usb, front order) instead of live cameras")
    aim = sub.add_parser("aim", help="robot screen: line a camera up by hand (robot on a straight road)")
    aim.add_argument("--windowed", action="store_true", help="window instead of full screen")
    view = sub.add_parser("view", help="save a bird's-eye picture")
    view.add_argument("files", nargs="*", help="saved frames (usb, front order) instead of live cameras")
    args = parser.parse_args(argv)
    if args.step == "board":
        squares, square = cc.BOARDS["big"][2], 45.0    # print at 100%; see cc.PRINT_SCALE
        for path in (write_board_pdf(Path("docs/checkerboard.pdf")),
                     write_board_pdf(Path("docs/checkerboard_big.pdf"), squares, square)):
            print(f"Wrote {path}: print at 100% (actual size), landscape.")
        return 0
    if args.step == "lens":
        return run_lens(args.camera)
    if args.step == "ground":
        return run_ground()
    if args.step == "aim":
        return run_aim(args.windowed)
    if args.step == "check":
        return run_check(args.files or None, args.road_width, args.dry_run, args.force)
    cam_x = {"front": args.front_x, "usb": args.usb_x} if args.step in ("floor", "fit") else {}
    if args.step == "floor":
        return run_floor({k: (CAM_X_DEFAULT[k] if v is None else v) for k, v in cam_x.items()}, args.board,
                         args.raise_cm, (args.camera,) if args.camera else CAMERAS, args.fresh)
    if args.step == "fit":
        for name in ((args.camera,) if args.camera else CAMERAS):
            if list((cc.ROOT / "floor").glob(f"*_{name}*.png")):
                floor_from_saved(name, cam_x[name])
                continue
            if (cc.ROOT / f"lens_{name}").exists():
                lens_from_saved(name)
            if any(r["camera"] == name for r in read_placements()):
                ground_from_saved(name)
        return 0
    return run_view(args.files or None)


if __name__ == "__main__":
    sys.exit(main())
