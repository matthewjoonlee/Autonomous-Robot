"""Take labeled photos from both cameras to compare camera mounts. No motors.

Run on the Pi (stop quiz3_app first; only one program can use a camera):
    python capture_mounts.py

Type a short label for each mount position and press Enter to save one photo from
each camera, e.g.  front_center_h9_tilt30  or  usb_frontlow_tilt55. Press Enter
with no label to reuse the last one, or q to quit.

Photos go to data/mount_photos/session_<time>/: <n>_<label>_front.jpg (Pi camera, full
view 640x360) and <n>_<label>_usb.jpg (USB camera, full view 640x480), plus a
_grid.jpg copy of each with a 10% grid. notes.csv lists them.

For the most useful photos, put the robot on a straight mat centered on the road
and lay tape across the road at 3, 6, 12 and 24 in ahead of the front bumper.
The same photos can then calibrate the bird's-eye view.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import re
import sys
import time


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60] or "mount"


def with_grid(frame):
    """Copy of the frame with a 10% grid and the image middle marked."""
    import cv2
    out = frame.copy()
    height, width = out.shape[:2]
    for k in range(1, 10):
        x, y = width * k // 10, height * k // 10
        color = (0, 255, 255) if k == 5 else (200, 200, 200)
        cv2.line(out, (x, 0), (x, height), color, 1)
        cv2.line(out, (0, y), (width, y), color, 1)
    return out


def open_cameras(Picamera2, args):
    """(front, usb): the Pi camera and the USB camera, either may be None."""
    from calibrate_track import choose_front
    from camera_setup import front_config, side_config
    from capture_side_camera import choose_side
    infos = Picamera2.global_camera_info()
    for index, info in enumerate(infos):
        print(f"  camera {index}: {info}")
    cameras = {}
    for name, choose, config, override in (("front", choose_front, front_config, args.front),
                                           ("usb", choose_side, side_config, args.usb)):
        try:
            camera = Picamera2(override if override is not None else choose(infos))
            camera.configure(config(camera))
            camera.start()
            cameras[name] = camera
        except Exception as exc:
            print(f"WARNING: {name} camera not opened ({exc}).")
            cameras[name] = None
    return cameras["front"], cameras["usb"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--front", type=int, help="Pi camera index override")
    parser.add_argument("--usb", type=int, help="USB camera index override")
    parser.add_argument("--out", type=Path, default=Path("data/mount_photos"))
    args = parser.parse_args(argv)

    import cv2
    from picamera2 import Picamera2
    from camera_setup import front_bgr, near_bgr
    from capture_quiz3 import grab, with_timeout

    front, usb = open_cameras(Picamera2, args)
    if front is None and usb is None:
        print("No camera opened.")
        return 1
    folder = args.out / datetime.now().strftime("session_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    notes_path = folder / "notes.csv"
    time.sleep(2)  # let exposure and white balance settle
    print(f"\nSaving to {folder}")
    print("Label each mount, e.g. front_center_h9_tilt30 (height and tilt in the name help).")
    count, last = 0, "mount"
    try:
        with notes_path.open("w", newline="") as notes_file:
            notes = csv.writer(notes_file)
            notes.writerow(["n", "label", "camera", "file", "time"])
            while True:
                text = input("\nLabel (Enter = same as last, q = quit): ").strip()
                if text.lower() == "q":
                    break
                label = slug(text) if text else last
                last = label
                count += 1
                for name, camera, convert in (("front", front, front_bgr), ("usb", usb, near_bgr)):
                    if camera is None:
                        continue
                    try:
                        frame, _ = with_timeout(lambda: grab(camera, convert), 3)
                    except Exception as exc:
                        print(f"  {name}: no picture ({exc})")
                        continue
                    stem = f"{count:02d}_{label}_{name}"
                    cv2.imwrite(str(folder / f"{stem}.jpg"), frame)
                    cv2.imwrite(str(folder / f"{stem}_grid.jpg"), with_grid(frame))
                    notes.writerow([count, label, name, f"{stem}.jpg", datetime.now().isoformat(timespec="seconds")])
                    notes_file.flush()
                    print(f"  saved {stem}.jpg ({frame.shape[1]}x{frame.shape[0]})")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        for camera in (front, usb):
            if camera is not None:
                try:
                    camera.stop()
                    camera.close()
                except Exception:
                    pass
    print(f"{count} position(s) saved in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
