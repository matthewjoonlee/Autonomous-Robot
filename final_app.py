"""Final demonstration program: lane centering, intersections, signs, end mat.

    python final_app.py                # everything but motors (watch the screen + sound)
    python final_app.py --execute      # motors on
    python final_app.py --execute --record    # also save video + log to data/final_runs/

Modes (MODE button or Square cycles; the screen shows the current one):
  LANE   Station 3: lane centering (offset starts, pushes) and the black end mat.
         Says "Correcting left/right" and "Centered"; drives straight through
         intersections; stops on the mat ("Course complete").
  ONE    Station 4: one intersection - reads the sign, reports the zones, does the
         action (left / right turn, straight, 4 s pause), drives 2 ft on and stops.
  FULL   Station 5: lane following and every intersection until the end mat.

Controller (touchscreen buttons do the same):
  Cross    START     Circle   STOP (motors stop at once)     Square   MODE
  Left stick / hold R1: reposition between runs (not during a run)
  Options  quit

Before a session: python calibrate_cameras.py check (robot centered on a straight road).
The controller (course.py) makes every decision and sends the only motor command;
road perception (road_worker.py) and sign reading (sign_service.py) run in their own
processes and report evidence.
"""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import signal
import sys
import time
import wave

import numpy as np

from capture_quiz3 import HUNG, grab, read_heading, with_timeout
from course import ACTION_WORDS, PHASE_TEXT, PLAN_WORDS, SIGN_WORDS, Course, Settings, describe, fuse_lane

CROSS, CIRCLE, SQUARE, R1, OPTIONS = 0, 1, 3, 5, 9
MODES = ("lane", "one", "full")
MODE_NAMES = {"lane": "LANE + END", "one": "ONE INTERSECTION", "full": "FULL COURSE"}
MODE_SPOKEN = {"lane": "Lane centering mode", "one": "Intersection mode", "full": "Full course mode"}
BUTTONS = [
    {"handle": "mode", "text": "MODE", "bg_color": (30, 80, 200), "text_color": (255, 255, 255)},
    {"handle": "start", "text": "START", "bg_color": (40, 150, 70), "text_color": (255, 255, 255)},
    {"handle": "stop", "text": "STOP", "bg_color": (200, 60, 60), "text_color": (255, 255, 255)},
    {"handle": "quit", "text": "QUIT", "bg_color": (90, 90, 90), "text_color": (255, 255, 255)},
]
MOTOR_INTERVAL = 0.04
TOP_CAMERA_MISSING = "Top camera lost. Restart the program."


def all_phrases():
    phrases = set(PHASE_TEXT.values()) | set(ACTION_WORDS.values()) | set(MODE_SPOKEN.values())
    phrases |= {f"{SIGN_WORDS[k]} sign, {PLAN_WORDS[k]}" for k in SIGN_WORDS}
    phrases |= {"Starting", "Turn complete", "Continuing straight", "Going straight",
                "No sign. Going straight", "Correcting left", "Correcting right", "Centered",
                "Run complete", "Stopped", "Ready", "Lane lost. Stopping.", "Camera lost. Stopping.",
                "Off course. Stopping.", "No heading. Stopping.", "No lane found. Stopping.",
                "Curve ahead, turning left", "Curve ahead, turning right", TOP_CAMERA_MISSING}
    return sorted(phrases)


class SpeechQueue:
    """Phrases one after another, never cut off; a phrase that waited too long is
    dropped (the screen already shows it) so speech never lags far behind the robot.
    Stop/complete messages always play."""

    MAX_WAIT_S = 2.5
    ALWAYS = ("Stopping", "Course complete", "Run complete", "Stopped")

    def __init__(self, announcer):
        self.announcer = announcer
        self.queue = []
        self.busy_until = 0.0
        self.durations = {}

    def duration(self, phrase):
        if phrase not in self.durations:
            path = self.announcer.prepare(phrase)
            try:
                with wave.open(path) as w:
                    self.durations[phrase] = w.getnframes() / float(w.getframerate())
            except Exception:
                self.durations[phrase] = 1.0
        return self.durations[phrase]

    def add(self, phrase, now, urgent=False):
        if urgent:
            self.queue = []
            self.busy_until = 0.0
        self.queue.append((now, phrase))

    def tick(self, now):
        while self.queue and now >= self.busy_until:
            asked, phrase = self.queue.pop(0)
            if now - asked > self.MAX_WAIT_S and not any(w in phrase for w in self.ALWAYS):
                continue
            self.announcer.say(phrase)
            self.busy_until = now + self.duration(phrase) + 0.15


class App:
    def __init__(self, args, display, pad, cameras, imu, saber, speech, road, signs, recorder):
        self.args, self.display, self.pad = args, display, pad
        self.cameras, self.imu, self.saber = cameras, imu, saber
        self.speech, self.road_worker, self.sign_worker, self.recorder = speech, road, signs, recorder
        self.settings = Settings(lane_speed=args.speed, slow_speed=args.slow_speed, max_turn=args.max_turn,
                                 pause_s=args.pause_s, lane_gain=args.lane_gain,
                                 center_trim_in=args.trim_in, smooth_turns=args.smooth_turns)
        self.mode = args.mode
        self.course = Course(self.mode, self.settings)
        self.frames = {"front": None, "usb": None}
        self.frame_id = 0
        self.road = None
        self.sign = None
        self.heading = None
        self.heading_zero = read_heading(imu) if imu else None
        self.applied = (0, 0)
        self.last_motor = 0.0
        self.pad_state = (set(), set(), (0.0, 0.0))
        self.quit = False
        self.message = "Choose a mode, then START"
        self.timing = {"loop": 0.0}
        self.lost = []   # cameras that stopped responding (shown in red)

    # ------------------------------------------------------------ inputs
    def handle_inputs(self, now):
        pressed, held, stick = self.pad.poll() if self.pad else (set(), set(), (0.0, 0.0))
        self.pad_state = (pressed, held, stick)
        events = set(self.display.poll_events())
        running = self.course.state in ("driving", "turning", "curving", "pausing", "wait_sign")
        if CIRCLE in pressed or "stop" in events:
            self.course.stop("Stopped")
            self.motors((0, 0), force=True)
        if (SQUARE in pressed or "mode" in events) and not running:
            self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
            self.course = Course(self.mode, self.settings)
            self.speech.add(MODE_SPOKEN[self.mode], now, urgent=True)
            self.message = f"{MODE_NAMES[self.mode]}: press START"
        if (CROSS in pressed or "start" in events) and not running and self.cameras.get("usb") is None:
            # Dec 13: the top camera dropped out between runs and the next run drove on the
            # front camera alone. Lane centering and intersections need it: don't start.
            self.speech.add(TOP_CAMERA_MISSING, now, urgent=True)
            self.message = "TOP CAMERA LOST - restart the program (check its USB cable)"
        elif (CROSS in pressed or "start" in events) and not running:
            self.course = Course(self.mode, self.settings)
            self.course.start(now, self.heading)
            if self.sign_worker:
                self.sign_worker.reset()
            self.message = ""
        if OPTIONS in pressed or "quit" in events:
            self.course.stop("Stopped")
            self.quit = True

    # ------------------------------------------------------------ sensors
    def read_imu(self):
        if self.imu is None:
            return None
        try:
            value = with_timeout(lambda: read_heading(self.imu, tries=1), 0.3)
        except TimeoutError:
            HUNG.append(self.imu)
            self.imu = None
            return None
        if value is None or self.heading_zero is None:
            return self.heading
        from test_imu import signed_delta
        return signed_delta(value, self.heading_zero, self.imu.SIGN)

    def capture(self, now):
        for name in ("usb", "front"):
            camera = self.cameras.get(name)
            if camera is None:
                continue
            try:
                self.frames[name] = with_timeout(lambda: grab(*camera)[0], 3)
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    HUNG.append(camera[0])
                print(f"{name} camera stopped responding ({exc}) at {now:.1f} s, "
                      f"state {self.course.state}. Check its cable, then restart the program.")
                self.lost.append("TOP" if name == "usb" else "FRONT")
                self.cameras[name] = None
                self.frames[name] = None
                self.course.stop("Camera lost. Stopping.")
        self.frame_id += 1
        if self.frames["front"] is not None:
            self.road_worker.submit(self.frame_id, now, self.frames["usb"], self.frames["front"])
            if self.sign_worker and self.mode != "lane":
                self.sign_worker.submit(self.frame_id, now, self.frames["front"])
        if self.recorder:
            self.recorder.write(self, now)

    # ------------------------------------------------------------ motors
    def motors(self, command, force=False):
        self.applied = command
        if self.saber is None:
            return
        if command == (0, 0):
            self.saber.stop()
        else:
            self.saber.drive(*command)

    def control(self, now):
        if now - self.last_motor < MOTOR_INTERVAL:
            return
        self.last_motor = now
        heading = self.read_imu()
        if heading is not None:
            self.heading = heading
        sign_label = (self.sign or {}).get("label") if self.mode != "lane" else None
        before_state = self.course.state
        command = self.course.update(now, self.heading, self.applied, self.road, sign_label)
        for phrase in self.course.say:
            urgent = "Stopping" in phrase or phrase == "Stopped"
            self.speech.add(phrase, now, urgent=urgent)
            print(f"  [{now:8.1f}] {phrase}   ({describe(self.course)})")
        self.course.say.clear()
        if self.course.state in ("idle", "stopped", "complete"):
            if before_state not in ("idle", "stopped", "complete"):
                self.motors((0, 0), force=True)
            _, held, stick = self.pad_state            # between runs: reposition by hand
            from record_quiz3 import drive_command
            command = drive_command(held, stick, 22, 15, 45)
        self.motors(command)

    # ------------------------------------------------------------ display
    def show(self):
        if self.args.ui == "fsd":
            import fsd_screen
            canvas = fsd_screen.render(self.frames["front"], self.road, self.sign, self.course,
                                       MODE_NAMES[self.mode], self.heading, self.applied,
                                       self.message or self.course.message, self.lost,
                                       sign_mode=self.mode != "lane")
            self.display.set_frame(canvas)
            if self.recorder:
                self.recorder.write_screen(canvas)
            return
        import cv2
        from annotations import draw, label
        canvas = np.zeros((400, 800, 3), dtype=np.uint8)
        front = self.frames["front"]
        if front is not None:
            annotations = (self.sign or {}).get("annotations", []) if self.mode != "lane" else []
            canvas[0:281, 0:500] = cv2.resize(draw(front.copy(), annotations, "front"), (500, 281))
        label(canvas, "FRONT CAMERA", (8, 275), (255, 255, 255), 0.45)
        road = self.road or {}
        top = road.get("top")
        if top is not None:
            canvas[0:281, 510:791] = self.annotate_top(cv2.resize(top, (281, 281)))
        label(canvas, "TOP VIEW (in)", (518, 275), (255, 255, 255), 0.45)
        if self.lost:
            label(canvas, " + ".join(self.lost) + " CAMERA LOST - RESTART", (518, 20), (80, 80, 255), 0.5)
        c = self.course
        phase = PHASE_TEXT.get(c.phase, c.phase or "")
        color = {"stopped": (80, 80, 255), "complete": (0, 255, 255)}.get(c.phase, (0, 255, 0))
        label(canvas, phase.upper(), (10, 322), color, 1.05)
        action = c.action.split("_")[0] if c.action else "-"
        sign = (self.sign or {}).get("label") if self.mode != "lane" else None
        label(canvas, f"MODE {MODE_NAMES[self.mode]}   SIGN {sign or '-'}   ACTION {action}",
              (10, 350), (255, 255, 255), 0.55)
        label(canvas, describe(c), (10, 372), (200, 255, 200), 0.45)
        extra = f"heading {self.heading:+.1f}" if self.heading is not None else "heading --"
        label(canvas, f"{extra}  motors {self.applied[0]:+d}/{self.applied[1]:+d}  "
              f"vision {road.get('ms', '-')} ms  {self.message or c.message}", (10, 394), (180, 180, 180), 0.42)
        self.display.set_frame(canvas)
        if self.recorder:
            self.recorder.write_screen(canvas)

    def annotate_top(self, top):
        """Top view (0-48 in ahead, 24 in each side): robot centerline, lane center,
        cross-road line at the tracked distance, mat edge."""
        import cv2
        scale = top.shape[0] / 48.0
        to_px = lambda x, y: (int(round((24 - y) * scale)), int(round((48 - x) * scale)))
        cv2.line(top, to_px(0, 0), to_px(48, 0), (160, 160, 160), 1)
        c = self.course
        road = self.road or {}
        lane = fuse_lane(road.get("lane_usb"), road.get("lane_front"))   # what the cameras see now
        if lane is not None:
            slope = np.tan(np.radians(lane["heading_deg"]))   # + = road to the left
            y0 = lane["center_in"]
            color = (0, 255, 0) if lane["source"] != "front" else (0, 200, 255)   # orange = front only
            cv2.line(top, to_px(0, y0), to_px(40, y0 + 40 * slope), color, 2)
        D = c.D
        if D is not None and -2 < D < 48:
            cv2.line(top, to_px(D, -24), to_px(D, 24), (255, 255, 0), 2)
            cv2.putText(top, f"cross {D:.0f}in", (4, max(12, to_px(D, 24)[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        E = c.mat.distance(c.odo)
        if E is not None and -2 < E < 48:
            cv2.line(top, to_px(E, -24), to_px(E, 24), (255, 0, 255), 2)
            cv2.putText(top, f"end mat {E:.0f}in", (4, min(top.shape[0] - 4, to_px(E, 24)[1] + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
        return top

    # ------------------------------------------------------------ loop
    def run(self):
        next_frame = time.monotonic()
        while not self.quit:
            now = time.monotonic()
            self.handle_inputs(now)
            latest = self.road_worker.latest()
            if latest is not None and "ready" not in latest:
                if "error" in latest:
                    print("road worker error:", latest["error"])
                else:
                    self.road = latest
            if self.sign_worker:
                sign = self.sign_worker.latest()
                if sign is not None and "error" not in sign:
                    self.sign = sign
            self.control(now)
            self.speech.tick(now)
            if now >= next_frame:
                next_frame = max(next_frame + 1 / self.args.fps, now)
                self.capture(now)
                self.show()
            else:
                time.sleep(0.003)


class Recorder:
    """front.mp4 + side.mp4 + screen.mp4 (the display) + log.csv in data/final_runs/<time>_<mode>/
    (replay_course.py reads it)."""

    def __init__(self, root, mode):
        import cv2
        from record_quiz3 import open_writer
        from camera_setup import FRONT_SIZE, SIDE_SIZE
        self.cv2 = cv2
        self.folder = Path(root) / f"{datetime.now():%Y%m%d_%H%M%S}_{mode}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.front = open_writer(cv2, self.folder / "front", 10, FRONT_SIZE)
        self.side = open_writer(cv2, self.folder / "side", 10, SIDE_SIZE)
        self.screen = open_writer(cv2, self.folder / "screen", 10, (800, 400))   # what the judges see
        self.blank = np.zeros((SIDE_SIZE[1], SIDE_SIZE[0], 3), np.uint8)
        self.log_file = (self.folder / "log.csv").open("w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(["frame", "time_s", "heading_rel_deg", "speed", "turn", "state", "phase",
                           "cross_in", "mat_in", "lane_in", "action", "vision_ms"])
        self.t0 = None
        print(f"Recording to {self.folder}")

    def write_screen(self, canvas):
        self.screen.write(canvas)

    def write(self, app, now):
        if app.frames["front"] is None:
            return
        self.t0 = now if self.t0 is None else self.t0
        self.front.write(app.frames["front"])
        self.side.write(app.frames["usb"] if app.frames["usb"] is not None else self.blank)
        c = app.course
        fmt = lambda v: "" if v is None else f"{v:.2f}"
        self.log.writerow([app.frame_id, f"{now - self.t0:.3f}", fmt(app.heading), app.applied[0], app.applied[1],
                           c.state, c.phase, fmt(c.D), fmt(c.mat.distance(c.odo)), fmt(c.lane.center_in),
                           c.action or "", (app.road or {}).get("ms", "")])

    def close(self):
        self.front.release()
        self.side.release()
        self.screen.release()
        self.log_file.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--execute", action="store_true", help="enable motors")
    parser.add_argument("--mode", choices=MODES, default="lane")
    parser.add_argument("--speed", type=int, default=24, help="forward command on open road")
    parser.add_argument("--slow-speed", type=int, default=22, help="forward command through intersections")
    parser.add_argument("--max-turn", type=int, default=20, help="steering limit while driving")
    parser.add_argument("--lane-gain", type=float, default=Settings.lane_gain,
                        help="degrees of aim per inch off center (higher = centers faster, may weave)")
    parser.add_argument("--trim-in", type=float, default=Settings.center_trim_in,
                        help="higher = robot drives further RIGHT, lower = further LEFT (inches)")
    parser.add_argument("--ui", choices=("fsd", "classic"), default="fsd",
                        help="screen: drawn road + large cameras (fsd), or the Dec 13 layout (classic)")
    parser.add_argument("--smooth-turns", action="store_true",
                        help="signed LEFT/RIGHT as a driving arc (no stop at the turn point; "
                             "Final Requirements 7.4 asks for the stop, so off by default)")
    parser.add_argument("--pause-s", type=float, default=4.0, help="PAUSE sign stop (judged 3-5 s)")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--volume", type=float, default=1.0)
    parser.add_argument("--record", action="store_true", help="save video + log to data/final_runs/")
    parser.add_argument("--windowed", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.speed <= 40 or not 0 <= args.slow_speed <= 40 or not 0 <= args.max_turn <= 40:
        parser.error("--speed, --slow-speed and --max-turn must be 0-40")
    if not 3.0 <= args.pause_s <= 5.0:
        parser.error("--pause-s must be 3-5 s (the judge sheet)")

    cameras, imu, saber, pad, display, announcer, road, signs, recorder = {}, None, None, None, None, None, None, None, None
    previous = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}

    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    for s in previous:
        signal.signal(s, terminate)
    code = 0
    try:
        from announcer import Announcer
        from calibrate_cameras import open_camera_pair
        from display import RobotDisplay
        from record_quiz3 import Pad
        from road_worker import RoadWorker
        from sign_service import SignWorker

        road = RoadWorker()           # start early: loading overlaps the rest of setup
        signs = SignWorker()
        display = RobotDisplay(fullscreen=not args.windowed, fps=30, size=(800, 480), bg_color=(0, 0, 0))
        display.set_status("Starting... (first run renders the voice phrases)", position="top",
                           bg_color=(0, 0, 0), text_color=(255, 255, 255))
        display.set_buttons(BUTTONS, position="bottom")
        announcer = Announcer(all_phrases(), volume=args.volume)
        speech = SpeechQueue(announcer)
        try:
            pad = Pad(wait_s=20)
            print(f"Controller: {pad.name}")
        except Exception as exc:
            print(f"WARNING: no PS controller ({exc}); touchscreen buttons only.")
        opened = open_camera_pair(("usb", "front"))
        if "front" not in opened:
            raise RuntimeError("front camera did not open")
        if "usb" not in opened:
            print("WARNING: top (usb) camera did not open: lane and intersection need it.")
        front_camera = opened["front"][0]
        metadata = front_camera.capture_metadata()
        if "ColourGains" in metadata:   # same white-balance lock as the recordings
            front_camera.set_controls({"AwbEnable": False, "ColourGains": metadata["ColourGains"]})
        cameras = dict(opened)
        try:
            from imu_controller import IMUDevice
            imu = IMUDevice()
        except Exception as exc:
            print(f"WARNING: IMU unavailable ({exc}); the robot will not drive.")
        if args.execute:
            from sabertooth import Sabertooth
            saber = Sabertooth()
            if saber.ser is None or not saber.ser.is_open:
                raise RuntimeError("Motor serial port unavailable")
            saber.stop()
            saber.set_auto_stop(200)   # motors stop by themselves if commands stop
            saber.set_ramping(8)
        if args.record:
            recorder = Recorder("data/final_runs", args.mode)
        deadline = time.monotonic() + 30
        while road.latest() is None and time.monotonic() < deadline:   # worker loaded
            time.sleep(0.1)
        display.set_status("", position="top", bg_color=(0, 0, 0), text_color=(255, 255, 255))
        speech.add("Ready", time.monotonic())
        print("Ready." + ("" if saber else " Motors are OFF (add --execute)."))
        App(args, display, pad, cameras, imu, saber, speech, road, signs, recorder).run()
    except KeyboardInterrupt:
        print("\nStopping.")
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"final_app failed: {exc!r}", file=sys.stderr)
        code = 1
    finally:
        if saber is not None:          # motors first
            for action in (saber.stop, saber.close):
                try:
                    action()
                except Exception as exc:
                    print(f"Motor cleanup warning: {exc}", file=sys.stderr)
        if recorder is not None:
            recorder.close()
        for camera in cameras.values():
            if camera is not None and not any(camera[0] is hung for hung in HUNG):
                try:
                    with_timeout(camera[0].stop, 5)
                    with_timeout(camera[0].close, 5)
                except Exception:
                    pass
        if imu is not None and not any(imu is hung for hung in HUNG):
            try:
                with_timeout(imu.close, 5)
            except Exception:
                pass
        for closer in (road, signs, display):
            if closer is not None:
                try:
                    closer.close()
                except Exception:
                    pass
        if pad is not None:
            pad.close()
        if announcer is not None:
            try:
                announcer.close()
            except Exception:
                pass
        for s, handler in previous.items():
            signal.signal(s, handler)
    return code


if __name__ == "__main__":
    code = main()
    if HUNG:
        sys.stdout.flush()
        os._exit(code)
    sys.exit(code)
