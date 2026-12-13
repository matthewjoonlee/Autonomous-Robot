"""Replay a recording through the final course logic (perception + decisions, no motors).

    python replay_course.py data/quiz3_recordings/sign_right_20261212_162306 --mode one
    python replay_course.py data/final_runs/<run> --mode full

The robot in a recording moved the way it was driven then, not the way the
controller would drive it now, so this checks perception and phase/announcement
decisions along the recorded path: what the controller would have said and when,
with the cross-road distance at that moment. Prints each phase change and phrase,
and every Nth frame's status (--every).
"""

import argparse
import csv
from pathlib import Path


def load_log(folder):
    folder = Path(folder)
    for name in ("frames.csv", "log.csv"):
        path = folder / name
        if path.exists():
            return list(csv.DictReader(path.open()))
    raise SystemExit(f"No frames.csv / log.csv in {folder}")


def replay(folder, mode="full", every=0, sign_flag=True, quiet=False):
    from course import Course, describe
    from road_view import read_recording
    from road_worker import RoadService
    from sign_service import SignService
    rows = load_log(folder)
    road, signs = RoadService(), SignService()
    course = Course(mode)
    events = []
    started = False
    for k, front, near in read_recording(folder):
        if k >= len(rows):
            break
        row = rows[k]
        t = float(row.get("time_s") or row.get("t") or 0)
        heading = row.get("heading_rel_deg") or row.get("heading")
        heading = float(heading) if heading not in (None, "") else None
        applied = (int(float(row.get("speed") or 0)), int(float(row.get("turn") or 0)))
        result = road.process(k, t, near, front)
        sign = signs.process(k, t, front)["label"] if sign_flag else None
        if not started and heading is not None:
            course.start(t, heading)
            started = True
        before = course.phase
        course.update(t, heading, applied, result, sign)
        for phrase in course.say:
            events.append((k, t, "say", phrase, course.D))
            if not quiet:
                print(f"{k:5d} {t:6.1f}s  SAY   {phrase:28s} cross {fmt(course.D)}  state {course.state}")
        course.say.clear()
        if course.phase != before and not quiet:
            print(f"{k:5d} {t:6.1f}s  PHASE {course.phase:28s} cross {fmt(course.D)}")
        if every and k % every == 0 and not quiet:
            print(f"{k:5d} {t:6.1f}s  {describe(course)}  cmd {course.command}  ms {result['ms']}")
    if not quiet:
        print("speeds learned (in/s per command):",
              {c: round(v, 2) for c, v in course.odo.speeds.items()})
    return course, events


def fmt(x):
    return "  --  " if x is None else f"{x:+6.1f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--mode", choices=("lane", "one", "full"), default="full")
    parser.add_argument("--every", type=int, default=0)
    args = parser.parse_args(argv)
    replay(args.recording, args.mode, args.every)


if __name__ == "__main__":
    main()
