# Autonomous robot (Robotics Studio)

The final demo checklist and plan are in [FINAL_DEMO.md](FINAL_DEMO.md).

All Python scripts stay in this top folder, because they import each other by name. Run them from here (`~/code` on the Pi).

## Folders

| Folder | Contents |
| --- | --- |
| [data/](data/) | Everything the robot recorded or measured: recordings (`quiz3_recordings/`), final-app runs (`final_runs/`), older test results, logs, snapshots |
| [camera_calibration/](camera_calibration/) | Live camera calibration (`front.json`, `usb.json`, `road.json`), updated by every session check |
| [docs/](docs/) | Earlier plans and notes, plus the printable calibration checkerboards |
| [cad/](cad/) | 3D-printable camera mounts (STL) |
| [tests/](tests/) | Automated tests: `python -m unittest discover -s tests` |
| `course-materials/` | Canvas files: slides, judge sheets, signs (not committed) |
| `sounds/` | Cached voice phrases (made automatically, not committed) |

## Scripts for the final

| Script | Use |
| --- | --- |
| `final_app.py` | **The final program**: lane (Station 3), one intersection (Station 4), full course (Station 5) |
| `robot_controller.py` | Manual PS5 driving (Station 2) |
| `calibrate_cameras.py` | Every session: `check` on a straight road; `aim` to re-aim a bumped camera |
| `record_quiz3.py` | Record both cameras while driving with the controller (L2/R2 = 90° IMU turns) |
| `replay_course.py` | Run a recording through the final program's decisions, without motors |
| `road_view.py` | Measurements in inches from the top-down view: lane, cross road, black mat |
| `road_worker.py` | Runs `road_view` in its own process for `final_app.py` |
| `course.py` | Decisions: lane following, intersection stages, sign actions, end mat |
| `motion.py` | Turn and steering math (IMU 90° turn, lane steering) |
| `sign_service.py` | Sign reading (LEFT / RIGHT / STRAIGHT / PAUSE) |
| `camera_calibration.py`, `road_alignment.py`, `camera_setup.py` | Camera calibration library and camera settings |

## Hardware and support modules

`sabertooth.py` (motors), `imu_controller.py`, `display.py`, `ui.py`, `announcer.py`, `usb_sound_controller.py`, `ps5_controller.py`, `annotations.py`, `capture_quiz3.py` (camera helpers), `calibrate_track.py` and `capture_side_camera.py` (camera selection), `test_imu.py`, `motor_check.py`, `calibrate_motors.py`, `sound_test.py`.

## Earlier quizzes (kept, not used by the final)

`lane_app.py`, `quiz3_autonomous.py`, `lane_center.py` (+ `lane_center*.json`), `track_vision.py`, `quiz3_app.py`, `quiz3_course.py`, `location_service.py` (+ `location_reference.npz`), `build_location_reference.py`, `replay_run.py`, `run_metrics.py`, `run_recording.py`, `camera_fov_check.py`, `capture_mounts.py`, `test_display.py`. These used the old camera mounts and pixel calibrations.
