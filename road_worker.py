"""Road perception service: frames in, small measurements out (separate process).

One job = the newest pair of frames (top/near camera, front camera). The result:

    lane_usb, lane_front   road_view lane dicts (center_in, heading_deg, ...) or None
    cross                  road_view.CrossRoad result (x_in, left, right) or None
    mat                    road_view.EndMat result (near_in, depth_in) or None
    top                    small top-down picture for the display (BGR, ~144 x 144)
    ms                     processing time

It reports evidence only: no decisions, no motor commands (Week 10/14). Latest-frame
queues: under load old frames are dropped, never queued up.
"""

import time


class RoadService:
    def __init__(self):
        from road_view import CameraLane, CrossRoad, EndMat
        self.lanes = {"usb": CameraLane("usb"), "front": CameraLane("front")}
        self.cross = CrossRoad()
        self.mat = EndMat()

    def process(self, frame_id, timestamp, near, front):
        import cv2
        start = time.perf_counter()
        top = self.cross.view.render([near, front], grid_in=0)
        result = {
            "frame_id": frame_id, "timestamp": timestamp,
            "lane_usb": self.lanes["usb"].measure(near),
            "lane_front": self.lanes["front"].measure(front),
            "cross": self.cross.measure(near, front, top=top),
            "mat": self.mat.measure(near, front),
            "top": cv2.resize(top, (top.shape[1] // 2, top.shape[0] // 2), interpolation=cv2.INTER_AREA),
        }
        result["ms"] = round((time.perf_counter() - start) * 1000)
        return result


def _put_latest(q, item):
    import queue
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


def _worker_main(jobs, results, control):
    import queue
    import cv2
    cv2.setNumThreads(1)   # leave CPU for the camera drivers and the control loop
    service = RoadService()
    _put_latest(results, {"ready": True})
    while True:
        try:
            if control.get_nowait() == "stop":
                return
        except queue.Empty:
            pass
        try:
            frame_id, timestamp, near, front = jobs.get(timeout=0.1)
        except queue.Empty:
            continue
        try:
            _put_latest(results, service.process(frame_id, timestamp, near, front))
        except Exception as exc:
            _put_latest(results, {"frame_id": frame_id, "timestamp": timestamp, "error": repr(exc)})


class RoadWorker:
    """RoadService in its own process."""

    def __init__(self):
        import multiprocessing as mp
        context = mp.get_context("spawn")
        self.jobs = context.Queue(maxsize=1)
        self.results = context.Queue(maxsize=1)
        self.control = context.Queue()
        self.process = context.Process(target=_worker_main, daemon=True,
                                       args=(self.jobs, self.results, self.control))
        self.process.start()

    def submit(self, frame_id, timestamp, near, front):
        _put_latest(self.jobs, (frame_id, timestamp, near, front))

    def latest(self):
        import queue
        try:
            return self.results.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        self.control.put("stop")
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.terminate()
        for q in (self.jobs, self.results, self.control):
            q.close()
            q.cancel_join_thread()
