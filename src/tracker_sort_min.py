# src/tracker_sort_min.py
import numpy as np
from .tracker_api import Track, BaseTracker

def iou(a, b):
    """IoU of two [x1,y1,x2,y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / (area + 1e-9)

class SimpleSORT(BaseTracker):
    """
    Minimal SORT-like tracker with:
      - Greedy IoU association (per class).
      - Track lifecycle: tentative -> confirmed.
      - Timestamp-aware pruning to reduce "ghost" boxes.

    Notes:
      * Use a stronger tracker (BoTSORT/StrongSORT) for crowded scenes or ID stability.
      * This tracker does NOT use a Kalman Filter; it’s deliberately simple.
    """

    def __init__(self, iou_thres=0.2, max_age=12, min_hits=3):
        """
        Args:
            iou_thres: minimum IoU to match a detection to a track.
            max_age: max consecutive misses (frames) before a track is pruned.
            min_hits: number of hits before a track becomes 'confirmed'.
        """
        self.iou_thres = float(iou_thres)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.next_id = 1
        self.tracks = []

    def update(self, detections, bev_points, frame_bgr=None, now_s: float = 0.0, max_disappeared_s: float | None = None):
        """
        Update tracker with the current frame detections.

        Args:
            detections: list of detector_yolov11.Detection (must have .cls, .xyxy).
            bev_points: list of (x, y) BEV footpoints corresponding to detections.
            frame_bgr: (unused here; kept for API parity with BoTSORT).
            now_s: current timestamp (seconds) at this sampled frame.
            max_disappeared_s: if set, also prune tracks not seen for > this many seconds.

        Returns:
            List[Track]: the active tracks after update.
        """
        # 0) Aging: every track gets older and accrues a miss by default
        for t in self.tracks:
            t.age += 1
            t.misses += 1

        # 1) Greedy IoU association (within class)
        unmatched = list(range(len(detections)))
        for t in self.tracks:
            best_j, best_iou = -1, 0.0
            for j in unmatched:
                d = detections[j]
                if d.cls != t.cls:
                    continue
                i = iou(t.xyxy, d.xyxy)
                if i > best_iou:
                    best_iou, best_j = i, j
            if best_j >= 0 and best_iou >= self.iou_thres:
                # Match: update track with detection info
                d = detections[best_j]
                t.xyxy = d.xyxy
                t.bev_pt = bev_points[best_j]
                t.history_bev.append(t.bev_pt)
                t.hits += 1
                t.misses = 0
                t.last_seen_s = float(now_s)

                # Confirm tentative tracks after enough hits
                if t.state == "tentative" and t.hits >= self.min_hits:
                    t.state = "confirmed"

                unmatched.remove(best_j)

        # 2) Create new tracks for unmatched detections (start as tentative)
        for j in unmatched:
            d = detections[j]
            t = Track(self.next_id, d.cls, d.xyxy, bev_points[j], now_s=now_s)
            # Track starts as tentative in Track.__init__
            self.tracks.append(t)
            self.next_id += 1

        # 3) Prune stale tracks: too many misses OR gone too long in seconds
        if max_disappeared_s is not None:
            keep = []
            for t in self.tracks:
                too_old_frames = t.misses > self.max_age
                too_old_time = (now_s - t.last_seen_s) > max_disappeared_s
                if not (too_old_frames or too_old_time):
                    keep.append(t)
            self.tracks = keep
        else:
            self.tracks = [t for t in self.tracks if t.misses <= self.max_age]

        return self.tracks

