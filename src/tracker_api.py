# src/tracker_api.py
from typing import List
import numpy as np

class Track:
    __slots__ = ("track_id","cls","xyxy","age","hits","misses",
                 "bev_pt","history_bev","feat",
                 "state","first_seen_s","last_seen_s",
                 "mask","shape_vec")
    def __init__(self, tid, cls, xyxy, bev_pt, now_s=0.0):
        self.track_id = tid
        self.cls = cls
        self.xyxy = np.array(xyxy, dtype=float)
        self.age = 0
        self.hits = 1
        self.misses = 0
        self.bev_pt = bev_pt
        self.history_bev = [bev_pt]
        self.feat = None
        self.state = "tentative"
        self.first_seen_s = float(now_s)
        self.last_seen_s = float(now_s)
        self.mask = None       # np.uint8 full-res binary mask
        self.shape_vec = None  # np.float32[7]

class BaseTracker:
    def update(self, detections, bev_points, **kwargs) -> List[Track]:
        raise NotImplementedError

