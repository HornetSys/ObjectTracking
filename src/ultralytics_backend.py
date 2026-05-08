# src/ultralytics_backend.py
from __future__ import annotations
from typing import List, Optional, Tuple
import numpy as np
import torch

from ultralytics import YOLO

from .tracker_api import Track, BaseTracker  # your existing API

# tiny color-safe clamp
def _int(v): return int(max(0, min(10**9, v)))

class UltralyticsBoTSORTBackend(BaseTracker):
    """
    Uses Ultralytics' built-in detector+tracker (BoT-SORT or BoT-SORT-ReID) per call.
    Returns your Track objects so downstream code stays the same.
    """
    def __init__(
        self,
        weights: str = "yolo11s.pt",
        tracker_yaml: str = "botsort_reid.yaml",   # 'botsort.yaml' or 'botsort_reid.yaml'
        conf: float = 0.35,
        iou: float = 0.6,
        imgsz: int = 640,
        classes_considered: Optional[list] = None,
        top_k: int = 50,
        device: Optional[str] = None,
    ):
        self.model = YOLO(weights)
        try:
            if device:
                self.model.to(device)
        except Exception:
            pass
        self.tracker_yaml = tracker_yaml
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.classes_considered = set(classes_considered) if classes_considered else None
        self.top_k = int(top_k)

        # cache names
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            self.names = {int(k): v for k, v in names.items()}
        elif isinstance(names, list):
            self.names = {i: n for i, n in enumerate(names)}
        else:
            self.names = {}

        self.tracks: List[Track] = []   # last returned list (not stateful across frames except IDs)

    def _allowed(self, cls_name: str) -> bool:
        if self.classes_considered is None: return True
        return (cls_name in self.classes_considered)

    def update(
        self,
        detections,           # ignored: this backend does its own detect+track
        bev_points,           # ignored on call; we will compute post-hoc in pipeline
        frame_bgr,            # required
        now_s: float = 0.0,
        max_disappeared_s: Optional[float] = None
    ) -> List[Track]:

        # Run Ultralytics detector+tracker on the given frame
        results = self.model.track(
            source=frame_bgr,
            persist=True,
            tracker=self.tracker_yaml,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False
        )

        r = results[0]
        out_tracks: List[Track] = []
        if r.boxes is None or len(r.boxes) == 0:
            self.tracks = []
            return self.tracks

        ids   = r.boxes.id
        boxes = r.boxes.xyxy
        confs = r.boxes.conf
        clss  = r.boxes.cls

        # If tracker didn't populate IDs, fallback to a monotonic counter per frame
        if ids is None:
            ids = torch.arange(0, len(boxes), device=boxes.device)

        ids   = ids.int().cpu().tolist()
        boxes = boxes.cpu().numpy()
        confs = confs.cpu().numpy()
        clss  = clss.int().cpu().tolist()

        # order by confidence and keep top_k
        order = np.argsort(-confs)[: self.top_k]

        for j in order:
            tid   = int(ids[j])
            x1, y1, x2, y2 = boxes[j].tolist()
            conf  = float(confs[j])
            cls_id= int(clss[j])
            label = self.names.get(cls_id, str(cls_id))

            if not self._allowed(label):
                continue

            # Create a Track compatible with your pipeline
            t = Track(
                tid,
                label,
                np.array([x1, y1, x2, y2], dtype=float),
                bev_pt=(0.0, 0.0),   # pipeline will overwrite after BEV warp
                now_s=now_s
            )
            t.state = "confirmed"
            # stash a feature-less track (Ultralytics holds ID internally)
            out_tracks.append(t)

        self.tracks = out_tracks
        return self.tracks

