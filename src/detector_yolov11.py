
# src/detector_yolov11.py
from typing import List, Optional, Set
import numpy as np

class Detection:
    __slots__ = ("cls","xyxy","conf")
    def __init__(self, cls: str, xyxy, conf: float):
        self.cls = cls
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = float(conf)

class Yolov11Detector:
    def __init__(
        self,
        weights: str = "yolo11m.pt",
        conf_thres: float = 0.50,
        classes_considered: Optional[list] = None,
        device: Optional[str] = None,
        imgsz: int = 960
    ):
        _DEFAULT_CLASSES = ["person", "cyclist", "bicycle"]
        self.conf_thres = float(conf_thres)
        effective = classes_considered if classes_considered else _DEFAULT_CLASSES
        self.classes_considered: Optional[Set[str]] = set(effective)
        self.device = device
        self.imgsz = int(imgsz)
        self.class_min_conf = {}
        try:
            from ultralytics import YOLO
        except Exception as e:
            raise RuntimeError("Ultralytics not installed. Add 'ultralytics' to requirements and pip install it.") from e
        self.model = YOLO(weights)
        if self.device is not None:
            try:
                self.model.to(self.device)
            except Exception:
                pass
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            self.names = {int(k): v for k, v in names.items()}
        elif isinstance(names, list):
            self.names = {i: n for i, n in enumerate(names)}
        else:
            self.names = {}
       
    def infer(self, frame_bgr) -> List['Detection']:
        # imgsz helps small objects; you can raise to 960/1280 if needed
        res = self.model.predict(
            frame_bgr,
            conf=self.conf_thres,
            iou=0.35,
            imgsz=self.imgsz,
            verbose=False,
            device=self.device
        )[0]

        dets: List[Detection] = []
        if res is None or res.boxes is None or len(res.boxes) == 0:
            return dets

        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)

        for xyxy, cf, ci in zip(boxes, confs, classes):
            cname = self.names.get(ci, str(ci))
            # If classes_considered is None → accept all classes
            if (self.classes_considered is not None) and (cname not in self.classes_considered):
                continue
            floor = self.class_min_conf.get(cname, self.conf_thres)
            if cf < floor:
                continue
            dets.append(Detection(cname, xyxy, float(cf)))

        # If nothing survived filtering, print top-5 raw boxes for debug
        if (self.classes_considered is not None) and (len(dets) == 0) and len(confs) > 0:
            top = np.argsort(-confs)[:5]
            dbg = [(self.names.get(int(classes[i]), str(int(classes[i]))), float(confs[i])) for i in top]
            print(f"[detector] Filtered out all detections by class. Top raw: {dbg}")

        return dets

