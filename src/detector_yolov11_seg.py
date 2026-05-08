# src/detector_yolov11_seg.py
from typing import List, Optional, Set
import numpy as np
import cv2

class SegDetection:
    __slots__ = ("cls","xyxy","conf","mask","shape_vec")
    def __init__(self, cls: str, xyxy, conf: float, mask: np.ndarray):
        self.cls = cls
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = float(conf)
        self.mask = mask.astype(np.uint8)  # 0/1 in full image coords
        # 7D Hu moments (log scale) as a compact, stable shape descriptor
        m = cv2.moments(self.mask, binaryImage=True)
        hu = cv2.HuMoments(m).flatten()
        # log transform for scale invariance
        self.shape_vec = np.sign(hu) * np.log1p(np.abs(hu))

class Yolov11SegDetector:
    """
    Ultralytics YOLOv11-seg wrapper that returns SegDetection with full-res binary masks.
    """
    def __init__(
        self,
        weights: str = "yolo11n-seg.pt",
        conf_thres: float = 0.30,
        classes_considered: Optional[list] = None,
        device: Optional[str] = None,
        imgsz: int = 640
    ):
        self.conf_thres = float(conf_thres)
        self.classes_considered: Optional[Set[str]] = set(classes_considered) if classes_considered else None
        self.device = device
        self.imgsz = int(imgsz)

        from ultralytics import YOLO
        self.model = YOLO(weights)
        if self.device:
            try: self.model.to(self.device)
            except Exception: pass

        names = getattr(self.model, "names", None)
        self.names = {int(k): v for k, v in (names.items() if isinstance(names, dict) else enumerate(names or []))}

    def infer(self, frame_bgr) -> List[SegDetection]:
        # Run segmentation model
        res = self.model.predict(frame_bgr, conf=self.conf_thres, iou=0.6,
                                 imgsz=self.imgsz, verbose=False, device=self.device)[0]
        dets: List[SegDetection] = []
        if res is None or res.boxes is None or len(res.boxes) == 0:
            return dets

        H, W = frame_bgr.shape[:2]
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)

        # res.masks.data: (N, mH, mW) in model space → resize to (H, W)
        masks = None
        if getattr(res, "masks", None) is not None and res.masks is not None:
            mdata = res.masks.data  # torch.Tensor (N, mH, mW)
            masks = mdata.cpu().numpy()
        else:
            masks = np.zeros((len(boxes), H, W), dtype=np.uint8)

        for i, (xyxy, cf, ci) in enumerate(zip(boxes, confs, classes)):
            cname = self.names.get(int(ci), str(int(ci)))
            if (self.classes_considered is not None) and (cname not in self.classes_considered):
                continue
            # upscale mask to frame size and binarize
            if masks is not None and len(masks) > 0:
                m = masks[i]
                m_full = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
                m_bin = (m_full >= 0.5).astype(np.uint8)
            else:
                # fall back to bbox-as-mask
                m_bin = np.zeros((H, W), dtype=np.uint8)
                x1,y1,x2,y2 = map(int, xyxy)
                m_bin[max(0,y1):max(0,y2), max(0,x1):max(0,x2)] = 1

            dets.append(SegDetection(cname, xyxy, float(cf), m_bin))
        return dets

