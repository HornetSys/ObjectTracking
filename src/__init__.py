"""
Video2LLM package (lazy exports to avoid circular/early import issues).
"""

__all__ = [
    "EventEngine",
    "Yolov11Detector",
    "SimpleSORT",
    "Narrative",
    "bbox_bottom_center_xyxy",
    "warp_point_H",
]

def __getattr__(name):
    if name == "EventEngine":
        from .events import EventEngine
        return EventEngine
    if name == "Yolov11Detector":
        from .detector_yolov11 import Yolov11Detector
        return Yolov11Detector
    if name == "SimpleSORT":
        from .tracker_sort_min import SimpleSORT
        return SimpleSORT
    if name == "Narrative":
        from .narrative import Narrative
        return Narrative
    if name == "bbox_bottom_center_xyxy":
        from .geometry import bbox_bottom_center_xyxy
        return bbox_bottom_center_xyxy
    if name == "warp_point_H":
        from .geometry import warp_point_H
        return warp_point_H
    raise AttributeError(f"module 'src' has no attribute {name!r}")

