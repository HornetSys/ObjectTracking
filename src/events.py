# src/events.py
from dataclasses import dataclass, field
from typing import Dict, List
from .geometry import seg_intersect, point_in_polygon

@dataclass
class Event:
    t: float
    type: str
    id: int
    cls: str
    extra: dict = field(default_factory=dict)

class EventEngine:
    """
    Keeps running counters and emits events based on BEV footpoint motion.
    - count_lines: name -> [[x1,y1],[x2,y2]]
    - rois: name -> [[x,y], ...]
    """
    def __init__(self, count_lines: Dict[str, List[List[float]]], rois: Dict[str, List[List[float]]]):
        self.count_lines = {k: (tuple(v[0]), tuple(v[1])) for k, v in (count_lines or {}).items()}
        self.rois = {k: [tuple(p) for p in poly] for k, poly in (rois or {}).items()}
        self.counted_flags = {}   # (track_id, line_name) -> bool
        self.inside_roi = {}      # (track_id, roi_name) -> bool
        self.counters = {f"{k}_crossings": 0 for k in self.count_lines.keys()}
        self.counters.update({f"{k}_entries": 0 for k in self.rois.keys()})
        self.events: List[Event] = []

    def update_track(self, t_sec: float, track_id: int, cls: str, prev_pt, curr_pt):
        # Lines (crossing detection)
        for name, (a, b) in self.count_lines.items():
            key = (track_id, name)
            if prev_pt is not None and seg_intersect(prev_pt, curr_pt, a, b):
                if not self.counted_flags.get(key, False):
                    self.counters[f"{name}_crossings"] += 1
                    self.counted_flags[key] = True
                    self.events.append(Event(t_sec, "crossed_line", track_id, cls, {"line": name}))

        # ROIs (enter/exit detection)
        for name, poly in self.rois.items():
            was_in = self.inside_roi.get((track_id, name), False)
            is_in = point_in_polygon(curr_pt, poly)
            if (not was_in) and is_in:
                self.counters[f"{name}_entries"] += 1
                self.events.append(Event(t_sec, "entered_roi", track_id, cls, {"roi": name}))
            if was_in and (not is_in):
                self.events.append(Event(t_sec, "exited_roi", track_id, cls, {"roi": name}))
            self.inside_roi[(track_id, name)] = is_in

