from pydantic import BaseModel, Field
from typing import Dict, List, Tuple, Optional

class Narrative(BaseModel):
    video_id: str
    duration_s: float
    fps_sampled: float
    space: str = "BEV"
    classes_considered: List[str]
    lines: Dict[str, List[List[float]]]
    rois: Dict[str, List[List[float]]]
    tracks: List[dict] = Field(default_factory=list)
    events: List[dict] = Field(default_factory=list)
    counters: Dict[str,int] = Field(default_factory=dict)

def tracks_to_dict(tracks):
    out=[]
    for t in tracks:
        out.append({
            "id": t.track_id,
            "class": t.cls,
            "last_bev": list(map(float, t.bev_pt)),
            "len": len(t.history_bev)
        })
    return out

def events_to_dict(events):
    return [{"t":e.t, "type":e.type, "id":e.id, "class":e.cls, **e.extra} for e in events]

