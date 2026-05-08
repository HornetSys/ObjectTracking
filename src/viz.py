# src/viz.py
import cv2, time, numpy as np
from typing import Dict, List, Tuple, Optional

# ---------- Watch-zone helpers ----------

def _scale_norm_points(norm_pts, W, H):
    return [(int(x*W), int(y*H)) for (x, y) in norm_pts]

def _rect_to_poly(rect):
    x1,y1,x2,y2 = rect
    return [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]

def _point_in_rect(px, py, rx1, ry1, rx2, ry2):
    return (rx1 <= px <= rx2) and (ry1 <= py <= ry2)

def _bbox_anchor_points(x1,y1,x2,y2):
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    return {
        "bottom_center": (cx, y2),
        "bottom_left":   (x1, y2),
        "bottom_right":  (x2, y2),
        "center":        (cx, cy),
    }

def _zone_point_test(pt, zone_rect, zone_poly):
    px, py = pt
    if zone_rect is not None:
        x1,y1,x2,y2 = zone_rect
        return _point_in_rect(px, py, x1,y1,x2,y2)
    else:
        return cv2.pointPolygonTest(np.array(zone_poly, np.int32), (int(px), int(py)), False) >= 0

def bbox_hits_zone(xyxy, zone_rect, zone_poly):
    x1,y1,x2,y2 = xyxy
    if zone_rect is not None:
        zx1,zy1,zx2,zy2 = zone_rect
        if x2 < zx1 or x1 > zx2 or y2 < zy1 or y1 > zy2:
            return False
        return True
    else:
        rect_poly = np.array(_rect_to_poly((x1,y1,x2,y2)), np.float32)
        zone_poly_np = np.array(zone_poly, np.float32)
        inter_area, _ = cv2.intersectConvexConvex(
            cv2.convexHull(rect_poly), cv2.convexHull(zone_poly_np)
        )
        return inter_area > 0.0

def bbox_anchor_hits_zone(xyxy, zone_rect, zone_poly, anchor_kind="bottom_center"):
    x1,y1,x2,y2 = xyxy
    anchors = _bbox_anchor_points(x1,y1,x2,y2)
    pt = anchors.get(anchor_kind, anchors["bottom_center"])
    return _zone_point_test(pt, zone_rect, zone_poly)

# ---------- Renderer ----------
class OverlayMinimal:
    """
    Draw current tracked boxes with class + Track ID.
    No history, no extra info.
    """
    def __init__(
        self,
        frame_size: Tuple[int, int],
        thickness: int = 2,
        font_scale: float = 0.6,
    ):
        self.W, self.H = frame_size
        self.thickness = thickness
        self.font_scale = font_scale

    def draw(self, frame_bgr, tracks: List, now_s: float):
        for t in tracks:
            # Skip non-confirmed tracks (optional)
            if getattr(t, "state", "confirmed") != "confirmed":
                continue

            x1, y1, x2, y2 = map(int, t.xyxy)

            # Color by track ID for stability
            color = (
                (37 * t.track_id) % 255,
                (17 * t.track_id) % 255,
                (29 * t.track_id) % 255,
            )

            # Draw rectangle
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, self.thickness)

            # Draw label "class #ID"
            label = f"{t.cls} #{t.track_id}"
            cv2.putText(
                frame_bgr,
                label,
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                color,
                2,
                cv2.LINE_AA,
            )
        return frame_bgr


class OverlayRenderer:
    """
    Draws:
      - Detection boxes (optional) with class + confidence (thin lines).
      - Track boxes with IDs (only confirmed & recently seen).
      - Optional watch zone (rect or polygon) with translucent fill.
      - HUD: fps/time/counters + legend.
    """
    def __init__(
        self,
        frame_size: Tuple[int,int],
        sample_fps: float,
        zone_mode: str = "poly",  # "rect" | "poly"
        zone_norm_rect: Tuple[Tuple[float,float], Tuple[float,float]] = ((0.2,0.5),(0.6,0.9)),
        zone_norm_poly: List[Tuple[float,float]] = ((0.35,0.7),(0.58,0.7),(0.58,0.75),(0.15,0.75)),
        zone_tag: str = "CROSSWALK_ZONE",
        zone_hit_mode: str = "anchor",     # "anchor" | "bbox"
        anchor_kind: str = "bottom_center",# "bottom_center" | "bottom_left" | "bottom_right" | "center"
        recent_secs: float = 0.5,
        font_scale: float = 0.5,
        thick: int = 2,
        color_box_tracks: Tuple[int,int,int] = (0,255,0),
        color_box_dets: Tuple[int,int,int] = (255,0,0),
        color_zone: Tuple[int,int,int] = (0,165,255),
        show_detections: bool = True
    ):
        self.W, self.H = frame_size
        self.sample_fps = max(1e-6, sample_fps)

        self.zone_mode = zone_mode
        self.zone_tag = zone_tag
        self.zone_hit_mode = zone_hit_mode
        self.anchor_kind = anchor_kind
        self.recent_secs = recent_secs
        self.font_scale = font_scale
        self.thick = thick
        self.color_box_tracks = color_box_tracks
        self.color_box_dets = color_box_dets
        self.color_zone = color_zone
        self.show_detections = show_detections

        if zone_mode == "rect":
            (x1n,y1n),(x2n,y2n) = zone_norm_rect
            x1, y1 = int(x1n*self.W), int(y1n*self.H)
            x2, y2 = int(x2n*self.W), int(y2n*self.H)
            x1, x2 = sorted((max(0,x1), min(self.W-1,x2)))
            y1, y2 = sorted((max(0,y1), min(self.H-1,y2)))
            self.zone_rect = (x1,y1,x2,y2)
            self.zone_poly = None
        else:
            self.zone_rect = None
            self.zone_poly = _scale_norm_points(zone_norm_poly, self.W, self.H)

        self._fps_smooth = None
        self._t_prev = None
        self.zone_inside_ids = set()

    def draw_frame(
        self,
        frame_bgr,
        tracks,
        now_s: float,
        counters: Optional[Dict[str,int]] = None,
        title: Optional[str] = None,
        detections: Optional[List] = None
    ):
        """
        detections: list of Detection objects (with .xyxy, .cls, .conf)
        """
        self._draw_zone(frame_bgr)
        if self.show_detections and detections:
            self._draw_detections(frame_bgr, detections)
        #self._draw_tracks(frame_bgr, tracks, now_s)
        #self._draw_hud(frame_bgr, now_s, counters or {}, title=title, show_legend=True)
        return frame_bgr

    def zone_hit(self, xyxy):
        if self.zone_rect is None and self.zone_poly is None:
            return False
        if self.zone_hit_mode == "bbox":
            return bbox_hits_zone(xyxy, self.zone_rect, self.zone_poly)
        else:
            return bbox_anchor_hits_zone(xyxy, self.zone_rect, self.zone_poly, self.anchor_kind)

    # ----- internals -----

    def _draw_zone(self, frame):
        if (self.zone_rect is None) and (self.zone_poly is None):
            return
        overlay = frame.copy()
        if self.zone_rect is not None:
            x1,y1,x2,y2 = self.zone_rect
            cv2.rectangle(overlay, (x1,y1),(x2,y2), self.color_zone, thickness=-1)
            cv2.rectangle(frame, (x1,y1),(x2,y2), self.color_zone, 2)
        else:
            poly = np.array(self.zone_poly, np.int32)
            cv2.fillPoly(overlay, [poly], self.color_zone)
            cv2.polylines(frame, [poly], isClosed=True, color=self.color_zone, thickness=2)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.putText(frame, self.zone_tag, (10, self.H-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.color_zone, 2, cv2.LINE_AA)

    def _draw_detections(self, frame, detections):
        for idx, d in enumerate(detections):
            x1, y1, x2, y2 = map(int, d.xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.color_box_dets, 1)
            label = f"{d.cls} det#{idx} {getattr(d, 'conf', 0.0):.2f}"
            cv2.putText(
                frame,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                self.color_box_dets,
                1,
                cv2.LINE_AA,
            )

    def _draw_tracks(self, frame, tracks, now_s: float):
        for t in tracks:
            # Only draw confirmed + recently seen
            if getattr(t, "state", "confirmed") != "confirmed":
                continue
            if (now_s - float(getattr(t, "last_seen_s", now_s))) > self.recent_secs:
                continue
    
            x1, y1, x2, y2 = map(int, t.xyxy)
    
            # Assign color based on track ID (for stable differentiation)
            color = (
                (37 * t.track_id) % 255,
                (17 * t.track_id) % 255,
                (29 * t.track_id) % 255,
            )
    
            # Draw the box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
            # Label text: "class #ID"
            label = f"{t.cls} #{t.track_id}"
            cv2.putText(
                frame,
                label,
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                color,
                2,
                cv2.LINE_AA,
            )
    
            # Optional: zone enter/exit flash
            if self.zone_hit((x1, y1, x2, y2)):
                if t.track_id not in self.zone_inside_ids:
                    self.zone_inside_ids.add(t.track_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
            else:
                if t.track_id in self.zone_inside_ids:
                    self.zone_inside_ids.discard(t.track_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 128, 255), 3)

    def _draw_hud(self, frame, now_s: float, counters: Dict[str,int], title: Optional[str] = None, show_legend: bool = True):
        # smoothed FPS
        t = time.time()
        if self._t_prev is not None:
            inst = 1.0 / max(1e-6, (t - self._t_prev))
            self._fps_smooth = inst if self._fps_smooth is None else (0.9*self._fps_smooth + 0.1*inst)
        self._t_prev = t

        y = 20
        head = title or "video2llm"
        cv2.putText(frame, f"{head} | t={now_s:5.2f}s | fps~{(self._fps_smooth or self.sample_fps):.1f}",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2, cv2.LINE_AA)
        y += 20

        # counters (up to 3 lines)
        for k in sorted(counters.keys())[:3]:
            cv2.putText(frame, f"{k}: {counters[k]}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 1, cv2.LINE_AA)
            y += 18

        if show_legend:
            # small legend box at top-right
            legend = [
                ("Detections", self.color_box_dets, 1),
                ("Tracks", self.color_box_tracks, 2),
                ("Zone", self.color_zone, 2),
            ]
            pad = 6
            x0 = self.W - 170
            y0 = 16
            for name, col, thick in legend:
                cv2.rectangle(frame, (x0, y0-10), (x0+24, y0+6), col, thick)
                cv2.putText(frame, name, (x0+32, y0),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240,240,240), 1, cv2.LINE_AA)
                y0 += 18

