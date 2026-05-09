# src/pipeline.py
import os, json, yaml, cv2, numpy as np

from .detector_yolov11 import Yolov11Detector
from .detector_yolov11_seg import Yolov11SegDetector  # NEW
from .tracker_botsort import BoTSORT
from .geometry import bbox_bottom_center_xyxy, warp_point_H
from .events import EventEngine
from .narrative import Narrative, tracks_to_dict, events_to_dict
from .safe_writer import make_safe_writer
from .viz import OverlayRenderer, OverlayMinimal
from .ultralytics_backend import UltralyticsBoTSORTBackend

total_person = {}

def _bbox_center(xyxy):
    x1, y1, x2, y2 = map(float, xyxy)
    return (0.5*(x1+x2), 0.5*(y1+y2))

def _in_outer_margin(xyxy, W, H, pct: float) -> bool:
    cx, cy = _bbox_center(xyxy)
    mx, my = pct * W, pct * H
    return (cx < mx) or (cx > (W - mx)) or (cy < my) or (cy > (H - my))

def _in_band_margin(xyxy, W, H, inner: float, outer: float) -> bool:
    """Return True if the center lies in the band between inner% and outer% from the border."""
    cx, cy = _bbox_center(xyxy)
    ix, iy = inner * W, inner * H
    ox, oy = outer * W, outer * H
    # distance-from-border in x/y
    dx = min(cx, W - cx)
    dy = min(cy, H - cy)
    # inside the band if distance ∈ [inner, outer]
    in_x = (ix <= dx <= ox)
    in_y = (iy <= dy <= oy)
    return in_x or in_y  # ignore if it hits band in either axis

def _valid_homog(cfg):
    """Return homography matrix H or None if not configured/invalid."""
    hom = cfg.get("homography", {}) or {}
    ip = hom.get("image_points")
    bp = hom.get("bev_points")
    if not ip or not bp:
        return None
    ip = np.float32(ip)
    bp = np.float32(bp)
    if ip.shape != (4, 2) or bp.shape != (4, 2):
        return None
    H, _ = cv2.findHomography(ip, bp, method=cv2.RANSAC)
    return H

def _init_tracker(cfg):
    trk_cfg = cfg.get("tracker", {}) or {}
    name = str(trk_cfg.get("name", "simple")).lower()

    if name == "ultralytics":
        return UltralyticsBoTSORTBackend(
            weights=trk_cfg.get("weights", "yolo11s.pt"),
            tracker_yaml=trk_cfg.get("tracker_yaml", "botsort_reid.yaml"),
            conf=trk_cfg.get("conf", 0.35),
            iou=trk_cfg.get("iou", 0.6),
            imgsz=trk_cfg.get("imgsz", 640),
            classes_considered=cfg.get("classes_considered", ["person", "cyclist", "bicycle"]),
            top_k=trk_cfg.get("top_k", 50),
            device=trk_cfg.get("device", None),
        )

    if name == "botsort" and BoTSORT is not None:
        return BoTSORT(
            iou_thres=trk_cfg.get("iou_thres", 0.05),
            app_thres=trk_cfg.get("app_thres", 0.45),
            max_age=trk_cfg.get("max_age", 30),
            min_hits=trk_cfg.get("min_hits", 2),
            device=trk_cfg.get("device", None),
            enable_gmc=trk_cfg.get("enable_gmc", False),
        )


def _init_renderer(cfg, frame_w, frame_h, sample_fps):
    viz_cfg = cfg.get("viz", {}) or {}
    wz = cfg.get("watch_zone", {}) or {}
    return OverlayMinimal(
        frame_size=(frame_w, frame_h),
        thickness=2,
        #font_scale=0.6,
    )

def run_pipeline(cfg_path: str, video_id="clip_001", out_dir="out/clip_001"):
    os.makedirs(out_dir, exist_ok=True)
    cfg = yaml.safe_load(open(cfg_path))

    # --- Open video
    cap = cv2.VideoCapture(cfg["video"])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {cfg['video']}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    sample_fps = float(cfg.get("sample_fps", 6))
    stride = max(1, int(round(src_fps / max(1e-6, sample_fps))))

    # --- Homography (image→BEV) if configured
    H = _valid_homog(cfg)

    # --- Detector
    det_cfg = cfg.get("det", {}) or {}
    min_area = float(det_cfg.get("min_area_px", 0))
    det_interval = int(det_cfg.get("det_interval", 1))
    det_interval = max(1, det_interval)
    det_mode = det_cfg.get("mode", "bbox")  # "bbox" | "seg"
    
    if det_mode == "seg":
        det = Yolov11SegDetector(
            weights=det_cfg.get("weights", "yolo11n-seg.pt"),
            conf_thres=det_cfg.get("conf_thres", 0.30),
            classes_considered=cfg.get("classes_considered", ["person", "cyclist", "bicycle"]),
            device=det_cfg.get("device", None),
            imgsz=det_cfg.get("imgsz", 960),
        )
    else:
        det = Yolov11Detector(
            conf_thres=det_cfg.get("conf_thres", 0.35),
            classes_considered=cfg.get("classes_considered", ["person", "cyclist", "bicycle"]),
            device=det_cfg.get("device", None),
            imgsz=det_cfg.get("imgsz", 640),
        )
   
    det_interval = int(cfg.get("det", {}).get("det_interval", 1))
    det_interval = max(1, det_interval)
 
    # NEW: per-class floors
    det.class_min_conf = det_cfg.get("class_min_conf", {})
    
    # --- Tracker
    tracker = _init_tracker(cfg)

    # --- Events
    engine = EventEngine(cfg.get("count_lines", {}), cfg.get("rois", {}))

    # --- Writer (robust)
    viz_cfg = cfg.get("viz", {}) or {}
    writer = None
    renderer = None
    if viz_cfg.get("enable", False):
        out_path = viz_cfg.get("out_video_path", os.path.join(out_dir, "overlay.mp4"))
        target_w, target_h = frame_w, frame_h  # keep original size
        # fps to write: default sample_fps; allow override in viz.fps
        out_fps = viz_cfg.get("fps", sample_fps)
        writer, out_path, (target_w, target_h) = make_safe_writer(
            out_path, fps=out_fps, size=(target_w, target_h),
            try_codecs=tuple(viz_cfg.get("prefer_codecs", ["mp4v", "avc1", "H264", "X264", "MJPG"]))
        )
        print(f"[viz] Writing to {out_path} at {out_fps} fps, size={target_w}x{target_h}")

        renderer = _init_renderer(cfg, target_w, target_h, sample_fps)

        # --- Loop
        frame_idx = 0
        sec = 0.0
        tracks_prev_bev = {}
        last_tracks = []
        hide_after_s = viz_cfg.get("hide_after_s", 0.75)
    
        # margin filter config
        mf = (cfg.get("margin_filter") or {})
        mf_mode = str(mf.get("mode", "")).lower()
        mf_outer = float(mf.get("pct", 0.10))
        mf_inner = float(mf.get("inner", 0.05))
        mf_band_outer = float(mf.get("outer", 0.10))
    
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue
            
            use_ultra = isinstance(tracker, UltralyticsBoTSORTBackend)
            if use_ultra:
                # Ultralytics path: it performs detect+track internally
                tracks = tracker.update([], [], frame_bgr=frame, now_s=sec, max_disappeared_s=hide_after_s)
            
                # Compute BEV for each returned track once (so events/viz still work)
                bev_pts_map = {}
                for t in tracks:
                    p_img = bbox_bottom_center_xyxy(t.xyxy)
                    bev = warp_point_H(p_img, H)
                    t.bev_pt = tuple(map(float, bev))
                    bev_pts_map[t.track_id] = t.bev_pt
            
            else:
                # Your original path (our detectors + BoTSORT)
                run_det = (frame_idx % det_interval == 0)
                dets, bev_pts = [], []
            
                if run_det:
                    dets = det.infer(frame)
                    # area + margin filters BEFORE tracking
                    if min_area > 0 and dets:
                        dets = [d for d in dets
                                if (d.xyxy[2]-d.xyxy[0])*(d.xyxy[3]-d.xyxy[1]) >= min_area]
            
                    # 5–10% band ignore (if configured)
                    W, Hh = frame.shape[1], frame.shape[0]
                    mf = (cfg.get("margin_filter") or {})
                    mode = str(mf.get("mode","")).lower()
                    if dets and mode:
                        def _ctr_ok(xyxy):
                            if mode == "outer":
                                from .pipeline import _in_outer_margin
                                return not _in_outer_margin(xyxy, W, Hh, float(mf.get("pct",0.10)))
                            else:
                                from .pipeline import _in_band_margin
                                return not _in_band_margin(xyxy, W, Hh, float(mf.get("inner",0.05)), float(mf.get("outer",0.10)))
                        dets = [d for d in dets if _ctr_ok(d.xyxy)]
            
                    # BEV points for remaining dets
                    for d in dets:
                        p_img = bbox_bottom_center_xyxy(d.xyxy)
                        bev = warp_point_H(p_img, H)
                        bev_pts.append(tuple(map(float, bev)))
            
                    tracks = tracker.update(dets, bev_pts, frame_bgr=frame, now_s=sec, max_disappeared_s=hide_after_s)
            
                else:
                    tracks = tracker.update([], [], frame_bgr=None, now_s=sec, max_disappeared_s=hide_after_s)
             
                
            # ---- Print active tracks for this frame ----
            if tracks:
                track_summary = ", ".join([f"#{t.track_id} {t.cls} ({getattr(t,'state','?')})" for t in tracks if t.cls == 'person'])
                for t in tracks:
                    if t.cls == 'person' and t.state == "confirmed" and t.track_id not in total_person:
                        total_person[t.track_id] = 1

                print(f"[Frame {frame_idx}] Active tracks ({len(tracks)}): {track_summary}")
            else:
                print(f"[Frame {frame_idx}] No active tracks")
    
            # Events from BEV motion (only for tracks that currently have a BEV point)
            for t in tracks:
                if getattr(t, "bev_pt", None) is None:
                    continue
                prev = tracks_prev_bev.get(t.track_id)
                curr = tuple(t.bev_pt)
                engine.update_track(sec, t.track_id, t.cls, prev, curr)
                tracks_prev_bev[t.track_id] = curr
    
            # Visualization
            if writer is not None and renderer is not None:
                vis = frame.copy()
                renderer.draw(vis, tracks, now_s=sec)
                if vis.dtype != np.uint8:
                    vis = vis.astype(np.uint8)
                if vis.ndim != 3 or vis.shape[2] != 3:
                    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
                writer.write(vis)
    
            last_tracks = tracks
            sec += 1.0 / sample_fps
            frame_idx += 1
    
            if frame_idx % 30 == 0:
                if tracks:
                    print("[Assoc] " + ", ".join(
                        f"#{t.track_id}:{t.cls}@{int(t.xyxy[0])},{int(t.xyxy[1])}"
                        for t in tracks if t.state == "confirmed"))
                else:
                    print("[Assoc] no confirmed tracks")
    
        # end while

        
    if 'log_file' in locals():
        log_file.close()

    # --- Cleanup
    cap.release()
    if writer is not None:
        writer.release()

    # --- Narrative JSON (LLM-friendly)
    nar = Narrative(
        video_id=video_id,
        duration_s=float(sec),
        fps_sampled=float(sample_fps),
        classes_considered=cfg.get("classes_considered", ["person", "cyclist", "bicycle"]),
        lines=cfg.get("count_lines", {}),
        rois=cfg.get("rois", {}),
        tracks=tracks_to_dict(last_tracks),
        events=events_to_dict(engine.events),
        counters=engine.counters
    )
    out_json = os.path.join(out_dir, "narrative.json")
    with open(out_json, "w") as f:
        f.write(nar.model_dump_json(indent=2))
    print(f"[done] Saved narrative to {out_json}")
    print(f"Total person is {total_person}")
