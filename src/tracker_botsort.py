# src/tracker_botsort.py
from __future__ import annotations
from collections import deque
from typing import List, Tuple, Dict, Optional
import numpy as np
import torch
import cv2

from .tracker_api import Track, BaseTracker
from .reid_encoder import ReIDEncoder


# ------------------------------- Geometry utils -------------------------------

def xyxy_to_cxcywh(b):
    x1, y1, x2, y2 = b
    w = max(1.0, (x2 - x1))
    h = max(1.0, (y2 - y1))
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w, h], dtype=float)


def cxcywh_to_xyxy(s):
    cx, cy, w, h = s
    w = max(1.0, float(w))
    h = max(1.0, float(h))
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = x1 + w
    y2 = y1 + h
    return np.array([x1, y1, x2, y2], dtype=float)

def _mahalanobis_ok(self, x, P, det_xyxy, chi2_thr=16.3):
    # chi2_thr≈16.3 ~ 95% for 4D (cx,cy,w,h). Use 9.21 for 2D (cx,cy) if you prefer.
    z = xyxy_to_cxcywh(det_xyxy).reshape(4,1)
    H = self.kf.H
    S = H @ P @ H.T + self.kf.R
    y = z - (H @ x)
    try:
        m = float((y.T @ np.linalg.inv(S) @ y)[0,0])
    except np.linalg.LinAlgError:
        return True
    return (m <= chi2_thr)

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    if area <= 0:
        return 0.0
    return inter / area


def safe_get_mask(det_or_track) -> Optional[np.ndarray]:
    m = getattr(det_or_track, "mask", None)
    if m is None:
        return None
    # Expect binary 0/1 uint8; coerce if needed
    if m.dtype != np.uint8:
        m = (m > 0).astype(np.uint8)
    return m


def mask_iou(m1: Optional[np.ndarray], m2: Optional[np.ndarray]) -> float:
    if m1 is None or m2 is None:
        return 0.0
    if m1.shape != m2.shape:
        # different sizes; cannot compare
        return 0.0
    # Compute on tight union window for speed
    union_bits = m1 | m2
    ys, xs = np.where(union_bits)
    if ys.size == 0:
        return 0.0
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    a = m1[y1:y2, x1:x2]
    b = m2[y1:y2, x1:x2]
    inter = int((a & b).sum())
    union = int((a | b).sum())
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def shape_dist(v1: Optional[np.ndarray], v2: Optional[np.ndarray]) -> float:
    # Log-Hu moments cosine distance; fall back to neutral if missing
    if v1 is None or v2 is None:
        return 0.5
    v1 = v1.astype(np.float32).reshape(-1)
    v2 = v2.astype(np.float32).reshape(-1)
    n1 = np.linalg.norm(v1) + 1e-9
    n2 = np.linalg.norm(v2) + 1e-9
    return float(1.0 - (float(np.dot(v1, v2)) / (n1 * n2)))


# --------------------------- Constant-velocity Kalman ---------------------------

class KF:
    """
    x = [cx, cy, w, h, vx, vy, vw, vh]^T
    z = [cx, cy, w, h]^T
    """
    def __init__(self, dt=1.0, proc_var=1.0, meas_var=4.0):
        dt = float(dt)
        self.F = np.eye(8, dtype=float)
        for i in range(4):
            self.F[i, i + 4] = dt
        self.H = np.zeros((4, 8), dtype=float)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = self.H[3, 3] = 1.0
        self.Q = np.eye(8, dtype=float) * float(proc_var)
        self.R = np.eye(4, dtype=float) * float(meas_var)

    def init(self, z: np.ndarray):
        x = np.zeros((8, 1), dtype=float)
        x[0:4, 0] = z.reshape(4)
        P = np.eye(8, dtype=float) * 10.0
        return x, P

    def predict(self, x, P):
        x = self.F @ x
        P = self.F @ P @ self.F.T + self.Q
        return x, P

    def update(self, x, P, z: np.ndarray):
        z = z.reshape(4, 1)
        y = z - (self.H @ x)
        S = self.H @ P @ self.H.T + self.R
        K = P @ self.H.T @ np.linalg.inv(S)
        x = x + K @ y
        I = np.eye(8)
        P = (I - K @ self.H) @ P
        return x, P


# ------------------------- BoT-SORT-like tracker (enhanced) -------------------------

class BoTSORT(BaseTracker):
    """
    Strong SORT/BoT-SORT–style tracker:
      - KF (CV) prediction in cxcywh space
      - Joint cost: bbox IoU, mask IoU (if available), appearance, shape descriptor
      - Greedy assignment (Hungarian substitute) with gating
      - Lifecycle: tentative -> confirmed; age/miss/last_seen_s respected
    """

    def __init__(
        self,
        iou_thres: float = 0.05,      # min IoU to consider a match (low = tolerate fast motion)
        app_thres: float = 0.45,      # max cosine distance allowed
        max_age: int = 30,            # max consecutive misses before prune
        min_hits: int = 2,            # matches to confirm a new track
        device: Optional[str] = None,
        enable_gmc: bool = False,     # placeholder; not used (static camera)
        # Joint cost weights (will be normalized to sum 1)
        w_bbox: float = 0.30,
        w_mask: float = 0.15,
        w_app:  float = 0.45,
        w_shape:float = 0.10,
        # Kalman parameters
        dt: float = 1.0,
        proc_var: float = 20.0,       # high = KF tolerates large between-frame jumps
        meas_var: float = 4.0,
        # Static suppression: tracks that move less than this over the history window
        # are hidden from output (catches lamp-posts, signs mis-detected as person)
        static_min_disp_px: float = 20.0,
        static_history: int = 15,
        # Lost-track gallery: keep confirmed track features for this long after death
        # so a reappearing person gets their original ID back instead of a new one
        gallery_ttl_s: float = 5.0,
        gallery_thres: float = 0.40,
    ):
        self.iou_thres = float(iou_thres)
        self.app_thres = float(app_thres)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.next_id = 1
        self.tracks: List[Track] = []
        self.reid = ReIDEncoder(device=device)
        self.enable_gmc = enable_gmc

        # Normalize weights
        s = float(w_bbox + w_mask + w_app + w_shape)
        self.w_bbox = float(w_bbox) / s
        self.w_mask = float(w_mask) / s
        self.w_app  = float(w_app)  / s
        self.w_shape= float(w_shape)/ s

        # Lost-track gallery: {old_track_id: (feat_tensor, died_at_s)}
        self.gallery_ttl_s = float(gallery_ttl_s)
        self.gallery_thres = float(gallery_thres)
        self._lost_gallery: Dict[int, Tuple[torch.Tensor, float]] = {}

        # Kalman filter per track
        self.kf = KF(dt=dt, proc_var=proc_var, meas_var=meas_var)
        self.kf_state: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        # Static suppression
        self.static_min_disp_px = float(static_min_disp_px)
        self.static_history = int(static_history)
        self._pos_history: Dict[int, deque] = {}  # track_id -> deque of (cx, cy)

    # ---------------------------- internal helpers ----------------------------
    def _mahalanobis_ok(self, x, P, det_xyxy, chi2_thr=16.3):
        # chi2_thr≈16.3 ~ 95% for 4D (cx,cy,w,h). Use 9.21 for 2D (cx,cy) if you prefer.
        z = xyxy_to_cxcywh(det_xyxy).reshape(4,1)
        H = self.kf.H
        S = H @ P @ H.T + self.kf.R
        y = z - (H @ x)
        try:
            m = float((y.T @ np.linalg.inv(S) @ y)[0,0])
        except np.linalg.LinAlgError:
            return True
        return (m <= chi2_thr)


    @staticmethod
    def _crop(frame_bgr, xyxy):
        x1, y1, x2, y2 = map(int, xyxy)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = max(x1 + 1, x2); y2 = max(y1 + 1, y2)
        return frame_bgr[y1:y2, x1:x2]

    @staticmethod
    def _cosine_dist(A: torch.Tensor, B: torch.Tensor) -> np.ndarray:
        if A.numel() == 0 or B.numel() == 0:
            return np.ones((A.shape[0], B.shape[0]), dtype=float)
        sim = (A @ B.t()).clamp(-1, 1).cpu().numpy()
        return 1.0 - sim  # distance

    def _build_cost(self, preds_xyxy, dets, det_feats, tracks):
        """
        Build joint cost matrices (all N x M):
          C_bbox = 1 - IoU_bbox(pred, det)
          C_mask = 1 - IoU_mask(track.mask, det.mask)     (0 if missing masks)
          C_app  = cosine distance between features        (neutral 0.5 if missing)
          C_shape= cosine distance between Hu descriptors  (neutral 0.5 if missing)
        Apply gating (class match, IoU >= thres, app <= thres).
        """
        N, M = len(tracks), len(dets)
        if N == 0 or M == 0:
            return np.empty((N, M)), np.zeros((N, M), dtype=bool)

        # Initialize matrices
        C_bbox = np.ones((N, M), dtype=float)
        C_mask = np.ones((N, M), dtype=float)
        C_shape = np.ones((N, M), dtype=float) * 0.5
        C_app = np.ones((N, M), dtype=float) * 0.5

        # Bbox IoU, mask IoU, shape distance
        for i, t in enumerate(tracks):
            t_mask = safe_get_mask(t)
            t_shape = getattr(t, "shape_vec", None)
            for j, d in enumerate(dets):
                if d.cls != t.cls:
                    C_bbox[i, j] = 1.0
                    C_mask[i, j] = 1.0
                    C_shape[i, j] = 1.0
                    continue
                C_bbox[i, j] = 1.0 - iou(preds_xyxy[i], d.xyxy)
                C_mask[i, j] = 1.0 - mask_iou(t_mask, safe_get_mask(d))
                C_shape[i, j] = shape_dist(t_shape, getattr(d, "shape_vec", None))

        # Appearance cost (rows = tracks, cols = detections)
        gal_feats, gal_rows = [], []
        for i, t in enumerate(tracks):
            if getattr(t, "feat", None) is not None:
                gal_feats.append(t.feat.cpu())
                gal_rows.append(i)
        if gal_feats and det_feats is not None and det_feats.numel() > 0:
            G = torch.cat(gal_feats, 0)          # (G x D)
            D = self._cosine_dist(det_feats, G)  # (M x G)
            for gi, row_i in enumerate(gal_rows):
                C_app[row_i, :] = D[:, gi]       # fill row_i (track) over detections

        # Joint cost
        C = self.w_bbox * C_bbox + self.w_mask * C_mask + self.w_app * C_app + self.w_shape * C_shape
        # Optional BEV distance gate (meters/pixels in BEV)
        bev_ok = True
        prev_bev = getattr(tracks[i], "bev_pt", None)
        if prev_bev is not None and j < len(dets):
            # you need bev_points aligned with dets here; thread it in from update()
            pass

        # Gating: same class + IoU gate + appearance gate
        gate = np.ones((N, M), dtype=bool)
        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                ok_cls = (d.cls == t.cls)
                iou_ok = (1.0 - C_bbox[i, j]) >= self.iou_thres
                app_ok = (C_app[i, j] <= self.app_thres) if np.isfinite(C_app[i, j]) else True
                # Strong appearance match bypasses IoU gate (handles fast-moving targets
                # where KF prediction lags and IoU is near zero)
                strong_app = np.isfinite(C_app[i, j]) and C_app[i, j] < 0.35

                x, P = self.kf_state.get(t.track_id, (None, None))
                maha_ok = True
                if x is not None and P is not None:
                    maha_ok = self._mahalanobis_ok(x, P, d.xyxy, chi2_thr=16.3)

                gate[i, j] = ok_cls and (iou_ok or strong_app) and app_ok and maha_ok

        C[~gate] = 1e6  # invalidate
        return C, gate

    @staticmethod
    def _greedy_assign(C: np.ndarray):
        from scipy.optimize import linear_sum_assignment
        N, M = C.shape
        if N == 0 or M == 0:
            return [], list(range(N)), list(range(M))
        rows, cols = linear_sum_assignment(C)
        matched, used_r, used_c = [], set(), set()
        for r, c in zip(rows.tolist(), cols.tolist()):
            if C[r, c] < 1e5:
                matched.append((r, c))
                used_r.add(r)
                used_c.add(c)
        um_rows = [i for i in range(N) if i not in used_r]
        um_cols = [j for j in range(M) if j not in used_c]
        return matched, um_rows, um_cols

    # ------------------------------- public API -------------------------------

    def update(
        self,
        detections,                # list of Detection or SegDetection (must have .cls, .xyxy, optional .mask, .shape_vec, .conf)
        bev_points,                # list of (x, y) BEV footpoints aligned with detections
        frame_bgr=None,
        now_s: float = 0.0,
        max_disappeared_s: Optional[float] = None
    ) -> List[Track]:

        # 0) Age/miss all existing
        for t in self.tracks:
            t.age += 1
            t.misses += 1

        # 1) KF predict every existing track
        preds_xyxy = []
        for t in self.tracks:
            if t.track_id not in self.kf_state:
                z0 = xyxy_to_cxcywh(t.xyxy)
                self.kf_state[t.track_id] = self.kf.init(z0)
            x, P = self.kf_state[t.track_id]
            x, P = self.kf.predict(x, P)
            self.kf_state[t.track_id] = (x, P)
            preds_xyxy.append(cxcywh_to_xyxy(x[:4, 0]))

        # 2) Encode appearance for current detections
        det_feats = torch.empty(0, 512)
        if frame_bgr is not None and len(detections) > 0:
            crops = [self._crop(frame_bgr, d.xyxy) for d in detections]
            try:
                det_feats = self.reid.encode_crops(crops)
            except Exception:
                det_feats = torch.empty(0, 512)

        # 3) Association
        C, gate = self._build_cost(preds_xyxy, detections, det_feats, self.tracks)
        C_local = C.copy()  # do not mutate original
        matched, um_trk_idx, um_det_idx = self._greedy_assign(C_local)

        # 4) Update matched tracks (KF update + assign measurement)
        for (ti, dj) in matched:
            t = self.tracks[ti]
            d = detections[dj]

            # KF update using detection measurement
            x, P = self.kf_state[t.track_id]
            meas = xyxy_to_cxcywh(d.xyxy)
            x, P = self.kf.update(x, P, meas)
            self.kf_state[t.track_id] = (x, P)

            # Adopt detection box for display (less lag)
            t.xyxy = d.xyxy
            t.bev_pt = bev_points[dj]
            t.history_bev.append(t.bev_pt)
            t.hits += 1
            t.misses = 0
            t.last_seen_s = float(now_s)
            if t.state == "tentative" and t.hits >= self.min_hits:
                t.state = "confirmed"

            # Update appearance (EMA)
            if det_feats is not None and det_feats.numel() > 0 and det_feats.shape[0] > dj:
                f = det_feats[dj: dj + 1]
                if getattr(t, "feat", None) is not None:
                    t.feat = 0.7 * t.feat + 0.3 * f
                    t.feat = torch.nn.functional.normalize(t.feat, dim=1)
                else:
                    t.feat = f.clone()

            # Store mask/shape if available (seg mode)
            m = safe_get_mask(d)
            if m is not None:
                t.mask = m
            if getattr(d, "shape_vec", None) is not None:
                t.shape_vec = d.shape_vec

        # 5) Create new tracks for unmatched detections.
        #    First check the lost-track gallery — if a reappearing person's appearance
        #    matches a recently-dead track, reuse that track's ID instead of minting a new one.
        for dj in um_det_idx:
            d = detections[dj]
            det_f = (det_feats[dj: dj + 1]
                     if det_feats is not None and det_feats.numel() > 0
                     and det_feats.shape[0] > dj else None)

            # Gallery lookup
            reused_id = None
            if det_f is not None and self._lost_gallery:
                best_dist, best_gid = self.gallery_thres, None
                for gid, (gfeat, _) in self._lost_gallery.items():
                    dist = float(self._cosine_dist(det_f, gfeat.cpu())[0, 0])
                    if dist < best_dist:
                        best_dist, best_gid = dist, gid
                if best_gid is not None:
                    reused_id = best_gid
                    del self._lost_gallery[best_gid]

            tid = reused_id if reused_id is not None else self.next_id
            t = Track(tid, d.cls, d.xyxy, bev_points[dj], now_s=now_s)
            z0 = xyxy_to_cxcywh(d.xyxy)
            self.kf_state[tid] = self.kf.init(z0)
            if det_f is not None:
                t.feat = det_f.clone()
            m = safe_get_mask(d)
            if m is not None:
                t.mask = m
            if getattr(d, "shape_vec", None) is not None:
                t.shape_vec = d.shape_vec

            self.tracks.append(t)
            if reused_id is None:
                self.next_id += 1

        # 6) Update position history for static suppression
        for t in self.tracks:
            cx = (t.xyxy[0] + t.xyxy[2]) * 0.5
            cy = (t.xyxy[1] + t.xyxy[3]) * 0.5
            if t.track_id not in self._pos_history:
                self._pos_history[t.track_id] = deque(maxlen=self.static_history)
            self._pos_history[t.track_id].append((cx, cy))

        # 7) Prune dead/stale tracks; save confirmed ones to the lost-track gallery
        alive: List[Track] = []
        for t in self.tracks:
            too_old_frames = (t.misses > self.max_age)
            too_old_time = False
            if max_disappeared_s is not None:
                last = float(getattr(t, "last_seen_s", now_s))
                too_old_time = (now_s - last) > max_disappeared_s
            if not (too_old_frames or too_old_time):
                alive.append(t)
            else:
                if t.state == "confirmed" and getattr(t, "feat", None) is not None:
                    self._lost_gallery[t.track_id] = (t.feat.clone(), now_s)
                self.kf_state.pop(t.track_id, None)
                self._pos_history.pop(t.track_id, None)
        self.tracks = alive

        # Expire gallery entries older than gallery_ttl_s
        self._lost_gallery = {
            gid: (f, ts) for gid, (f, ts) in self._lost_gallery.items()
            if (now_s - ts) <= self.gallery_ttl_s
        }

        # 8) Suppress static tracks from output (e.g. lamp-posts detected as person).
        # Tracks are kept internally for KF continuity; only hidden from callers.
        def _is_static(tid: int) -> bool:
            hist = self._pos_history.get(tid)
            if hist is None or len(hist) < self.static_history:
                return False
            pts = np.array(hist)
            return float(np.max(np.linalg.norm(pts - pts[0], axis=1))) < self.static_min_disp_px

        return [t for t in self.tracks
                if t.state == "confirmed" and not _is_static(t.track_id)]

