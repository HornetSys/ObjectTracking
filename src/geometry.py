import numpy as np

def bbox_bottom_center_xyxy(b):  # [x1,y1,x2,y2]
    x = (b[0] + b[2]) * 0.5
    y = b[3]
    return np.array([x, y, 1.0], dtype=float)  # homogeneous [x,y,1]

def _is_valid_H(H):
    return (H is not None) and isinstance(H, np.ndarray) and (H.shape == (3,3)) and (H.size == 9)

def warp_point_H(pt_homo, H):
    """
    Warp a homogeneous point using homography H; returns 2D in BEV space.
    If H is missing/invalid, just return the pixel coordinates (x,y).
    """
    if not _is_valid_H(H):
        return pt_homo[:2].astype(float)
    out = H @ pt_homo  # (3x3) @ (3,)
    w = out[2] if out[2] != 0 else 1.0
    return np.array([out[0]/w, out[1]/w], dtype=float)

def seg_intersect(p, q, a, b):
    def ccw(u, v, w): return (w[1]-u[1])*(v[0]-u[0]) > (v[1]-u[1])*(w[0]-u[0])
    return ccw(p, a, b) != ccw(q, a, b) and ccw(p, q, a) != ccw(p, q, b)

def point_in_polygon(pt, poly):
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i+1) % n]
        if ((y1 > y) != (y2 > y)):
            xinters = (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-9) + x1
            if x < xinters:
                inside = not inside
    return inside

