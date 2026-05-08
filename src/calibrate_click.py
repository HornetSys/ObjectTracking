#!/usr/bin/env python3
"""
Interactive ground-plane homography picker.

Usage:
    python -m src.calibrate_click --video demo/sample_video.mp4 --out demo/homography_points.json

Instructions:
    - A window will open with the first frame.
    - Click 4 points on the GROUND PLANE in clockwise order (e.g., crosswalk corners).
    - After 4 clicks, a second window will show a bird's-eye preview rectangle.
    - Press 's' to save JSON with points; press 'q' to quit without saving.
    - You can edit the resulting JSON to fine-tune BEV points later.

Notes:
    - If you know real-world metric sizes, replace bev_points with those (meters).
    - Otherwise, the provided default rectangle is an arbitrary BEV grid for consistent logic.
"""
import argparse, json, cv2, numpy as np, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="demo/homography_points.json")
    ap.add_argument("--bev_rect", nargs=4, type=float, default=[0,0, 40, 20],
                    help="Default BEV rectangle as x0 y0 x1 y1")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Could not read video.")

    Hx0, Hy0, Hx1, Hy1 = args.bev_rect
    image_points = []
    bev_points = [[Hx0,Hy0], [Hx1,Hy0], [Hx1,Hy1], [Hx0,Hy1]]

    disp = frame.copy()
    txt = "Click 4 ground-plane points (clockwise). Press 'r' to reset, 'q' to quit."
    cv2.putText(disp, txt, (20,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    def on_mouse(event, x, y, flags, param):
        nonlocal disp, image_points
        if event == cv2.EVENT_LBUTTONDOWN:
            image_points.append([float(x), float(y)])
            cv2.circle(disp, (x,y), 4, (0,0,255), -1)
            cv2.putText(disp, f"{len(image_points)}", (x+6,y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

    cv2.namedWindow("pick_points", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("pick_points", on_mouse)

    while True:
        cv2.imshow("pick_points", disp)
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            cv2.destroyAllWindows()
            raise SystemExit("Quit without saving.")
        if key == ord('r'):
            disp = frame.copy(); image_points.clear()
            cv2.putText(disp, txt, (20,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        if len(image_points) == 4:
            # Preview warp
            ip = np.float32(image_points)
            bp = np.float32(bev_points)
            H, _ = cv2.findHomography(ip, bp, method=cv2.RANSAC)
            h, w = frame.shape[:2]
            preview = cv2.warpPerspective(frame, H, (int(Hx1-Hx0+1), int(Hy1-Hy0+1)))
            cv2.imshow("bev_preview", preview)
            cv2.putText(preview, "Press 's' to save, 'r' to redo, 'q' to quit", (10,20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        if key == ord('s') and len(image_points) == 4:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "w") as f:
                json.dump({"image_points": image_points, "bev_points": bev_points}, f, indent=2)
            print("Saved:", args.out)
            # also save numpy H for convenience
            H, _ = cv2.findHomography(np.float32(image_points), np.float32(bev_points), method=cv2.RANSAC)
            np.save(os.path.join(os.path.dirname(args.out) or ".", "H.npy"), H)
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
