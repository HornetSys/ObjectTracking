import json, cv2, numpy as np

def compute_H(image_points, bev_points):
    ip = np.float32(image_points)
    bp = np.float32(bev_points)
    H, mask = cv2.findHomography(ip, bp, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    return H

if __name__ == "__main__":
    # Optional: read from demo/homography_points.json to compute and save H
    with open("demo/homography_points.json") as f:
        data = json.load(f)
    H = compute_H(data["image_points"], data["bev_points"])
    np.save("out/H.npy", H)
    print("Saved homography to out/H.npy")

