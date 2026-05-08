# src/safe_writer.py
import cv2, os

def ensure_even_dims(w, h):
    # Many codecs (H.264) want even dimensions.
    if w % 2 != 0: w += 1
    if h % 2 != 0: h += 1
    return w, h

def _open_writer(path, fourcc_str, fps, size):
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(path, fourcc, float(fps), size, True)
    return writer

def make_safe_writer(out_path, fps, size, try_codecs=("mp4v","avc1","H264","X264","MJPG")):
    """
    Try a sequence of codecs; fall back to .avi if .mp4 fails.
    Returns: (writer, final_path, final_size)
    """
    w, h = ensure_even_dims(*size)
    base, ext = os.path.splitext(out_path)

    # Preferred container for H.264/MP4 on most systems
    candidates = []
    if ext.lower() in (".mp4", ".m4v", ".mov"):
        for c in try_codecs:
            candidates.append((f"{base}.mp4", c))
    else:
        # Keep requested ext first, but still try mp4
        for c in try_codecs:
            candidates.append((out_path, c))
        for c in try_codecs:
            candidates.append((f"{base}.mp4", c))

    # As a last resort, MJPEG in AVI is very portable
    candidates.append((f"{base}.avi", "MJPG"))

    last_err = None
    for path, fourcc_str in candidates:
        try:
            wr = _open_writer(path, fourcc_str, fps, (w, h))
            if wr.isOpened():
                return wr, path, (w, h)
        except Exception as e:
            last_err = e
        # if failed, try next

    raise RuntimeError(f"Could not open any VideoWriter (last error: {last_err})")

