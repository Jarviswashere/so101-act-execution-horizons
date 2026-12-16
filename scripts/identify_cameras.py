"""Show each OpenCV camera index in its own window, one after the other, and print its
default resolution. Use it to learn which index is which camera and to record fingerprints.

    source scripts/env.sh
    python scripts/identify_cameras.py          # 6 s per camera
"""

import sys
import time

import cv2


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 6
    for idx in range(4):
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            break
        frame = None
        for _ in range(30):
            ok, frame = cap.read()
            if ok:
                break
            time.sleep(0.1)
        if frame is None:
            print(f"OpenCV index {idx}: opened but no frame")
            cap.release()
            continue
        h, w = frame.shape[:2]
        print(
            f"OpenCV index {idx}: default {w}x{h}, driver fps {cap.get(cv2.CAP_PROP_FPS):.0f}",
            flush=True,
        )
        title = f"OpenCV index {idx}  ({w}x{h})"
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            ok, frame = cap.read()
            if ok:
                cv2.putText(frame, title, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.imshow(title, frame)
            cv2.waitKey(1)
        cap.release()
        cv2.destroyAllWindows()
    print("done")


if __name__ == "__main__":
    main()
