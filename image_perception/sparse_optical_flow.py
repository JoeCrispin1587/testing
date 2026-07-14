from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


DEFAULT_IMAGE = Path(__file__).with_name("image.png")


def open_source(source: str | int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return capture


def synthetic_frames(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read fallback image: {image_path}")

    x_shift = 0
    direction = 1
    while True:
        matrix = np.float32([[1, 0, x_shift], [0, 1, 0]])
        yield cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]))
        x_shift += direction * 2
        if abs(x_shift) > 40:
            direction *= -1


def frame_stream(source: str, fallback_image: Path):
    if source.lower() == "synthetic":
        yield from synthetic_frames(fallback_image)
        return

    capture_source: str | int = int(source) if source.isdigit() else source
    try:
        capture = open_source(capture_source)
    except RuntimeError as exc:
        print(f"{exc}. Falling back to synthetic motion from {fallback_image}.", file=sys.stderr)
        yield from synthetic_frames(fallback_image)
        return

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Sparse optical flow with Shi-Tomasi corners and Lucas-Kanade tracking.")
    parser.add_argument("--source", default="0", help="Camera index, video path, or 'synthetic'. Default: 0")
    parser.add_argument("--fallback-image", type=Path, default=DEFAULT_IMAGE)
    args = parser.parse_args()

    frames = frame_stream(args.source, args.fallback_image)
    old_frame = next(frames, None)
    if old_frame is None:
        print("No frames available.", file=sys.stderr)
        return 1

    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(
        old_gray,
        maxCorners=120,
        qualityLevel=0.3,
        minDistance=7,
        blockSize=7,
    )
    mask = np.zeros_like(old_frame)

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )

    while True:
        frame = next(frames, None)
        if frame is None:
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if points is None or len(points) < 10:
            points = cv2.goodFeaturesToTrack(frame_gray, 120, 0.3, 7, blockSize=7)
            mask = np.zeros_like(frame)
            old_gray = frame_gray.copy()
            continue

        new_points, status, _error = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, points, None, **lk_params)
        if new_points is None or status is None:
            points = None
            old_gray = frame_gray.copy()
            continue

        good_new = new_points[status == 1]
        good_old = points[status == 1]

        for new, old in zip(good_new, good_old):
            x_new, y_new = new.ravel().astype(int)
            x_old, y_old = old.ravel().astype(int)
            mask = cv2.line(mask, (x_new, y_new), (x_old, y_old), (0, 255, 0), 2)
            frame = cv2.circle(frame, (x_new, y_new), 4, (0, 0, 255), -1)

        output = cv2.add(frame, mask)
        cv2.imshow("Sparse Optical Flow - Lucas-Kanade", output)

        if cv2.waitKey(30) & 0xFF in (27, ord("q")):
            break

        old_gray = frame_gray.copy()
        points = good_new.reshape(-1, 1, 2)

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
