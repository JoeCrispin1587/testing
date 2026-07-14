from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


DEFAULT_IMAGE = Path(__file__).with_name("image.png")


def synthetic_frames(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read fallback image: {image_path}")

    y_shift = 0
    direction = 1
    while True:
        matrix = np.float32([[1, 0, 0], [0, 1, y_shift]])
        yield cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]))
        y_shift += direction * 2
        if abs(y_shift) > 40:
            direction *= -1


def frame_stream(source: str, fallback_image: Path):
    if source.lower() == "synthetic":
        yield from synthetic_frames(fallback_image)
        return

    capture_source: str | int = int(source) if source.isdigit() else source
    capture = cv2.VideoCapture(capture_source)
    if not capture.isOpened():
        print(f"Could not open video source: {source}. Falling back to synthetic motion from {fallback_image}.", file=sys.stderr)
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
    parser = argparse.ArgumentParser(description="Dense optical flow with Farneback motion visualization.")
    parser.add_argument("--source", default="0", help="Camera index, video path, or 'synthetic'. Default: 0")
    parser.add_argument("--fallback-image", type=Path, default=DEFAULT_IMAGE)
    args = parser.parse_args()

    frames = frame_stream(args.source, args.fallback_image)
    previous = next(frames, None)
    if previous is None:
        print("No frames available.", file=sys.stderr)
        return 1

    previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    hsv = np.zeros_like(previous)
    hsv[..., 1] = 255

    while True:
        frame = next(frames, None)
        if frame is None:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            previous_gray,
            gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )

        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = angle * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        combined = np.hstack((frame, flow_bgr))
        cv2.imshow("Dense Optical Flow - Frame | Farneback Flow", combined)

        if cv2.waitKey(30) & 0xFF in (27, ord("q")):
            break

        previous_gray = gray

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
