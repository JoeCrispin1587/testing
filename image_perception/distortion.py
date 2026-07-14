

from typing import Tuple, Sequence, Optional
import numpy as np
import cv2


def _make_camera_matrix(K: Optional[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    if K is None:
        h, w = shape
        fx = fy = 1.0
        cx = w / 2.0
        cy = h / 2.0
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
    else:
        K = np.array(K, dtype=float).reshape(3, 3)
    return K


def distort_points(points: np.ndarray,
                    K: Optional[np.ndarray] = None,
                    k: Sequence[float] = (0.0, 0.0, 0.0),
                    p: Sequence[float] = (0.0, 0.0)) -> np.ndarray:
    """Apply radial+tangential distortion to 2D points.

    Args:
        points: (N,2) array of pixel coordinates (u,v).
        K: (3,3) camera intrinsic matrix. If None, assumes fx=fy=1, center at image center (unknown).
        k: radial distortion coefficients (k1, k2, k3).
        p: tangential distortion coefficients (p1, p2).

    Returns:
        (N,2) array of distorted pixel coordinates.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts.reshape(1, 2)

    # If K is None we cannot reliably de-normalize without image size; assume identity intrinsics
    K = _make_camera_matrix(K, (int(2 * np.ceil(np.max(pts[:, 1]) if pts.size else 1)),
                                int(2 * np.ceil(np.max(pts[:, 0]) if pts.size else 1))))

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Normalize
    x = (pts[:, 0] - cx) / fx
    y = (pts[:, 1] - cy) / fy

    k1 = float(k[0]) if len(k) > 0 else 0.0
    k2 = float(k[1]) if len(k) > 1 else 0.0
    k3 = float(k[2]) if len(k) > 2 else 0.0
    p1 = float(p[0])
    p2 = float(p[1])

    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2

    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6

    x_dist = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    y_dist = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

    u_dist = x_dist * fx + cx
    v_dist = y_dist * fy + cy

    return np.column_stack([u_dist, v_dist])


def distort_image(img: np.ndarray,
                    K: Optional[np.ndarray] = None,
                    k: Sequence[float] = (0.0, 0.0, 0.0),
                    p: Sequence[float] = (0.0, 0.0),
                    border_mode: int = cv2.BORDER_CONSTANT) -> np.ndarray:
    """Return a distorted copy of the input image using the supplied distortion coeffs.

    Args:
        img: input image (H,W[,C]) as numpy array.
        K: camera matrix. If None a default centered K will be constructed.
        k: radial coefficients (k1,k2,k3).
        p: tangential coefficients (p1,p2).
        border_mode: cv2 border mode for remap.

    Returns:
        Distorted image (same dtype as input).
    """
    h, w = img.shape[:2]
    K = _make_camera_matrix(K, (h, w))

    # Create grid of pixel coordinates (u,v)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pix = np.stack([u.ravel().astype(float), v.ravel().astype(float)], axis=-1)

    dst = distort_points(pix, K=K, k=k, p=p)

    map_x = dst[:, 0].reshape((h, w)).astype(np.float32)
    map_y = dst[:, 1].reshape((h, w)).astype(np.float32)

    distorted = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=border_mode)
    return distorted


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open camera.")
        raise SystemExit(1)

    k = (-0.3, 0.1, 0.0)
    p = (0.001, -0.001)

    for name in ("Original Image", "Radial Distortion", "Tangential Distortion"):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, 300, 300)

    while True:
        ret, img = cap.read()
        if not ret:
            print("Could not read frame from camera.")
            break

        K = np.array(
            [
                [800.0, 0.0, img.shape[1] / 2.0],
                [0.0, 800.0, img.shape[0] / 2.0],
                [0.0, 0.0, 1.0],
            ]
        )

        out_radial = distort_image(img, K=K, k=k, p=(0.0, 0.0))
        out_tangential = distort_image(img, K=K, k=(0.0, 0.0, 0.0), p=p)

        cv2.imshow("Original Image", img)
        cv2.imshow("Radial Distortion", out_radial)
        cv2.imshow("Tangential Distortion", out_tangential)

        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()
