import cv2
import numpy as np

image_path = "image.png"

def hough_line(image: np.ndarray, rho: float, theta: float, threshold: int):
    """Detect lines in the image using Hough Transform."""
    edges = cv2.Canny(image, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, rho, theta, threshold)
    return lines

def hough_circles(image: np.ndarray, dp: float, min_dist: float, param1: float, param2: float, min_radius: int, max_radius: int):
    """Detect circles in the image using Hough Transform."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp, min_dist,
                               param1=param1, param2=param2,
                               minRadius=min_radius, maxRadius=max_radius)
    return circles

if __name__ == "__main__":
    image = cv2.imread(image_path)
    if image is None:
        raise SystemExit(f"Could not load '{image_path}'")

    # Static demo (no sliders): run detection once with default parameters
    lines = hough_line(image, 1, np.pi / 180, 150)
    circles = hough_circles(image, dp=1.5, min_dist=100, param1=50, param2=30, min_radius=0, max_radius=0)

    line_output = image.copy()
    if lines is not None:
        for line in lines:
            rho = line[0][0]
            theta = line[0][1]
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))
            cv2.line(line_output, (x1, y1), (x2, y2), (0, 0, 255), 2)

    circle_output = image.copy()
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            cv2.circle(circle_output, (i[0], i[1]), i[2], (0, 255, 0), 2)
            cv2.circle(circle_output, (i[0], i[1]), 2, (255, 0, 0), 3)

    cv2.namedWindow("Original Image", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Hough Lines", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Hough Circles", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Edges", cv2.WINDOW_NORMAL)

    cv2.resizeWindow("Original Image", 300, 300)
    cv2.resizeWindow("Hough Lines", 300, 300)
    cv2.resizeWindow("Hough Circles", 300, 300)
    cv2.resizeWindow("Edges", 300, 300)

    cv2.imshow("Original Image", image)
    cv2.imshow("Hough Lines", line_output)
    cv2.imshow("Hough Circles", circle_output)
    cv2.imshow("Edges", cv2.Canny(image, 50, 150, apertureSize=3))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print(f"Detected {len(lines) if lines is not None else 0} lines.")
    print(f"Detected {len(circles[0]) if circles is not None else 0} circles.")