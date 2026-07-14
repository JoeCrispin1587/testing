import cv2
import numpy as np


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open camera.")
    raise SystemExit(1)

kernel = np.ones((5, 5), np.uint8)

for name in ("Original", "Erosion", "Dilation", "Closing"):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame from camera.")
        break

    erosion = cv2.erode(frame, kernel, iterations=1)
    dilation = cv2.dilate(frame, kernel, iterations=1)
    closing = cv2.morphologyEx(frame, cv2.MORPH_CLOSE, kernel)

    cv2.imshow("Original", frame)
    cv2.imshow("Erosion", erosion)
    cv2.imshow("Dilation", dilation)
    cv2.imshow("Closing", closing)

    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        break

cap.release()
cv2.destroyAllWindows()
