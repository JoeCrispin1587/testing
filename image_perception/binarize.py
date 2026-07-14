import cv2


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open camera.")
    raise SystemExit(1)

window_name = "Binarization with Threshold Slider"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 600, 400)
cv2.createTrackbar("Threshold", window_name, 127, 255, lambda _val: None)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame from camera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    threshold = cv2.getTrackbarPos("Threshold", window_name)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    preview = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    cv2.imshow(window_name, preview)

    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        break

cap.release()
cv2.destroyAllWindows()
