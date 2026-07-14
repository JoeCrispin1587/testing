import cv2


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open camera.")
    raise SystemExit(1)

window_names = [
    "Sobel X",
    "Sobel Y",
    "Scharr X",
    "Scharr Y",
    "Laplacian",
    "Canny",
    "Sobel XY",
]

for name in window_names:
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, 300, 300)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame from camera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    outputs = {
        "Sobel X": cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)),
        "Sobel Y": cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)),
        "Scharr X": cv2.convertScaleAbs(cv2.Scharr(gray, cv2.CV_64F, 1, 0)),
        "Scharr Y": cv2.convertScaleAbs(cv2.Scharr(gray, cv2.CV_64F, 0, 1)),
        "Laplacian": cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F)),
        "Canny": cv2.Canny(gray, 100, 200),
        "Sobel XY": cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=3)),
    }

    for name, output in outputs.items():
        cv2.imshow(name, output)

    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        break

cap.release()
cv2.destroyAllWindows()
