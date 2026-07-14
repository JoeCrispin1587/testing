import cv2


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open camera.")
    raise SystemExit(1)

window_names = ["Gaussian", "Box", "Median", "Bilateral"]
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
        "Gaussian": cv2.GaussianBlur(gray, (15, 15), 0),
        "Box": cv2.blur(gray, (15, 15)),
        "Median": cv2.medianBlur(gray, 15),
        "Bilateral": cv2.bilateralFilter(gray, 9, 75, 75),
    }

    for name, output in outputs.items():
        display = output.copy()
        cv2.putText(
            display,
            name,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            255,
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(name, display)

    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        break

cap.release()
cv2.destroyAllWindows()
