import cv2


mouse_position: tuple[int, int] | None = None   #for declaring initial mouse position


def update_mouse_position(event, x, y, _flags, _param) -> None: #flags and param are variable must include for a mouse and none indicates it returnins none
    global mouse_position
    if event == cv2.EVENT_MOUSEMOVE:   #if mouse moves
        mouse_position = (x, y)


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open camera.")
    raise SystemExit(1)

window_name = "RGB Pixel Viewer - Camera Feed"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  #for a changable window size (optional)
cv2.setMouseCallback(window_name, update_mouse_position)  #

while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame from camera.")
        break

    display = frame.copy()
    if mouse_position is not None:
        x, y = mouse_position
        height, width = frame.shape[:2]   #[height,width,channels]
        if 0 <= x < width and 0 <= y < height:
            b, g, r = frame[y, x]  #rows before coloumns
            cv2.putText(
                display,
                f"x={x}, y={y} RGB=({r}, {g}, {b})",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    cv2.imshow(window_name, display)

    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        break

cap.release()
cv2.destroyAllWindows()
