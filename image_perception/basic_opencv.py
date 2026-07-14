import cv2


cap = cv2.VideoCapture(0)
if not cap.isOpened(): #isOpened()
    print("Could not open camera.")
    raise SystemExit(1) #raise error

cv2.namedWindow("Camera Feed", cv2.WINDOW_NORMAL)  #cv2.WINDOW_NORMAL for non fixable camera size

while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame from camera.")
        break

    cv2.putText(      #puttext for adding a text file in open cv
        frame,
        "Camera Feed",
        (10, 30),      #putText(window name,texttobeadded, location,font,size,colour,thickness,anti aliasing for smooth thickness)
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imshow("Camera Feed", frame)  #imxhow(name of the window,window variable)

    if cv2.waitKey(1) & 0xFF in (27, ord("q")): #for waiting 1ms after a key is pressed bitwise operator for either esc(27) or q
        break

cap.release()  #releases the camera
cv2.destroyAllWindows()
