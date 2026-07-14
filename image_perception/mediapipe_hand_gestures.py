import cv2
import mediapipe as mp

# Initialize MediaPipe Hands and Drawing modules
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Setup hand tracking options
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for a natural selfie-view mapping
    frame = cv2.flip(frame, 1)
    
    # MediaPipe processes images in RGB format instead of OpenCV's default BGR
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    gesture = "No Hand Detected"

    if results.multi_hand_landmarks:
        # Get the 21 landmarks for the first detected hand
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Draw the hand skeleton over the real video feed
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Basic Gesture Logic: Count how many fingers are pointing upwards.
        # Index (8), Middle (12), Ring (16), and Pinky (20) tips.
        # We compare their Y position against their corresponding lower joint (tip - 2).
        # Note: In computer vision, smaller Y values are closer to the top of the screen.
        fingers_up = []
        for tip_id in [8, 12, 16, 20]:
            if hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[tip_id - 2].y:
                fingers_up.append(True)
            else:
                fingers_up.append(False)

        # Simple thresholding logic based on active fingers
        total_fingers = fingers_up.count(True)
        if total_fingers == 4:
            gesture = "OPEN PALM"
        elif total_fingers == 0:
            gesture = "FIST"
        else:
            gesture = f"HAND DETECTED ({total_fingers} fingers up)"

    # Print the active tracking results directly onto the frame interface
    cv2.putText(frame, f"Gesture: {gesture}", (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("Simple Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()