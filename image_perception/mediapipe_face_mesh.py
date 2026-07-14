import cv2
import mediapipe as mp

# Initialize MediaPipe Face Mesh and Drawing modules
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Configure the Face Mesh instance
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,                # Track a single face
    refine_landmarks=True,          # Includes detailed eye iris tracking points
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open the webcam
cap = cv2.VideoCapture(0)

print("Face Mesh Detection Active")
print("Press 'q' to quit")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for a natural mirror view
    frame = cv2.flip(frame, 1)
    
    # Convert the BGR image to RGB for MediaPipe processing
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

# If a face is detected, draw the mesh structures
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            
            # 1. Facial surface tessellation
            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                None,
                mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )
            
            # 2. Prominent outlines (Eyes, Eyebrows, Lips, Face Contour)
            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_CONTOURS,
                None,
                mp_drawing_styles.get_default_face_mesh_contours_style()
            )
            
            # 3. Iris tracking points
            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_IRISES,
                None,
                mp_drawing_styles.get_default_face_mesh_iris_connections_style()
            )
    # Render the output
    cv2.imshow('MediaPipe Face Mesh', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources cleanly
cap.release()
cv2.destroyAllWindows()
face_mesh.close()