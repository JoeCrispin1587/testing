# Robot Perception & Processing - Execution Order

## Setup & Installation

Activate virtual environment:
```powershell
.\image_perception\Scripts\Activate.ps1
```

Install dependencies from requirements.txt:
```bash
pip install -r requirements.txt
```

## Part Two: Digital Representation, Color Spaces, & Filtering

Run in order:
```bash
python basic_opencv.py
python converter.py
python colors.py
python blurs.py
python binarize.py
python morphological_filtering.py
```

## Part Three: Pipelines, Edges, & Contours

Run in order:
```bash
python edge_detection.py
python contour_detection.py
python sparse_optical_flow.py
python dense_optical_flow.py
```

## Part Four: Geometric Features & Camera Optics

Run in order:
```bash
python hough.py
python distortion.py
```

## Part Five: OpenCV & MediaPipe Toolkits

Run in order:
```bash
python mediapipe_hand_gestures.py
python mediapipe_face_mesh.py
```
