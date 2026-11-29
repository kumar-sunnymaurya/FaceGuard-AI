# FaceGuard AI – Intelligent Face Detection & Recognition System

FaceGuard AI is an AI-powered face detection and recognition application developed using Python, OpenCV, YuNet, and SFace. It provides an interactive Streamlit interface for face detection, person registration, face recognition, and video analysis.

## Features

- Face Detection using YuNet
- Face Recognition using SFace
- Person Registration
- Unknown Person Detection
- Live Webcam Face Detection
- Video Analysis
- Interactive Streamlit Dashboard
- Local Face Database

## Technologies Used

- Python
- OpenCV
- YuNet
- SFace
- Streamlit
- NumPy
- Pillow

## AI Models

**YuNet:** Detects faces and provides facial bounding boxes.

**SFace:** Extracts facial features and compares them with registered identities.

## Project Structure

```text
FaceGuard-AI/
├── app.py
├── face_engine.py
├── face_database.py
├── test_engine.py
├── requirements.txt
├── README.md
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
└── database/
    └── Local face data (generated at runtime)
```

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/kumar-sunnymaurya/FaceGuard-AI.git
cd FaceGuard-AI
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run Application

```bash
python -m streamlit run app.py
```

## Run Engine Test

```bash
python test_engine.py
```

## Privacy and Security

- Register only individuals who have provided informed consent.
- Face data is maintained in the local database.
- Never upload biometric data or personal face images to public repositories.
- Protect the local database from unauthorized access.
- Liveness detection and anti-spoofing are not currently implemented.

## Current Limitations

- Recognition performance depends on lighting, image quality, and face angle.
- Similarity scores are matching metrics, not probabilities.
- Webcam functionality requires camera access.
- Liveness detection is not currently implemented.

## Future Enhancements

- Liveness detection and anti-spoofing
- Improved recognition under different lighting conditions
- User authentication and role-based access
- Attendance management integration
- Recognition analytics and reporting

## Author

**Sunny Kumar**  
BCA Student, Galgotias University

GitHub: https://github.com/kumar-sunnymaurya

Project Repository: https://github.com/kumar-sunnymaurya/FaceGuard-AI